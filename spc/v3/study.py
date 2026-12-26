import json, random, re
from pathlib import Path
from collections import Counter
import torch as t
from torch.nn import functional as F
from spc.data import natural
from spc.train import save
from spc.v2.data import edit_sets
from spc.v2.train import build, prompt, target, first_difference
from .coverage import encode


def datasets(c):
    raw = natural()
    train = [x for x in raw if x["split"] == "train"]
    test = [x for x in raw if x["split"] == "test"]
    old = edit_sets(test[192:], 48, 2, 18)
    exclude = {x[0]["source_id"] for x in old}
    unused = [x for x in test[192:] if x["source_id"] not in exclude]
    qa = unused[: c["qa_count"]]
    pairs = edit_sets(unused[len(qa) :], c["edits"], 2, c["seed"] + 13)
    bench = list(map(json.loads, Path("data/bench.jsonl").read_text().splitlines()))

    def take(name, start, n):
        part = [x for x in bench if x["dataset"] == name][start : start + n]
        if len(part) != n:
            raise ValueError(name)
        return part

    hot = take("HotpotQA", 112, c["hotpot"])
    ruler = take("RULER-8192", 48, c["ruler"])
    # New semi-synthetic keys in unrelated natural paragraphs. All backgrounds
    # come from the pilot split, disjoint from the training and QA test examples.
    paragraphs = [x["context"] for x in raw if x["split"] == "pilot"]
    rng = random.Random(c["seed"] + 15)
    rng.shuffle(paragraphs)
    long = []
    for j in range(c["natural_long"]):
        key = f"archive-{j + 100}"
        ans = str(rng.randrange(1000000, 10000000))
        long.append(
            dict(
                source_id=f"archive-{j}",
                answers=[ans],
                key=key,
                question=f"What is the verification number for {key}?",
                suffix=f" The verification number for {key} is",
                context="\n".join(
                    paragraphs[(j * 19 + i) % len(paragraphs)] for i in range(130)
                ),
                position=(j % 8 + 0.5) / 8,
            )
        )
    rng.shuffle(train)
    edits = edit_sets(train, c["steps"] // 2, 2, c["seed"] + 4)
    schedule = [edits[i // 2] if i % 2 else [train[i // 2]] for i in range(c["steps"])]
    tasks = {
        "SQuAD": qa,
        "HotpotQA": hot,
        "RULER": ruler,
        "Archive": long,
        "Edits": pairs,
    }
    return schedule, tasks


def document(r, row):
    if "key" not in row:
        return r.tok(row["context"])
    fact = r.tok(
        f"\nThe verification number for {row['key']} is {row['answers'][0]}.\n"
    )
    n = 8192 - len(fact)
    ids = r.tok(row["context"])[:n]
    if len(ids) != n:
        raise ValueError("Not enough natural text")
    j = int(row["position"] * n)
    return ids[:j] + fact + ids[j:]


def network(r, base):
    enc = build(r, "eos" if base.stem == "eos" else "budget", None)
    enc.load_state_dict(t.load(base, map_location=r.device, weights_only=True))
    return enc.eval()


def update(r, enc, group, ratio, weight):
    targets = [target(r, x) for x in group]
    off = first_difference(targets)
    ce = pair = 0.0
    for i, row in enumerate(group):
        z, _ = encode(r, enc, document(r, row), ratio)
        ids = targets[i]
        logits = r.read(z, prompt(r, row) + ids[:-1], len(ids))
        loss = F.cross_entropy(logits, t.tensor(ids, device=r.device))
        ce += float(loss.detach()) / len(group)
        if len(group) == 2 and off is not None:
            pos = logits[off, ids[off]]
            neg = logits[off, targets[1 - i][off]]
            contrast = F.softplus(neg - pos)
            pair += float(contrast.detach()) / 2
            loss = loss + weight * contrast
        if loss.requires_grad:
            (loss / len(group)).backward()
    return dict(ce=ce, pair=pair, active=off is not None)


def train(r, c, schedule, source, out, arm):
    dest = out / (arm + ".pt")
    state = out / (arm + ".resume")
    if dest.exists():
        return
    enc = network(r, source).train()
    opt = t.optim.AdamW(enc.parameters(), lr=c["lr"])
    logs = []
    if state.exists():
        obj = t.load(state, map_location=r.device, weights_only=True)
        enc.load_state_dict(obj["model"])
        opt.load_state_dict(obj["opt"])
        logs = obj["logs"]
    for i in range(len(logs), len(schedule)):
        opt.zero_grad(set_to_none=True)
        ratio = 4 if i % 8 in (0, 3) else 8
        rec = update(
            r, enc, schedule[i], ratio, c["pair_weight"] if arm == "pair" else 0.0
        )
        t.nn.utils.clip_grad_norm_(enc.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        logs.append(rec)
        if (i + 1) % 25 == 0 or i + 1 == len(schedule):
            save(state, dict(model=enc.state_dict(), opt=opt.state_dict(), logs=logs))
            print("Training", arm, i + 1, len(schedule), flush=True)
    (out / (arm + ".json")).write_text(json.dumps(logs, allow_nan=False))
    save(dest, enc.state_dict())
    state.unlink(missing_ok=True)


def tokens(s):
    return re.sub(
        r"\b(a|an|the)\b", " ", re.sub(r"[^\w ]", "", re.sub(r"\s+", " ", s.lower()))
    ).split()


def metrics(answer, golds, number=False):
    x = tokens(answer.strip().split("\n")[0])
    orig = tokens(answer)
    found = re.findall(r"\d+", answer)
    hits = []
    for gold in golds:
        y = tokens(gold)
        common = sum((Counter(x) & Counter(y)).values())
        hits.append(
            (
                2 * common / max(1, len(x) + len(y)),
                int(x == y),
                int(bool(y) and " " + " ".join(y) + " " in " " + " ".join(orig) + " "),
            )
        )
    f1, em, recall = map(max, zip(*hits))
    if number:
        f1 = em = recall = int(bool(found) and found[0] in golds)
    return dict(f1=f1, em=em, recall=recall)


@t.no_grad()
def predict(r, enc, policy, row, ratio, number=False):
    doc = document(r, row)
    z, meta = encode(r, enc, doc, ratio, policy)
    q = prompt(r, row)
    answer = r.generate(z, q, steps=32)
    a = target(r, row, False)
    return dict(
        id=row["source_id"],
        answer=answer,
        nll=-float(r.logprob(z, q, a).mean()),
        tokens=len(doc),
        **metrics(answer, row["answers"], number),
        **meta,
    )


def assess(r, enc, policy, row, ratio, task):
    if task != "Edits":
        return predict(r, enc, policy, row, ratio, task in ("RULER", "Archive"))
    x, y = [predict(r, enc, policy, z, ratio) for z in row]
    return dict(
        id=x["id"],
        f1=x["em"] * y["em"],
        em=x["em"] * y["em"],
        recall=x["recall"] * y["recall"],
        changed=int(tokens(x["answer"]) != tokens(y["answer"])),
        nll=(x["nll"] + y["nll"]) / 2,
        before=x["answer"],
        after=y["answer"],
        tokens=x["tokens"] + y["tokens"],
        slots=x["slots"] + y["slots"],
        hard=x["hard"] + y["hard"],
        complete=x["complete"] and y["complete"],
    )
