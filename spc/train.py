import copy
import json
import random
import time

import torch as t
from torch.nn import functional as F

from .model import gather
from .routing import uniform


@t.no_grad()
def teacher(r, p):
    if not hasattr(p, "ref"):
        p.ref = t.stack([r.score(r.emb(d), p.prompt) for d in p.docs]).detach()
    return p.ref


def objective(logits, a, y, mode, beta, other=None):
    e = (logits.log_softmax(-1) * 0.5).exp() - (a.log_softmax(-1) * 0.5).exp()
    point = e.square().sum(-1).mean()
    ce = F.cross_entropy(logits, y)
    eligible = bool((a.argmax(-1) == y).all())
    delta = (e[1] - e[0]).square().sum() if eligible else point * 0
    if mode == "wrong":
        if other is None:
            raise ValueError("missing unmatched pair")
        wrong = (other.log_softmax(-1) * 0.5).exp()
        student = (logits.log_softmax(-1) * 0.5).exp()
        delta = (
            ((student[1] - student[0]) - (wrong[1] - wrong[0])).square().sum()
            if eligible
            else point * 0
        )
    if mode == "single":
        return F.cross_entropy(logits[:1], y[:1]) + e[0].square().sum()
    if mode == "only":
        return ce + delta
    if mode == "scaled":
        return ce + (1 + 2 * beta) * point
    if mode == "norm":
        return ce + (point + beta * delta) / (1 + 2 * beta)
    return ce + point + (beta * delta if mode in ["pair", "wrong"] else 0)


def paired(r, enc, p, plan, mode, beta, div=1, replay=True, other=None):
    a = teacher(r, p)
    y = t.tensor(p.gold, device=r.device)

    def run(doc):
        if mode == "pool":
            raw = r.emb(doc).float()
            x = t.cat(
                [
                    enc.down(F.adaptive_avg_pool1d(chunk.T, m).T)
                    for chunk, m in zip(raw.split(enc.L), plan)
                ]
            )
            z = (F.normalize(enc.out(x), dim=-1) * raw.size(1) ** 0.5 * enc.gain).to(
                r.embed.weight.dtype
            )
        else:
            z = gather(r.encode(enc, doc)[0], plan)
        return r.score(z, p.prompt)

    with t.set_grad_enabled(not replay):
        b = t.stack([run(d) for d in p.docs])
    if replay:
        b.requires_grad_()
    loss = objective(b, a, y, mode, beta, other) / div
    if replay:
        grad = t.autograd.grad(loss, b)[0]
        for d, g in zip(p.docs, grad):
            run(d).backward(g)
    else:
        loss.backward()
    return float(loss.detach()), int((a.argmax(-1) != y).any())


def qa_loss(r, enc, item, ratio):
    d = r.tok(item["context"])[:2048]
    q = r.tok("\n" + item["question"] + "\nAnswer:")
    a = r.tok(" " + item["answers"][0])[:32]
    z = gather(r.encode(enc, d)[0], uniform(len(d), enc.L, ratio))
    with t.no_grad():
        lp = r.read(r.emb(d), q + a[:-1], len(a)).log_softmax(-1)
    lq = r.read(z, q + a[:-1], len(a)).log_softmax(-1)
    return (
        -lq[range(len(a)), a].mean()
        + ((0.5 * lq).exp() - (0.5 * lp).exp()).square().sum(1).mean()
    )


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    t.save(obj, tmp)
    tmp.replace(path)


def train(r, base, examples, dev, mode, seed, out, steps, beta=1.0, qa=(), stage="C"):
    c = r.c
    path = out / f"{stage}-{mode}-{beta}-{steps}.pt"
    enc = copy.deepcopy(base)
    if path.exists():
        enc.load_state_dict(t.load(path, map_location=r.device, weights_only=True))
        return enc.eval()
    opt = t.optim.AdamW(
        [p for p in enc.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01
    )
    rng = random.Random(seed)
    state = path.with_suffix(".resume")
    start = 0
    if state.exists():
        st = t.load(state, map_location=r.device, weights_only=False)
        enc.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        start = st["step"]
    acc = c["accum"]
    trainqa = [x for x in qa if x["split"] == "train"]
    begin = time.monotonic()
    tokens = skip = seen = 0
    for i in range(start, steps):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = 2e-4 * min(1, (i + 1) / max(1, 0.03 * steps))
        total = 0
        for j in range(acc):
            p = rng.choice(examples)
            ratio = (
                2
                if stage == "A"
                else [2, 4][(i * acc + j) % 2]
                if stage == "B"
                else rng.choice([2, 4, 8] if stage == "C" else [2, 4, 8, 16, 32, 64])
            )
            if (i * acc + j) % 8 == 7 and trainqa and stage != "A":
                loss = qa_loss(r, enc, rng.choice(trainqa), ratio) / acc
                loss.backward()
                total += float(loss.detach())
                continue
            if mode == "reconstruction" or (stage == "B" and (i * acc + j) % 4 == 2):
                d = p.docs[0]
                k = rng.randrange(len(d) - 12)
                a = d[k : k + 12]
                z = gather(r.encode(enc, d)[0], uniform(len(d), enc.L, ratio))
                loss = (
                    -r.logprob(z, r.tok(f"\nCopy tokens at offset {k}:"), a).mean()
                    / acc
                )
                loss.backward()
                total += float(loss.detach())
                continue
            plan = uniform(len(p.docs[0]), enc.L, ratio)
            if stage not in ("A", "B") and i % 4 == 3:
                plan = tuple(rng.choice([8, 16, 32, 64]) for _ in plan)
            other = None
            if mode == "wrong":
                index = (i * acc + j) % len(examples)
                while examples[index].gid == p.gid:
                    index = (index + 1) % len(examples)
                other = teacher(r, examples[index])
            value, ignored = paired(r, enc, p, plan, mode, beta, acc, other=other)
            seen += 1
            tokens += sum(map(len, p.docs))
            skip += ignored
            total += value
        norm = t.nn.utils.clip_grad_norm_(enc.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            from .evaluate import evaluate

            with t.no_grad():
                valid = {
                    str(k): sum(
                        evaluate(r, enc, x, k, "pool" if mode == "pool" else "soft")[
                            "correct"
                        ]
                        for x in dev[:16]
                    )
                    / len(dev[:16])
                    for k in [4, 8]
                }
            record = dict(
                stage=stage,
                mode=mode,
                beta=beta,
                step=i + 1,
                loss=total,
                grad=float(norm),
                valid=valid,
                elapsed=time.monotonic() - begin,
                paired_tokens=tokens,
                teacher_ignored=skip / max(seen, 1),
                peak=t.cuda.max_memory_allocated() if not r.tiny else 0,
            )
            print(record, flush=True)
            with (out / "training.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            save(
                state,
                dict(
                    step=i + 1,
                    model=enc.state_dict(),
                    opt=opt.state_dict(),
                    rng=rng.getstate(),
                ),
            )
    save(path, enc.state_dict())
    state.unlink(missing_ok=True)
    return enc.eval()
