"""Controlled MANTA and FlexComp study on the frozen SPC reader."""

import collections
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import torch as t
from torch import nn
from torch.nn import functional as F

from spc.data import natural
from spc.evaluate import scores
from spc.model import Reader
from spc.train import save

K = (2, 4, 8, 16)


def label(values):
    if values[-1] < 0.5:
        return None
    return next(i for i, x in enumerate(values) if x >= values[-1] - 0.1)


def rouge1(s, a):
    def bag(x):
        return collections.Counter(re.findall(r"[a-z0-9]+", x.lower()))

    u, v = bag(s), bag(a)
    return 2 * sum((u & v).values()) / max(1, u.total() + v.total())


def cascade(rows, thresholds):
    for i, row in enumerate(rows):
        if i == len(rows) - 1 or row["confidence"] >= thresholds[i]:
            return i


def calibrate(rows):
    # Smallest mean slot count within one F1 point of the largest budget.
    from itertools import product

    def metric(ids):
        return sum(r[i]["f1"] for r, i in zip(rows, ids)) / len(rows)

    target = metric([-1] * len(rows)) - 0.01
    best = (float("inf"), 0, ())
    for th in product([-100.0, -2.0, -1.0, -0.5, -0.25, -0.1, 0.0], repeat=len(K) - 1):
        ids = [cascade(r, th) for r in rows]
        v = metric(ids)
        if v >= target:
            best = min(best, (sum(r[i]["slots"] for r, i in zip(rows, ids)), -v, th))
    return best[-1]


class Flex(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.enc = r.encoder()
        h = r.c["width"]
        self.project = nn.Sequential(
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, r.embed.weight.shape[1], bias=False),
        )
        self.kembed = nn.Embedding(len(K), h)

    def forward(self, r, chunks, k=None):
        e = self.enc
        L = e.L
        inputs = chunks
        lengths = t.tensor([len(x) for x in inputs], device=r.device)
        ids = t.tensor([x + [0] * (L - len(x)) for x in inputs], device=r.device)
        mask = t.arange(L, device=r.device)[None] >= lengths[:, None]
        y = e.down(r.embed(ids).float()) + 0.05 * e.pos.weight[None]
        for block in e.blocks:
            y = block(y, mask)
        if k is None:
            return y.masked_fill(mask[..., None], 0).sum((0, 1)) / lengths.sum()
        query = e.query[:k] + self.kembed.weight[K.index(k)]
        states = e.cross(
            query.expand(len(chunks), -1, -1),
            y,
            y,
            key_padding_mask=mask,
            need_weights=False,
        )[0]
        z = states.flatten(0, 1)
        out = (
            F.normalize(self.project(z), dim=-1)
            * math.sqrt(r.embed.weight.size(1))
            * e.gain
        )
        return out.to(r.embed.weight.dtype)


def inputs(r, x):
    d = r.tok(x["context"])[: 32 * r.c["span"]]
    chunks = [d[i : i + r.c["span"]] for i in range(0, len(d), r.c["span"])]
    return chunks, r.tok(x["question"]), r.tok("\n" + x["question"] + "\nAnswer:")


@t.no_grad()
def answer(r, x, z, steps):
    q = inputs(r, x)[2]
    cache = None
    a = t.cat((r.emb(r.sys), z, r.emb(q)))[None]
    ids = []
    lp = []
    for _ in range(steps):
        o = r.model(
            inputs_embeds=a, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        v = o.logits[0, -1].float().log_softmax(0)
        i = int(v.argmax())
        lp.append(float(v[i]))
        if i == r.tokenizer.eos_token_id:
            break
        ids.append(i)
        a = r.emb([i])[None]
        cache = o.past_key_values
    pred = r.tokenizer.decode(ids, skip_special_tokens=True)
    return dict(
        source_id=x["source_id"],
        slots=len(z),
        confidence=sum(lp) / len(lp),
        answer=pred,
        f1=max(scores(pred, v)[1] for v in x["answers"]),
        rouge=max(rouge1(pred, v) for v in x["answers"]),
    )


def train(r, rows, folder):
    t.manual_seed(17)
    model = Flex(r).to(r.device)
    name = "flexcomp"
    path = folder / (name + ".pt")
    if path.exists():
        model.load_state_dict(t.load(path, weights_only=True, map_location=r.device))
        return model.eval()
    opt = t.optim.AdamW(model.parameters(), lr=2e-4)
    state = path.with_suffix(".resume")
    start = 0
    if state.exists():
        start, w, o = t.load(state, weights_only=True, map_location=r.device)
        model.load_state_dict(w)
        opt.load_state_dict(o)
    for i, x in enumerate(rows[start:], start):
        chunks, q, prompt = inputs(r, x)
        gold = r.tok(" " + x["answers"][0])[:64] + [
            r.tokenizer.eos_token_id % r.embed.num_embeddings
        ]
        z = model(r, chunks, random.Random(17 + i).choice(K))
        loss = -r.logprob(z, prompt, gold).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 100 == 0:
            print(name, i + 1, float(loss), flush=True)
            save(state, (i + 1, model.state_dict(), opt.state_dict()))
    save(path, model.state_dict())
    state.unlink(missing_ok=True)
    return model.eval()


def predictor(X, Y, h):
    if not Y:
        return None
    head = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, len(K)))
    y = t.tensor(Y)
    x = t.stack(X)
    w = 1 / y.bincount()[y].float()
    opt = t.optim.AdamW(head.parameters(), lr=0.001)
    for _ in range(200):
        i = t.multinomial(w, 64, replacement=True)
        loss = F.cross_entropy(head(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


def run(root, tiny=False):
    folder = root / "papers"
    folder.mkdir(parents=True, exist_ok=True)
    c = json.loads((root / "manifest.json").read_text())["config"]
    t.manual_seed(17)
    r = Reader(c, tiny)
    data = natural()

    def select(split, n):
        return [v for v in data if v["split"] == split][: (2 if tiny else n)]

    tr = select("train", c.get("flex_train", 2000))
    dev = select("pilot", c.get("flex_dev", 128))
    test = select("test", c.get("qa_count", 200))
    assert tr and dev and test
    meta = dict(
        config=c,
        digest=hashlib.sha256(
            b"".join(
                p.read_bytes()
                for p in sorted(
                    [
                        Path(__file__),
                        Path("baselines/shared.py"),
                        Path("data/qa.jsonl"),
                        root / "manifest.json",
                        *(
                            root / "17" / f
                            for f in ("elastic.pt", "encoder.pt", "head-loss.pt")
                        ),
                        Path("data/bench.jsonl"),
                        *Path("spc").glob("*.py"),
                    ]
                )
            )
        ).hexdigest(),
        tiny=tiny,
    )
    manifest = folder / "manifest.json"
    if manifest.exists() and json.load(manifest.open()) != meta:
        raise ValueError("archive previous papers output first")
    manifest.write_text(json.dumps(meta))
    from .shared import prepare

    compare = prepare(r, root / "17")
    flex = train(r, tr, folder)
    if not tiny:
        hotpot = list(
            x
            for x in map(json.loads, Path("data/bench.jsonl").open())
            if x["dataset"] == "HotpotQA"
        )
        test.extend(hotpot[: c.get("qa_count", 200)])
    (folder / "items.json").write_text(json.dumps(test))

    def sweep(rows, tag):
        result = []
        with t.no_grad():
            for i, x in enumerate(rows):
                dest = folder / f"{tag}-{i}.pt"
                if not dest.exists():
                    if i % 25 == 0:
                        print("QA", tag, i, len(rows), flush=True)
                    d, q, _ = inputs(r, x)
                    h = flex(r, d).cpu()

                    def score(z):
                        return dict(
                            answer(r, x, z, 2 if tiny else 32),
                            tokens=sum(map(len, d)),
                            truncated=len(r.tok(x["context"])) > sum(map(len, d)),
                        )

                    res = [score(flex(r, d, k)) for k in K]
                    other = {}
                    if tag == "test":
                        other["Full"] = score(r.emb(sum(d, [])))
                        for key, z in compare(d, K):
                            other[key] = score(z)
                    save(dest, (h, res, other))
                result.append(t.load(dest, weights_only=True))
        return result

    X = []
    Y = []
    for h, res, _ in sweep(tr, "train"):
        y = label([v["rouge"] for v in res])
        if y is not None:
            X.append(h)
            Y.append(y)
    t.manual_seed(173)
    head = predictor(X, Y, c["width"])
    if head is not None:
        save(folder / "predictor.pt", head.state_dict())
    th = calibrate([v for _, v, _ in sweep(dev, "pilot")])
    rows = []
    for x, (h, res, other) in zip(test, sweep(test, "test"), strict=True):
        for k, v in zip(K, res):
            other[f"FlexComp-{k}"] = v
        i = cascade(res, th)
        other["FlexComp-cascade"] = dict(res[i], passes=i + 1)
        if head is not None:
            other["FlexComp-predictor"] = res[int(head(h).argmax())]
        rows.extend(dict(dataset=x["dataset"], method=k, **v) for k, v in other.items())
    (folder / "scores.json").write_text(json.dumps(rows))
    (folder / "routing.json").write_text(
        json.dumps(
            dict(
                thresholds=th,
                labels=dict(collections.Counter(Y)),
                predictor=head is not None,
            )
        )
    )
    print(folder, len(rows), len(Y), "valid predictor labels")


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--check" in sys.argv)
