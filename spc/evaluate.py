import collections
import itertools
import math
import re

import numpy as np
import torch as t

from .data import seed
from .model import gather
from .routing import (
    allocate,
    audit81,
    fit,
    lengths,
    menus,
    predict,
    risks,
    slack,
    uniform,
)
from .train import teacher


@t.no_grad()
def evaluate(r, enc, p, ratio, mode="soft", plans=None, banks=None):
    a = teacher(r, p)
    preds = []
    m = []
    actual = []
    for i, d in enumerate(p.docs):
        plan = uniform(len(d), enc.L, ratio) if plans is None else plans[i]
        if mode == "full" or plan is None:
            preds.append(a[i])
            m.append(len(d))
            actual.append(None)
            continue
        if mode == "empty":
            z = r.emb([])
        elif mode == "wrongdoc":
            z = r.emb(p.docs[1 - i])
        elif mode == "truncate":
            k = sum(plan)
            z = r.emb(d[: k // 2] + d[-(k - k // 2) :])
        elif mode == "pool":
            raw = r.emb(d).float()
            z = t.cat(
                [
                    enc.down(t.nn.functional.adaptive_avg_pool1d(x.T, mx).T)
                    for x, mx in zip(raw.split(enc.L), plan)
                ]
            )
            z = (
                t.nn.functional.normalize(enc.out(z), dim=-1)
                * math.sqrt(raw.size(1))
                * enc.gain
            ).to(r.embed.weight.dtype)
        else:
            bank = banks[i] if banks else r.encode(enc, d)[0]
            z = gather(bank, plan)
        preds.append(r.score(z, p.prompt))
        m.append(len(z))
        actual.append(plan)
    b = t.stack(preds)
    y = t.tensor(p.gold, device=r.device)
    h = a.argmax(-1).tolist()
    u = b.argmax(-1).tolist()
    return dict(
        gid=p.gid,
        kind=p.kind,
        evidence=p.evidence,
        distance=abs(p.evidence - p.other),
        n=sum(map(len, p.docs)),
        m=sum(m),
        q=2 * (len(p.prompt) + len(r.sys)),
        slots=actual,
        gold=p.gold,
        teacher=h,
        pred=u,
        correct=int(u == p.gold),
        base=int(h == p.gold),
        changed=p.gold[0] != p.gold[1],
        consistent=int(u[0] == u[1]),
        bypass=sum(z is None for z in actual) / 2,
        **risks(a, b, y, r.c.get("beta", 1.0)),
    )


def normalize(s):
    return re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w ]", "", s.lower())).split()


def scores(s, a):
    x, y = normalize(s), normalize(a)
    n = sum((collections.Counter(x) & collections.Counter(y)).values())
    return int(x == y), 2 * n / max(1, len(x) + len(y))


@t.no_grad()
def qa_eval(r, enc, rows, ratio, method, head=None):
    for x in rows:
        d = r.tok(x["context"])
        q = r.tok("\n" + x["question"] + x.get("suffix", "\nAnswer:"))
        gold = r.tok(" " + x["answers"][0])
        if (
            not d
            or len(d) > 256 * enc.L
            or len(d) + len(q) + len(gold) + len(r.sys)
            >= r.model.config.max_position_embeddings
        ):
            yield dict(
                source_id=x["source_id"], status="length_limit", dataset=x["dataset"]
            )
            continue
        z = r.emb(d)
        plan = None
        if method != "Full":
            bank, h = r.encode(enc, d)
            plan = uniform(len(d), enc.L, ratio)
            if head:
                from .routing import exact_plan

                plan = exact_plan(head(h.cpu()), lengths(len(d), enc.L), sum(plan))
            if plan is not None:
                z = gather(bank, plan)
        ans = r.generate(z, q, steps=128 if x["dataset"].startswith("RULER") else 32)
        lp = r.logprob(z, q, gold)
        em, f1 = max(scores(ans, v) for v in x["answers"])
        recall = (
            sum(v.lower() in ans.lower() for v in x["answers"]) / len(x["answers"])
            if x["dataset"].startswith("RULER")
            else None
        )
        yield dict(
            source_id=x["source_id"],
            dataset=x["dataset"],
            status="ok",
            em=em,
            needle_recall=recall,
            f1=f1,
            answer=ans,
            gold=x["answers"],
            target=len(gold),
            nll_sum=-float(lp.sum()),
            n=len(d),
            m=len(z),
            q=len(q) + len(r.sys),
            plan=plan,
        )


@t.no_grad()
def banks_for(r, enc, p):
    return list(zip(*(r.encode(enc, d) for d in p.docs)))


@t.no_grad()
def sample(r, enc, group, exact=False):
    p = group[0]
    banks, h = banks_for(r, enc, p)
    n = p.nseg
    rng = np.random.default_rng(seed(p.gid))
    if exact:
        plans = list(itertools.product([8, 16, 32], repeat=4))
    else:
        plans = [(k,) * n for k in [2, 4, 8, 16, 32, 64]]
        for _ in range(4):
            i, j = rng.choice(n, 2, replace=False)
            a = [16] * n
            a[i] = 8
            plans.append(tuple(a))
            # Three lengths 8,8,32 use the same budget as 16,16,16.
            a[j] = 32
            a[next(k for k in range(n) if k not in (i, j))] = 8
            plans.extend(
                [tuple(a), tuple(map(int, rng.choice([2, 4, 8, 16, 32, 64], n)))]
            )
        plans = list(dict.fromkeys(plans))
    rows = []
    for plan in plans:
        results = [evaluate(r, enc, x, 1, plans=[plan] * 2, banks=banks) for x in group]
        rows.append(
            {
                k: float(np.mean([x[k] for x in results]))
                for k in ["point", "delta", "loss", "nll", "common", "direct", "flip"]
            }
        )
    return h[0].cpu(), plans, rows


def pairs(data):
    return [data[i : i + 2] for i in range(0, len(data), 2)]


@t.no_grad()
def route(r, enc, group, head, key, qs=None):
    p = group[0]
    banks, h = banks_for(r, enc, p)
    menus2 = [menus(head, x.cpu(), [enc.L] * p.nseg) for x in h]
    records = {}
    for y, plan in menus2[0]:
        rows = [evaluate(r, enc, x, 1, plans=[plan] * 2, banks=banks) for x in group]
        records[sum(plan)] = (float(np.mean([v[key] for v in rows])) - y, rows, y)
    residual = max(v[0] for v in records.values())
    if qs is None:
        return residual
    output = []
    for alpha, q in qs.items():
        plans = [allocate(m, q, r.c["epsilon"]) for m in menus2]
        obs = sum(records[sum(plans[0])][::2]) if plans[0] else 0.0
        for independent in (False, True):
            for x in group:
                row = evaluate(
                    r,
                    enc,
                    x,
                    1,
                    plans=plans if independent else [plans[0]] * 2,
                    banks=banks,
                )
                row.update(
                    alpha=alpha,
                    slack=q if math.isfinite(q) else None,
                    independent=independent,
                    covered=None if independent else residual <= q,
                    violation=None if independent else obs > r.c["epsilon"],
                    accepted=None if independent else plans[0] is not None,
                )
                output.append(row)
    return records, output


def allocation(r, enc, train, dev, cal, test, ood, small, out, emit):
    from .train import save

    def collect(data, name, n):
        path = out / (name + ".pt")
        if path.exists():
            return t.load(path, weights_only=False)
        chunks = out / (name + "-parts")
        chunks.mkdir(exist_ok=True)
        vals = []
        for i, g in enumerate(pairs(data)[:n]):
            dest = chunks / f"{i}.pt"
            if not dest.exists():
                save(dest, sample(r, enc, g))
            vals.append(t.load(dest, weights_only=False))
        save(path, vals)
        return vals

    def routed(data, domain, head, key, qs=None):
        folder = out / "route-parts"
        folder.mkdir(exist_ok=True)
        groups = pairs(data)
        for start in range(0, len(groups), 10):
            dest = folder / f"{domain}-{key}-{start}.pt"
            chunk = groups[start : start + 10]
            if not dest.exists():
                save(dest, [route(r, enc, g, head, key, qs) for g in chunk])
            yield from zip(chunk, t.load(dest, weights_only=False), strict=True)

    fitset = collect(train, "cost_train", r.c["route_train"])
    valid = collect(dev, "cost_dev", min(50, r.c["dev"]))
    exhaustive = [sample(r, enc, g, True) for g in pairs(small)]
    from .features import features

    def augment(records, source):
        return [features(r, g[0], s[0]) for s, g in zip(records, pairs(source))]

    trainfeatures = augment(fitset, train)
    devfeatures = augment(valid, dev)
    oraclefeatures = augment(exhaustive, small)
    for name in ("density", "energy", "pca"):

        def swapped(values, featureset):
            return [(a[name], *v[1:]) for a, v in zip(featureset, values)]

        proxy = fit(
            swapped(fitset, trainfeatures), swapped(valid, devfeatures), "loss", r.c
        )
        for i, (x, plans, rows) in enumerate(swapped(exhaustive, oraclefeatures)):
            real = [v["loss"] for v in rows]
            pred = predict(proxy, x, plans).tolist()
            emit(
                "oracle",
                dict(
                    gid=small[2 * i].gid,
                    method=name,
                    actual=real,
                    predictions=pred,
                    **audit81(plans, real, pred, r.c["epsilon"]),
                ),
            )
    for key in ("nll", "point", "delta", "loss", "common", "direct", "flip"):
        head = fit(fitset, valid, key, r.c)
        save(out / f"head-{key}.pt", head.state_dict())
        for i, (x, plans, rows) in enumerate(exhaustive):
            real = [v[key] for v in rows]
            pred = predict(head, x, plans).tolist()
            emit(
                "oracle",
                dict(
                    gid=small[2 * i].gid,
                    method=key,
                    actual=real,
                    predictions=pred,
                    **audit81(plans, real, pred, r.c["epsilon"]),
                ),
            )
        qs = {}
        if key in ("common", "direct", "flip", "loss"):
            residuals = [v for _, v in routed(cal, "cal", head, key)]
            qs = {a: slack(residuals, a) for a in [0.05, 0.1]}
            import json

            (out / f"calibration-{key}.json").write_text(
                json.dumps(
                    dict(
                        residuals=residuals,
                        slack={
                            str(a): q if math.isfinite(q) else None
                            for a, q in qs.items()
                        },
                    )
                )
            )
        for domain, data in [("test", test), ("ood", ood)]:
            for group, (records, control) in routed(data, domain, head, key, qs):
                for size, (diff, rows, y) in records.items():
                    for row in rows:
                        emit(
                            "scores",
                            dict(
                                row,
                                method="DP-" + key,
                                ratio=group[0].nseg * enc.L // size,
                                domain=domain,
                                predicted=y,
                                observed=y + diff,
                            ),
                        )
                for row in control:
                    emit("risk", dict(row, method=key, domain=domain))
        yield key, head
