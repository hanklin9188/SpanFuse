from collections import defaultdict

import numpy as np


def contrasts(rows, qa, reps, seeds):
    """Cluster by original document across seeds. No resampling questions."""
    idx = defaultdict(dict)
    nat = defaultdict(dict)
    for x in rows:
        if x["domain"] != "test":
            continue
        idx[x["method"], x["ratio"]][x["seed"], x["gid"], x["kind"]] = x["correct"]
    for x in qa:
        if x["domain"] == "test" and x["status"] == "ok":
            nat[x["method"], x["ratio"]][x["seed"], x["source_id"]] = x["f1"]

    def contrast(a, b):
        if not a or not b or a.keys() != b.keys():
            return {}
        g = defaultdict(list)
        for k in a:
            g[k[1]].append(a[k] - b[k])
        xs = np.array([np.mean(x) for x in g.values()]) * 100
        rng = np.random.default_rng(42)
        means = np.concatenate(
            [
                rng.choice(xs, (min(reps - i, 250), len(xs))).mean(1)
                for i in range(0, reps, 250)
            ]
        )
        low, one, high = np.percentile(means, [2.5, 5, 97.5])
        return dict(
            groups=len(xs), delta=float(xs.mean()), low=low, lower95=one, high=high
        )

    for (m, k), a in list(idx.items()):
        if m not in ("Pair", "DP-loss", "B3", "DP-nll"):
            continue
        refs = ["Full"] + (
            ["B3"] if m == "Pair" else ["DP-nll"] if m == "DP-loss" else []
        )
        for ref in refs:
            key = ref, 1 if ref == "Full" else k
            main = contrast(a, idx[key])
            other = contrast(nat[m, k], nat[key])
            if not main:
                continue
            complete = len({i[0] for i in a}) == seeds
            yield dict(
                method=m,
                ratio=k,
                reference=ref,
                **main,
                qa_pp=other.get("delta"),
                qa_lower95=other.get("lower95"),
                quality_pass=bool(main["lower95"] >= -3 and other["lower95"] >= -2)
                if ref == "Full" and other and complete
                else None,
            )


def geometry_regression(rows):
    """Group-held-out R², with training-fold centering and no held-out features."""
    if len({r["gid"] for r in rows}) < 10:
        return []
    report = []
    for seed in sorted({r["seed"] for r in rows}):
        sample = [r for r in rows if r["seed"] == seed]
        y = np.array([r["delta"] for r in sample])
        if y.var() == 0:
            continue
        fold = np.array([r["gid"] % 5 for r in sample])
        base = None
        for extra in [[], ["k95"], ["k95", "truncated"]]:
            keys = ["context_length", "entities", "energy"] + extra
            x = np.array([[r[k] for k in keys] for r in sample], dtype=float)
            pred = np.empty_like(y)
            for f in np.unique(fold):
                train = fold != f
                scale = x[train].std(0)
                scale[scale < 1e-15] = 1
                z = (x - x[train].mean(0)) / scale
                w = np.linalg.solve(
                    z[train].T @ z[train] + np.eye(len(keys)) * 1e-4,
                    z[train].T @ (y[train] - y[train].mean()),
                )
                pred[~train] = z[~train] @ w + y[train].mean()
            val = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            if base is None:
                base = val
            report.append(
                dict(
                    seed=seed,
                    features="+".join(keys),
                    documents=len(sample),
                    r2=val,
                    increment=val - base,
                )
            )
    return report
