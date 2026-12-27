"""Build a portable review from atomic records, including every failed speed job."""

import csv, html, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def read(p):
    return json.loads(p.read_text())


def report(out):
    cfg = read(out / "manifest.json")
    g = "T" in cfg["config"]
    title = (
        ("KVQuota" if g else "SpanFuse")
        + " V4 • Direct"
        + (" • smoke only" if cfg["quick"] else "")
    )
    rows = [r for f in sorted((out / "jobs").glob("*.json")) for r in read(f)["data"]]
    quality = [x for x in rows if "task" in x]
    arms = sorted({x["arm"] for x in quality})
    body = [
        f'<meta charset="utf-8"><style>body{{max-width:1120px;margin:4% auto;font:16px system-ui;color:#162d46}}td,th{{padding:6px 10px;text-align:right;border-bottom:1px solid #dde}}img{{width:100%}}a{{color:teal}}</style><h1>{title}</h1>',
        "<p>Latency in ms · Throughput in output tokens/s · Peak PyTorch allocation in GiB. Paired percentile intervals are exploratory.</p>",
    ]

    def table(name, data):
        if not data:
            return
        keys = list(dict.fromkeys(k for r in data for k in r))
        with (out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(data)
        body.append(
            f'<h2><a href="{name}.csv">{name}</a></h2><div style="overflow:auto"><table><tr>'
            + "".join(f"<th>{k}</th>" for k in keys)
            + "</tr>"
        )
        for row in data:

            def fmt(x):
                return f"{x:.5g}" if isinstance(x, float) else html.escape(str(x))

            body.append(
                "<tr>"
                + "".join("<td>" + fmt(row.get(k, "—")) + "</td>" for k in keys)
                + "</tr>"
            )
        body.append("</table></div>")

    rng = np.random.default_rng(817)
    summary = []
    paired = []
    speed = []
    for task in sorted({x["task"] for x in quality}):

        def values(a):
            return {x["i"]: x for x in quality if x["arm"] == a and x["task"] == task}

        key = {"quality": "kl", "retrieval": "hit"}.get(task, "f1")
        for a in arms:
            v = values(a)
            if not v:
                continue
            mean = lambda k: float(np.mean([r[k] for r in v.values()]))
            data = dict(task=task, arm=a, N=len(v))
            if task == "quality":
                data.update(
                    PPL=np.exp(mean("nll")),
                    KL=mean("kl"),
                    top1=mean("top1"),
                    KV_MiB=mean("kv"),
                    compression_ms=mean("compress"),
                )
            else:
                data.update(score_pct=100 * mean(key))
                if not g:
                    data.update(
                        slots=mean("slots"),
                        original_pct=100 * mean("hard") / mean("slots"),
                        NLL=mean("nll"),
                    )
            summary.append(data)
            if a == "direct":
                continue
            w = values("direct")
            ix = sorted(v.keys() & w.keys())
            if not ix:
                continue
            d = np.array([float(w[i][key]) - float(v[i][key]) for i in ix]) * (
                1 if key == "kl" else 100
            )
            lo, hi = np.percentile(rng.choice(d, (5000, len(d))).mean(1), [2.5, 97.5])
            paired.append(
                dict(
                    task=task,
                    metric=key,
                    ref=a,
                    N=len(ix),
                    direct_minus_ref=d.mean(),
                    low95=lo,
                    high95=hi,
                )
            )
    for x in rows:
        if "status" not in x:
            continue
        samples = x.get("samples", [])
        row = dict(
            workload=x.get("corpus", x.get("length")),
            batch=x["batch"],
            arm=x["arm"],
            status=x["status"],
        )
        for k in ("tps", "decode", "ttft", "tpot", "peak", "kv", "encode_ms"):
            if samples and k in samples[0]:
                row[k] = float(
                    (max if k == "peak" else np.median)([s[k] for s in samples])
                )
        speed.append(row)

    def chart(name, data, group, metric):
        usable = [x for x in data if metric in x]
        if not usable:
            return
        groups = list(dict.fromkeys(group(x) for x in usable))
        fig, axes = plt.subplots(
            1, len(groups), figsize=(max(6, 3.7 * len(groups)), 3.6), squeeze=False
        )
        for ax, k in zip(axes[0], groups):
            part = [r for r in usable if group(r) == k]
            bars = ax.barh(
                [r["arm"] for r in part],
                [r[metric] for r in part],
                color=["#00897b" if r["arm"] == "direct" else "#637f9e" for r in part],
            )
            ax.bar_label(bars, fmt="%.3g", padding=3, fontsize=8)
            ax.set_title(k)
            ax.margins(x=0.35)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(name)
        fig.tight_layout()
        fig.savefig(out / (metric + ".svg"))
        plt.close(fig)
        body.append(f'<img src="{metric}.svg">')

    chart("Quality • higher is better", summary, lambda r: r["task"], "score_pct")
    chart("KL • lower is better", summary, lambda r: r["task"], "KL")
    chart(
        "End-to-end tokens/s",
        speed,
        lambda r: f"{r['workload']} / B{r['batch']}",
        "tps",
    )
    chart(
        "Time to first token (ms)",
        speed,
        lambda r: f"{r['workload']} / B{r['batch']}",
        "ttft",
    )
    if g:
        chart(
            "Decode tokens/s",
            speed,
            lambda r: f"{r['workload']} / B{r['batch']}",
            "decode",
        )
    table("quality", summary)
    table("paired", paired)
    table("speed", speed)
    # Prespecified gates. A missing measurement never passes.
    if not cfg["quick"]:
        checks = []

        def check(name, value, target, lower=True):
            ok = value is not None and (value >= target if lower else value <= target)
            checks.append(
                dict(
                    metric=name,
                    value=value,
                    rule=(">=" if lower else "<=") + str(target),
                    passed=ok,
                )
            )

        if g:
            from scipy.stats import beta

            def robust(x):
                return max(x.mean(), (x.sum() - x.min()) / (len(x) - 1))

            def seq(task, arm, key):
                return np.array(
                    [
                        x[key]
                        for x in sorted(quality, key=lambda r: r["i"])
                        if x["task"] == task and x["arm"] == arm
                    ]
                )

            a = seq("quality", "direct", "kl")
            if len(a) > 1:
                check("robust KL", robust(a), 0.002, False)
                check(
                    "robust PPL change (%)",
                    100
                    * np.expm1(
                        robust(
                            seq("quality", "direct", "nll")
                            - seq("quality", "full", "nll")
                        )
                    ),
                    0.5,
                    False,
                )
            full = seq("retrieval", "full", "hit")
            if len(full):
                n = int(full.sum())
                lost = int((full & ~seq("retrieval", "direct", "hit")).sum())
                check(
                    "lost retrieval upper95",
                    1.0 if lost == n else beta.ppf(0.95, lost + 1, n - lost),
                    0.05,
                    False,
                )
        else:
            for task in ("SQuAD", "HotpotQA", "Edits", "Archive", "RULER"):
                delta = next(
                    (
                        x["low95"]
                        for x in paired
                        if x["task"] == task and x["ref"] == "v3"
                    ),
                    None,
                )
                check(
                    task + " vs V3 lower95 (pp)",
                    delta,
                    -2 if task in ("SQuAD", "HotpotQA") else 0,
                )
                if task in ("Archive", "RULER"):
                    score = next(
                        (
                            r["score_pct"]
                            for r in summary
                            if r["arm"] == "direct" and r["task"] == task
                        ),
                        None,
                    )
                    check(task + " recall (%)", score, 80)
        for x in speed:
            if x["arm"] != "direct":
                continue
            for ref in ["biased", "v3", "v4"] if g else ["full", "v3", "v4"]:
                baseline = next(
                    (
                        z.get("tps")
                        for z in speed
                        if z["arm"] == ref
                        and z["batch"] == x["batch"]
                        and z["workload"] == x["workload"]
                    ),
                    None,
                )
                ratio = x["tps"] / baseline if baseline and "tps" in x else None
                check(
                    f"{x['workload']} B{x['batch']} throughput / {ref}",
                    ratio,
                    0.95 if ref in ("v3", "v4") else 1,
                )
        if g:
            for x in speed:
                if x["arm"] == "direct":
                    prior = next(
                        (
                            z.get("ttft")
                            for z in speed
                            if z["arm"] == "v3"
                            and z["batch"] == x["batch"]
                            and z["workload"] == x["workload"]
                        ),
                        None,
                    )
                    check(
                        f"{x['workload']} B{x['batch']} TTFT / v3",
                        x["ttft"] / prior if "ttft" in x and prior else None,
                        1.0,
                        False,
                    )
        else:
            for a in ("raw", "v4"):
                for task in ("SQuAD", "HotpotQA"):
                    delta = next(
                        (
                            x["low95"]
                            for x in paired
                            if x["task"] == task and x["ref"] == a
                        ),
                        None,
                    )
                    check(task + " vs " + a + " lower95 (pp)", delta, 0)
        table("checks", checks)
    if (out / "probe-audit.json").exists():
        audit = read(out / "probe-audit.json")
        table(
            "layer0_probe_mse",
            [
                dict(arm=a, fit=f, other_queries=h)
                for a, f, h in zip(audit["arms"], audit["probes"], audit["heldout"])
            ],
        )

    if (out / "visibility.json").exists():
        audit = read(out / "visibility.json")
        table(
            "training_visibility",
            [
                dict(arm=k, visible=v, total=audit["training_rows"])
                for k, v in audit["visible"].items()
            ],
        )
    (out / "index.html").write_text("".join(body))
    print(out / "index.html")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
