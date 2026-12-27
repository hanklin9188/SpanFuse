"""Build a portable review from atomic records, including every failed speed job."""

import csv
import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(p):
    return json.loads(p.read_text())


def tex_panels(out, metric, groups, data, group, quick, g):
    """One independent PGFPlots panel per workload, including its exact values."""
    title = {
        "score_pct": "Score (points)",
        "KL": "KL divergence",
        "tps": "End to end (tokens/s)",
        "ttft": "First token (ms)",
        "decode": "Decode (tokens/s)",
    }[metric]
    color = "00786E" if g else "A65317"
    labels = []
    for k in groups:
        part = [r for r in data if group(r) == k]
        label = ("Smoke / " if quick else "") + k + " / " + title
        file = out / (metric + "-" + k.replace(" / ", "-") + ".tex")
        names = ",".join(r["arm"] for r in part)
        body = (
            r"""\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{accent}{HTML}{"""
            + color
            + r"""}
\begin{document}
\begin{tikzpicture}
\begin{axis}[width=15cm,height=6cm,title={"""
            + label
            + r"""},ybar,bar shift=0pt,
xtick={"""
            + ",".join(str(i) for i in range(len(part)))
            + r"""},xticklabels={"""
            + names
            + r"""},
xmin=-0.6,xmax="""
            + str(len(part) - 0.4)
            + r""",ymin=0,ymax="""
            + str(max(0.0001, max(r[metric] for r in part) * 1.25))
            + r""",
axis lines=left,ymajorgrids,grid style={gray!20},nodes near coords,
every node near coord/.append style={font=\footnotesize,/pgf/number format/precision=4}]
"""
        )
        for i, r in enumerate(part):
            fill = "accent" if r["arm"] == "guarded" else "black!45"
            body += (
                rf"\addplot[fill={fill},draw=none] coordinates {{({i},{r[metric]:.10f})}};"
                + "\n"
            )
        file.write_text(body + "\\end{axis}\n\\end{tikzpicture}\n\\end{document}\n")
        labels.append(f'<a href="{file.name}">{k}</a>')
    return "LaTeX · " + " · ".join(labels)


def report(out):
    cfg = read(out / "manifest.json")
    g = "T" in cfg["config"]
    title = (
        ("KVQuota" if g else "SpanFuse")
        + " V5 • Guarded"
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

        def values(a, task=task):
            return {x["i"]: x for x in quality if x["arm"] == a and x["task"] == task}

        key = {"quality": "kl", "retrieval": "hit"}.get(task, "f1")
        for a in arms:
            v = values(a)
            if not v:
                continue
            mean = lambda k, v=v: float(np.mean([r[k] for r in v.values()]))
            data = {"task": task, "arm": a, "N": len(v)}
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
            if a == "guarded":
                continue
            w = values("guarded")
            ix = sorted(v.keys() & w.keys())
            if not ix:
                continue
            d = np.array([float(w[i][key]) - float(v[i][key]) for i in ix]) * (
                1 if key == "kl" else 100
            )
            lo, hi = np.percentile(rng.choice(d, (5000, len(d))).mean(1), [2.5, 97.5])
            paired.append(
                {
                    "task": task,
                    "metric": key,
                    "ref": a,
                    "N": len(ix),
                    "guarded_minus_ref": d.mean(),
                    "low95": lo,
                    "high95": hi,
                }
            )
    for x in rows:
        if "status" not in x:
            continue
        samples = x.get("samples", [])
        row = {
            "workload": x.get("corpus", x.get("length")),
            "batch": x["batch"],
            "arm": x["arm"],
            "status": x["status"],
        }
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
        body.append(
            "<p>"
            + tex_panels(out, metric, groups, usable, group, cfg["quick"], g)
            + "</p>"
        )
        fig, axes = plt.subplots(
            1, len(groups), figsize=(max(6, 3.7 * len(groups)), 3.6), squeeze=False
        )
        for ax, k in zip(axes[0], groups):
            part = [r for r in usable if group(r) == k]
            bars = ax.barh(
                [r["arm"] for r in part],
                [r[metric] for r in part],
                color=["#00897b" if r["arm"] == "guarded" else "#637f9e" for r in part],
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
    expected = (4 if g else 6) if cfg["quick"] else (108 if g else 45)
    count = len(list((out / "jobs").glob("*.json")))
    bad = [x for x in speed if x["status"] != "ok"]
    body.insert(1, f"<h2>Jobs {count}/{expected} · {len(bad)} unavailable timings</h2>")
    body.insert(
        2,
        "<p>Guarded minus control, 95% paired bootstrap. KL lower is better. Scores in percentage points. Edits requires both answers exactly right. Timings are medians except peak (maximum).</p>",
    )
    if g and (out / "allocation.json").exists():
        plan = read(out / "allocation.json")
        body.insert(
            3,
            f'<p>Validation gate accepted = {plan["accept"]}. Deployed layer budgets {plan["guarded"]}. <a href="allocation.json">Calibration</a></p>',
        )
    if not g:
        usage = []
        for task in sorted({r["task"] for r in quality}):
            for arm in ("guarded", "split", "refund"):
                part = [
                    r
                    for r in quality
                    if r["arm"] == arm and r["task"] == task and "split" in r
                ]
                if part:
                    usage.append(
                        {
                            "task": task,
                            "arm": arm,
                            "split_pct": 100 * np.mean([r["split"] for r in part]),
                            "mean_refund": np.mean([r["refund"] for r in part]),
                        }
                    )
        table("routing", usage)
    checks = []

    def threshold(label, val, bound, lower=True):
        checks.append(
            {
                "metric": label,
                "value": val,
                "rule": (">=" if lower else "<=") + str(bound),
                "passed": val is not None and (val >= bound if lower else val <= bound),
            }
        )

    if not cfg["quick"] and count == expected:
        for r in speed:
            if r["arm"] != "guarded":
                continue
            key = (r["workload"], r["batch"])
            control = "once" if g else "direct"
            ref = next(
                s
                for s in speed
                if s["arm"] == control and (s["workload"], s["batch"]) == key
            )
            ratio = r["tps"] / ref["tps"] if "tps" in r and "tps" in ref else None
            threshold(f"{key[0]} B{key[1]} tps / {control}", ratio, 0.95)
        if g:
            from scipy.stats import beta

            def seq(task, arm, key):
                return np.array(
                    [
                        x[key]
                        for x in sorted(quality, key=lambda r: r["i"])
                        if x["task"] == task and x["arm"] == arm
                    ]
                )

            def robust(x):
                return max(x.mean(), (x.sum() - x.min()) / (len(x) - 1))

            threshold(
                "Robust KL", robust(seq("quality", "guarded", "kl")), 0.002, False
            )
            threshold(
                "Robust PPL increase (%)",
                100
                * np.expm1(
                    robust(
                        seq("quality", "guarded", "nll") - seq("quality", "full", "nll")
                    )
                ),
                0.5,
                False,
            )
            full = seq("retrieval", "full", "hit")
            n = int(full.sum())
            lost = int((full & ~seq("retrieval", "guarded", "hit")).sum())
            threshold(
                "Lost retrieval upper95",
                1 if n == lost else beta.ppf(0.95, lost + 1, n - lost),
                0.05,
                False,
            )
            threshold(
                "KL difference vs Once upper95",
                next(
                    r["high95"]
                    for r in paired
                    if r["task"] == "quality" and r["ref"] == "once"
                ),
                0,
                False,
            )
        else:
            for r in paired:
                if r["ref"] == "direct":
                    threshold(
                        r["task"] + " vs Direct lower95 (pp)",
                        r["low95"],
                        -2 if r["task"] in ("SQuAD", "HotpotQA") else 0,
                    )
        table("checks", checks)
    (out / "index.html").write_text("\n".join(body))
    print(out / "index.html")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
