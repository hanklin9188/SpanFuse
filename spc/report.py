"""Offline report. Read only measured rows and retain missingness."""

import csv
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#becbd6",
        "font.size": 10,
        "text.color": "#18334e",
        "svg.fonttype": "none",
        "axes.prop_cycle": plt.cycler(
            color=[
                "#008675",
                "#314e9c",
                "#d17a21",
                "#9a4b83",
                "#586476",
                "#bb454b",
                "#578844",
            ]
        ),
    }
)
root = Path(sys.argv[1])
if not (root / "manifest.json").exists():
    sys.exit()
meta = json.loads((root / "manifest.json").read_text())


def read(name):
    for p in sorted(root.glob("*/" + name + ".jsonl")):
        for line in p.open():
            if line.endswith("\n"):
                yield json.loads(line)


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def avg(rs, k):
    return float(np.mean([v[k] for v in rs])) if rs else None


def pct(rs, k):
    return 100 * avg(rs, k) if rs else None


def csvout(name, rows):
    if not rows:
        return
    with (root / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader()
        w.writerows(rows)


def boot(rs, field, other=None):
    xs = []
    for (gid,), g in group(rs, "gid").items():
        xs.append(np.mean([x[field] - (x[other] if other else 0) for x in g]))
    rng = np.random.default_rng(817)
    b = meta["config"]["bootstrap"]
    vals = np.concatenate(
        [rng.choice(xs, (min(b - i, 250), len(xs))).mean(1) for i in range(0, b, 250)]
    )
    return np.percentile(vals, [2.5, 5, 97.5]).tolist()


def summary(rs):
    n = sum(x["n"] for x in rs)
    m = sum(x["m"] for x in rs)
    q = sum(x["q"] for x in rs)
    pos = [x for x in rs if x["changed"]]
    neg = [x for x in rs if not x["changed"]]
    ref = [x for x in rs if x["base"]]
    l, lower, u = boot(rs, "correct", "base")
    return dict(
        groups=len(group(rs, "gid")),
        effective=n / m if m else None,
        full_ratio=(n + q) / (m + q),
        pair=pct(rs, "correct"),
        teacher=pct(rs, "base"),
        delta_pp=pct(rs, "correct") - pct(rs, "base"),
        ci_low=l * 100,
        ci_high=u * 100,
        lower95=lower * 100,
        flip_correct=pct(pos, "correct"),
        stable=pct(neg, "consistent"),
        both_stable_correct=pct(neg, "correct"),
        lost=100 - pct(ref, "correct") if ref else None,
        recovered=sum(x["correct"] and not x["base"] for x in rs),
        kl=avg(rs, "kl"),
        p95=float(np.percentile([x["loss"] for x in rs], 95)),
        certified=100 * sum(x["common"] < 1 for x in rs) / len(rs),
        direct=100 * sum(x["direct"] < 1 for x in rs) / len(rs),
        bypass=pct(rs, "bypass"),
    )


def esc(x):
    if x is None:
        return "—"
    return html.escape(f"{x:.4g}" if isinstance(x, float) else str(x))


page = [
    """<!doctype html><html lang=zh-Hant><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Soft prompt · Llama</title><style>body{max-width:1120px;margin:40px auto;padding:0 20px;font:16px/1.65 system-ui;color:#19364c}small,a{color:#067765}h1{margin:.2em 0}h2{margin-top:2em;border-top:1px solid #ccd8df;padding-top:18px}table{font-size:13px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:right;border-bottom:1px solid #e4ebef}td:first-child{text-align:left}tr:hover{background:#e1f5ef}img{width:100%}div{overflow:auto;max-height:460px}strong{color:#b44d24}</style><small>SOFT PROMPT COMPRESSION · RESEARCH LOG</small><h1>壓縮後，答案還會隨事實改變嗎？</h1>"""
]
mode = meta["mode"]
page.append(
    f'<p>{esc(meta["device"])} · {esc(mode)} · 完成 {len(list(root.glob("*/finished.json")))} / {len(meta["config"]["seed"])} seeds · <a href="manifest.json">設定與資料指紋</a> · <a href="run.log">執行紀錄</a></p>'
)
if mode == "core":
    page.append("<p>核心篩選 · Seed 17 · 4× / 8× · 固定 β = 1 · 計時暖機 2 次、測量 5 次、最多重用 4 次。僅比較 MANTA 配置器及 FlexComp 重實作，未執行 MANTA 兩階段訓練。</p>")
if mode == "check":
    page.append(
        "<strong>CPU 隨機小模型接線檢查，所有數字均不可用作 Llama 3.2-3B 實驗結論。</strong>"
    )
else:
    page.append(
        "<p>Llama 3.2-3B base · 凍結 reader · 128 tokens / 段 · 問題不進入壓縮器</p>"
    )
for f in root.glob("*/failure.json"):
    page.append("<strong>" + esc(json.loads(f.read_text())["reason"]) + "</strong>")
for p in sorted(root.glob("*/P2.done")):
    g = json.loads(p.read_text())
    page.append(
        f"<p>Seed {p.parent.name} · {g['selected']} · P2 {'通過' if g['pass'] else '未通過或資料不足，後續結果僅供探索'}</p>"
    )


def table(name, rows, keys):
    if not rows:
        return
    page.append(
        "<h2>"
        + name
        + "</h2><div><table><tr>"
        + "".join(f"<th>{k}</th>" for k in keys.split())
        + "</tr>"
    )
    for x in rows:
        page.append(
            "<tr>"
            + "".join(f"<td>{esc(x.get(k))}</td>" for k in keys.split())
            + "</tr>"
        )
    page.append("</table></div>")


def finish(fig, key):
    fig.tight_layout()
    fig.savefig(root / (key + ".svg"))
    fig.savefig(root / (key + ".png"), dpi=150)
    plt.close(fig)
    page.append(f'<img src="{key}.svg">')


page.append(
    """<p>跨模型、已知問題與控制重現分開列示。MANTA-allocator 使用官方配置器和共用 Soft Encoder，並非完整 MANTA。RULER 顯示數字召回率。其他 QA 採共用提示與正規化 F1。</p>"""
)
scores = list(read("scores"))
stats = []
for k, rs in group(scores, "seed", "domain", "method", "ratio").items():
    stats.append(dict(zip(["seed", "domain", "method", "ratio"], k), **summary(rs)))
csvout("summary", stats)
bytask = []
for k, rs in group(scores, "domain", "method", "ratio", "kind", "evidence").items():
    bytask.append(
        dict(
            zip(["domain", "method", "ratio", "kind", "position"], k),
            correct=pct(rs, "correct"),
            count=len(rs),
            p95=np.percentile([x["loss"] for x in rs], 95),
        )
    )
csvout("strata", bytask)
test = [x for x in stats if x["domain"] == "test"]
if test:
    page.append(
        "<h2>E2–E3 · 同預算與高倍率比較</h2><p>折線為各 seed 平均。成對全對率要求兩端同時正確，表內差值區間相對同文件教師。空白代表無資料。</p>"
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(
        axes, ["pair", "p95"], ["Both correct (%) ↑", "95th percentile distortion ↓"]
    ):
        for method in ["Pair", "B3", "DP-nll", "DP-loss", "Head+tail", "Pooling"]:
            series = sorted(
                (ratio, avg(rs, key))
                for (ratio,), rs in group(
                    [x for x in test if x["method"] == method], "ratio"
                ).items()
            )
            if series:
                ax.plot(*zip(*series), marker="o", label=method)
        if key == "pair":
            ax.axhline(avg(test, "teacher"), color="#263849", ls="--", label="Full")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.set_xlabel("Requested compression")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(ncol=2, fontsize=8)
    finish(fig, "quality")
table(
    "逐次實驗",
    test or stats,
    "method seed ratio effective full_ratio pair teacher delta_pp ci_low ci_high certified p95",
)
table(
    "額外消融與已知問題診斷",
    [x for x in stats if x["domain"] in ("pilot", "oracle")],
    "method seed domain ratio effective pair flip_correct stable p95",
)
if test:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, caption in zip(
        axes, ["pair", "flip_correct"], ["Both correct (%)", "Correct changes (%)"]
    ):
        methods = [
            "B3",
            "Pair",
            "DP-nll",
            "DP-loss",
            "Detached",
            "Joint",
            "MANTA-allocator",
            "Dispersion",
        ]
        pts = [
            (m, avg(g, key))
            for m in methods
            if (
                g := [
                    r
                    for r in test
                    if r["ratio"] == 8 and r["method"] == m and r[key] is not None
                ]
            )
        ]
        if pts:
            ax.barh(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=["#008675" if p[0] == "DP-loss" else "#567698" for p in pts],
            )
        ax.set_title(caption, loc="left")
        ax.set_xlim(0, 100)
    finish(fig, "matched")
qa = []
for (s, domain, m, k), rs in group(
    [x for x in read("qa") if x["status"] == "ok"], "seed", "domain", "method", "ratio"
).items():
    qa.append(
        dict(
            seed=s,
            domain=domain,
            method=m,
            ratio=k,
            count=len(rs),
            f1=pct(rs, "f1"),
            em=pct(rs, "em"),
            recall=pct(rs, "needle_recall")
            if rs[0].get("needle_recall") is not None
            else None,
            answer_ppl=np.exp(
                sum(x["nll_sum"] for x in rs) / sum(x["target"] for x in rs)
            ),
        )
    )
csvout("qa", qa)
extra = [x for x in qa if x["domain"].startswith(("HotpotQA", "LongBench", "RULER"))]
if extra:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, retrieval in zip(axes, [False, True]):
        data = [v for v in extra if v["domain"].startswith("RULER") == retrieval]
        ds = sorted(
            {x["domain"] for x in data},
            key=lambda k: int(k.split("-")[-1]) if retrieval else k,
        )
        for j, m in enumerate(["Full", "B3", "Pair", "DP-nll", "DP-loss"]):
            vals = [
                avg(
                    [r for r in data if r["domain"] == key and r["method"] == m],
                    "recall" if retrieval else "f1",
                )
                for key in ds
            ]
            ax.bar(
                np.arange(len(ds)) + 0.15 * (j - 2),
                [np.nan if v is None else v for v in vals],
                width=0.14,
                label=m,
            )
        ax.set_xticks(range(len(ds)), [k.split("-")[-1] for k in ds], rotation=15)
        ax.set_title("RULER · Recall (%)" if retrieval else "QA · F1 (%)")
    axes[1].legend(fontsize=7)
    finish(fig, "benchmarks")
table(
    "自然問答 · 僅計答案 token",
    qa,
    "method domain seed ratio count em f1 recall answer_ppl",
)
from .statistics import contrasts, geometry_regression

paired = list(
    contrasts(
        scores, read("qa"), meta["config"]["bootstrap"], len(meta["config"]["seed"])
    )
)
csvout("contrasts", paired)
table(
    "文件群組配對差值 · 百分點",
    paired,
    "method reference ratio groups delta low high lower95 qa_pp qa_lower95 quality_pass",
)
geo = list(read("geometry"))
reg = geometry_regression(geo)
csvout("geometry_r2", reg)
table("E1 · 五折留出文件的預測能力", reg, "seed features documents r2 increment")
if geo:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for g in geo:
        e = np.array(g["spectrum"]) ** 2
        ax[0].plot(np.arange(len(e)) + 1, np.cumsum(e) / max(e.sum(), 1e-15), alpha=0.4)
    ax[0].set_title("E1 · Cumulative energy")
    ax[0].set_xlabel("Rank")
    ax[1].bar(
        ["Response", "Hidden PCA", "Random"],
        [avg(geo, k) for k in ["heldout", "hidden", "random"]],
    )
    ax[1].set_title("Held-out projection residual ↓")
    finish(fig, "spectrum")
risk = []
for (s, m, domain, a, ind), rs in group(
    read("risk"), "seed", "method", "domain", "alpha", "independent"
).items():
    ok = [x for x in rs if x["accepted"]]
    risk.append(
        dict(
            seed=s,
            method=m,
            domain=domain,
            alpha=a,
            independent=ind,
            coverage=None if ind else pct(rs, "covered"),
            accept=pct(rs, "accepted") if not ind else None,
            conditional=None if ind else pct(ok, "violation"),
            effective=sum(x["n"] for x in rs) / sum(x["m"] for x in rs),
            pair=pct(rs, "correct"),
            bypass=pct(rs, "bypass"),
        )
    )
csvout("risk", risk)
table(
    "E6 · 同配額與獨立路由",
    risk,
    "method seed domain alpha independent coverage accept conditional effective pair bypass",
)
oracle = []
for (m,), rs in group(read("oracle"), "method").items():
    oracle.append(
        dict(
            method=m,
            regret=avg(rs, "mean_regret"),
            max_error=max(x["max_error"] for x in rs),
            applicable=pct(rs, "applicable"),
            interaction=float(np.mean(np.abs([x["interactions"] for x in rs]))),
        )
    )
table("E4 · 81 種配置窮舉", oracle, "method regret max_error applicable interaction")
if oracle:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh([x["method"] for x in oracle], [x["regret"] for x in oracle])
    ax[0].set_title("Oracle regret ↓")
    for (m,), rs in group(
        [x for x in risk if x["domain"] == "test" and not x["independent"]], "method"
    ).items():
        ax[1].scatter([v["accept"] for v in rs], [v["coverage"] for v in rs], label=m)
    ax[1].set(xlabel="Acceptance (%)", ylabel="Coverage (%)", title="Calibration")
    ax[1].legend()
    finish(fig, "routing")
if test:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for m in ["Pair", "B3", "DP-nll", "DP-loss"]:
        sub = [
            x
            for x in scores
            if x["domain"] == "test" and x["method"] == m and x["ratio"] == 8
        ]
        values = sorted(
            (i, pct(rs, "correct")) for (i,), rs in group(sub, "evidence").items()
        )
        if values:
            ax.plot(*zip(*values), marker="o", label=m)
    ax.set(
        xlabel="Evidence segment",
        ylabel="Both correct (%)",
        title="E5 · Evidence position at 8x",
    )
    ax.legend()
    finish(fig, "position")
timing = []
for k, rs in group(
    [x for x in read("timing") if x["status"] == "ok" and x["trial"] >= 0],
    "method",
    "batch",
    "n",
    "output",
    "repeat",
    "reuse",
).items():
    timing.append(
        dict(
            zip(["method", "batch", "n", "output", "repeat", "cache"], k),
            **{
                z: float(np.median([x[z] for x in rs]))
                for z in ["ms", "gpu_ms", "ttft_ms", "tpot_ms", "peak", "kv_bytes"]
            },
        )
    )
csvout("timing", timing)
for x in timing:
    if x["method"] == "Soft":
        match = [
            v
            for v in timing
            if v["method"] == "Full"
            and all(v[k] == x[k] for k in ["n", "batch", "output", "repeat", "cache"])
        ]
        if match:
            x["speedup"] = match[0]["ms"] / x["ms"]
csvout("timing", timing)
table(
    "E7 · 穩態中位數",
    timing,
    "method batch n output repeat cache speedup ms gpu_ms ttft_ms tpot_ms peak",
)
if timing:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for (m, b), rs in group(
        [
            v
            for v in timing
            if not v["cache"]
            and v["repeat"] == 1
            and v["output"] == timing[0]["output"]
        ],
        "method",
        "batch",
    ).items():
        for a, k in zip(ax, ["ttft_ms", "ms"]):
            a.plot(
                [v["n"] for v in rs], [v[k] for v in rs], marker="o", label=f"{m} B{b}"
            )
            a.set_title(k)
            a.legend()
    finish(fig, "latency")
fac = []
for k, rs in group(
    [x for x in read("factorial") if x["status"] == "ok"],
    "soft",
    "urtc",
    "gesc",
    "graph",
).items():
    fac.append(
        dict(
            zip(["soft", "urtc", "gesc", "graph"], k),
            ms=avg(rs, "ms"),
            ttft_ms=avg(rs, "ttft_ms"),
            match=pct(rs, "match"),
        )
    )
if fac:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k in zip(axes, ["ms", "ttft_ms"]):
        names = ["BF16", "GESC", "URTC", "URTC+GESC"]
        for i, (soft, graph) in enumerate(
            [(False, False), (False, True), (True, False), (True, True)]
        ):
            series = {
                (v["urtc"], v["gesc"]): v[k]
                for v in fac
                if (v["soft"], v["graph"]) == (soft, graph)
            }
            ax.bar(
                np.arange(4) + 0.18 * (i - 1.5),
                [series.get((bool(j // 2), bool(j % 2)), np.nan) for j in range(4)],
                0.17,
                label=("Soft " if soft else "Raw ") + ("Graph" if graph else "Eager"),
            )
        ax.set_xticks(range(4), names)
        ax.set_title(k)
        ax.legend(fontsize=7)
    finish(fig, "systems")
table("系統交互作用 · 單一提示對", fac, "soft urtc gesc graph ms ttft_ms match")
transfer = []
for (m,), rs in group(
    [x for x in read("transfer") if x["status"] == "ok"], "method"
).items():
    transfer.append(dict(method=m, pair=pct(rs, "correct"), teacher=pct(rs, "base")))
table("E8 · 第二模型", transfer, "method pair teacher")
issues = [
    dict(x, stage=stage)
    for stage in ["qa", "timing", "factorial", "transfer"]
    for x in read(stage)
    if x.get("status") != "ok"
]
csvout("exceptions", issues)
table("未完成及不相容項目", issues, "stage seed method dataset status n batch output")
break_even = []
for k, g in group(
    [x for x in timing if "speedup" in x], "batch", "n", "output", "cache"
).items():
    hits = [x["repeat"] for x in g if x["speedup"] >= 1]
    break_even.append(
        dict(
            zip(["batch", "n", "output", "cache"], k),
            first_observed=min(hits) if hits else None,
        )
    )
csvout("reuse", break_even)
table(
    "首次觀測到持平或加速的重用次數", break_even, "batch n output cache first_observed"
)
for name in ["oracle", "geometry", "training", "transfer", "factorial"]:
    csvout(name, list(read(name)))
table(
    "外部方法 · 同模型匯入",
    [json.loads(p.read_text()) for p in root.glob("external-*.json")],
    "method source version pairs accuracy ratio",
)
from baselines.review import render
render(root,page,table,csvout,finish)
page.append(
    "<h2>資料下載</h2>"
    + " · ".join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(root.glob("*.csv")))
)
(root / "index.tmp").write_text("".join(page))
(root / "index.tmp").replace(root / "index.html")
