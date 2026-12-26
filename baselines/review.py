"""Matched comparisons on held-out documents. Native MANTA is a separate arm."""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def render(root, page, table, csvout, finish):
    folder = root / "papers"
    if not (folder / "scores.json").exists():
        return
    rows = json.loads((folder / "scores.json").read_text())
    state = json.loads((folder / "routing.json").read_text())
    page.append(
        "<h2>兩篇論文比較 · MANTA 與 FlexComp</h2><p>主實驗 seed 17，最多讀取前 4,096 個 token，貪婪生成最多 32 個 token。固定預算橫軸是每段平均槽位。SPC、Uniform、MANTA-allocator 共用壓縮器。FlexComp 依論文重實作並獨立訓練。各方法訓練資料與步數有差異。</p>"
    )
    if (folder / "native-scored.json").exists():
        rows.extend(json.loads((folder / "native-scored.json").read_text()))
        page.append(
            "<p>MANTA-native 採原始架構與兩階段權重。其 KV 槽位和 soft token 的成本不同，分開列示。MRQA 訓練可能和評測任務同源。</p>"
        )
    else:
        page.append("<p>尚無完整 MANTA 的實測資料。MANTA-allocator 僅代表配置器。</p>")
    if not state["predictor"]:
        page.append("<p>沒有通過 ROUGE-1 篩選的訓練標籤，略過 FlexComp 預測器。</p>")
    page.append(
        '<p>FlexComp 的動態策略由各預算的生成結果重播，僅評估品質與使用的槽位。<a href="papers/routing.json">校準門檻與標籤</a></p>'
    )
    groups = defaultdict(dict)
    for row in rows:
        d = groups[row["dataset"], row["method"]]
        if row["source_id"] in d:
            raise ValueError("duplicate paper output")
        d[row["source_id"]] = row
    datasets = sorted(set(k[0] for k in groups))
    fig, axs = plt.subplots(
        1, len(datasets), figsize=(5.5 * len(datasets), 3.7), squeeze=False
    )
    summary = []
    diffs = []
    rng = np.random.default_rng(17)
    for (ds, m), g in sorted(groups.items()):
        if g.keys() != groups[ds, "Full"].keys():
            raise ValueError("unmatched paper outputs")
        summary.append(
            dict(
                dataset=ds,
                method=m,
                N=len(g),
                f1=100 * np.mean([x["f1"] for x in g.values()]),
                slots=np.mean([x["slots"] for x in g.values()]),
                truncated=sum(x["truncated"] for x in g.values()),
            )
        )
    for ds, ax in zip(datasets, axs[0]):
        for j, arm in enumerate(["SPC", "MANTA-allocator", "FlexComp", "Uniform"]):
            ks = [2, 4, 8, 16]
            vals = []
            for k in ks:
                method = f"{arm}-{k}"
                g = groups[ds, method]
                vals.append(np.mean([x["f1"] for x in g.values()]) * 100)
                if not j:
                    continue
                ref = groups[ds, f"SPC-{k}"]
                if any(ref[i]["slots"] != g[i]["slots"] for i in ref):
                    raise ValueError("budget mismatch")
                v = np.array([ref[i]["f1"] - g[i]["f1"] for i in ref]) * 100
                lo, hi = np.quantile(
                    rng.choice(v, (5000, len(v))).mean(1), [0.025, 0.975]
                )
                diffs.append(
                    dict(
                        dataset=ds,
                        reference=method,
                        SPC_minus_ref_pp=v.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
            ax.plot(range(4), vals, marker="os^D"[j], label=arm, lw=2 if not j else 1.6)
        ax.axhline(
            np.mean([x["f1"] for x in groups[ds, "Full"].values()]) * 100,
            ls=":",
            color="#67758d",
            label="Raw text",
        )
        ax.set(
            xticks=range(4),
            xticklabels=ks,
            title=ds,
            xlabel="Mean slots per segment",
            ylabel="Answer F1 (%)",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(
            fontsize=8,
            ncol=2,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.21),
        )
    finish(fig, "papers-comparison")
    csvout("papers", summary)
    csvout("papers-paired", diffs)
    table("品質與平均文件槽位數", summary, "dataset method N f1 slots truncated")
    table(
        "SPC 減去對照組的 F1 百分點差與逐題配對 95% 區間",
        diffs,
        "dataset reference SPC_minus_ref_pp lo hi",
    )
