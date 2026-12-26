"""Rebuild the V3 evidence panel from committed CSV files."""

from pathlib import Path
import csv
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
g = (root / "v3/config.json").is_file()
navy, blue, teal, muted, amber = "#132D47", "#416CA7", "#007969", "#536A80", "#BF612A"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": navy,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": navy,
        "font.size": 11,
        "svg.hashsalt": "v4",
    }
)


def save(fig, name):
    fig.savefig(
        root / "figures" / f"{name}.svg", metadata={"Date": None}, facecolor="white"
    )
    path = root / "figures" / f"{name}.svg"
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def csvdata(name):
    with (root / "evidence/v3" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))



speed = csvdata("speed")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
fig.subplots_adjust(left=0.14, right=0.955, bottom=0.18, top=0.74, wspace=0.54)
fig.text(
    0.036,
    0.9,
    "GESC   /   Decode gains and prefill cost"
    if g
    else "PairPrompt   /   Retrieval and throughput",
    fontsize=17,
    weight="bold",
)
fig.text(0.96, 0.9, "V3    •    MEASURED", ha="right", weight="bold", color=teal)


def panel(ax, labels, title, series, limit):
    y = np.arange(len(labels))
    h = 0.72 / len(series)
    for i, (key, values, c) in enumerate(series):
        bars = ax.barh(
            y + (i - (len(series) - 1) / 2) * h, values, h * 0.85, label=key, color=c
        )
        ax.bar_label(
            bars,
            labels=[f"{x:.1f}" for x in values],
            padding=4,
            color=navy if isinstance(c,list) else c,
            fontsize=10,
            weight="bold",
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, limit)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E9EF")
    ax.set_title(title, loc="left", size=13, pad=14, weight="bold")
    ax.tick_params(length=0, pad=6)


if g:
    data = {
        r["method"]: r
        for r in speed
        if r["batch"] == "8" and r["tokens"] == "128" and r["status"] == "ok"
    }
    keys = ["biased", "mass", "snap"]
    for ax, col, title, limit in zip(
        axes,
        ["decode_tps", "tps"],
        ["A    Decode  ·  tok/s", "B    End-to-end  ·  tok/s"],
        [620, 145],
    ):
        panel(
            ax,
            ["Full KV Triton", "Mass", "Snap"],
            title,
            [("V3", [float(data[k][col]) for k in keys], [blue, teal, teal])],
            limit,
        )
    note = "Batch 8   /   8,064 in, 128 out   /   Serial prefill   /   Median of 10   /   Full SDPA ran out of memory"
else:
    q = {
        (r["task"], r["arm"]): float(r["score"])
        for r in csvdata("quality")
        if r["ratio"] == "8"
    }
    s = {(r["corpus"] + " B" + r["batch"], r["arm"]): float(r["tps"]) for r in speed}
    for ax, d, labels, title, limit in [
        (
            axes[0],
            q,
            ["SQuAD", "HotpotQA", "Archive", "RULER", "Edits"],
            "A    F1 or success rate  ·  %",
            126,
        ),
        (
            axes[1],
            s,
            ["natural B1", "natural B4", "repeat B1", "repeat B4"],
            "B    End-to-end  ·  tok/s",
            255,
        ),
    ]:
        panel(
            ax,
            labels,
            title,
            [
                (a.upper(), [d[k, a] for k in labels], c)
                for a, c in [("v2", blue), ("v3", teal)]
            ],
            limit,
        )
    axes[1].legend(
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.01),
        fontsize=9,
    )
    note = "8× setting   /   QA uses F1   /   RULER uses original tokens only   /   B4 shares one encoded prompt"
fig.text(0.036, 0.038, note, color=muted, fontsize=10)
save(fig, "measured-v3")
