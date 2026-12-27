import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
TEX = FIG / "latex"

PREAMBLE = r"""% Generated from evidence/*.csv by tools/paper.py. No external data needed.
\documentclass[tikz,border=6pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{ink}{HTML}{172B45}
\definecolor{muted}{HTML}{52677E}
\definecolor{grid}{HTML}{DEE5EE}
\definecolor{blue}{HTML}{64428F}
\definecolor{berry}{HTML}{A65317}
\definecolor{ochre}{HTML}{AA5912}
\definecolor{slate}{HTML}{9987B1}
\definecolor{tint}{HTML}{FDEDDD}
\begin{document}
\begin{tikzpicture}[text=ink,font=\small]
"""
END = "\\end{tikzpicture}\n\\end{document}\n"


def rows(filename, **filters):
    with (ROOT / "evidence" / (filename + ".csv")).open() as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if all(r[k] == str(v) for k, v in filters.items())
        ]


def value(filename, field, **filters):
    (r,) = rows(filename, **filters)
    if r.get("status", "ok") != "ok":
        raise ValueError(filters)
    v = float(r[field])
    if not math.isfinite(v):
        raise ValueError(filters)
    return v


def node(x, y, text, opts=""):
    return rf"\node[{opts}] at ({x:.4f},{y:.4f}) {{{text}}};" + "\n"


def heading(x, y, key, text):
    return node(
        x,
        y,
        rf"\textcolor{{berry}}{{\textbf{{({key})}}}}\quad\textbf{{{text}}}",
        r"anchor=west,inner sep=0pt,font=\large",
    )


def bars(names, colors, panels):
    """Shared categorical axis and independent zero-based scales."""
    step = 0.58 if len(names) > 6 else 0.76
    out = ""
    for i, (name, color) in enumerate(zip(names, colors, strict=True)):
        y = -step * i
        if color == "berry":
            out += (
                rf"\fill[tint] (0,{y - step * 0.48}) rectangle (18.4,{y + step * 0.48});"
                + "\n"
            )
            name = r"\textbf{" + name + "}"
        out += node(
            0.03,
            y,
            name,
            "anchor=west,inner sep=0pt,text="
            + ("berry" if color == "berry" else "ink"),
        )
    for j, (title, maxval, ticks, values, digits) in enumerate(panels):
        x = 3.87 + j * 7.4
        w = 5.58
        bottom = -step * (len(names) - 0.45)
        out += heading(x, 0.76, "ab"[j], title)
        for t in ticks:
            u = x + t / maxval * w
            out += rf"\draw[grid,line width=.45pt] ({u},.28) -- ({u},{bottom});" + "\n"
            out += node(u, bottom - 0.27, str(t), r"text=muted,font=\footnotesize")
        for i, (v, c) in enumerate(zip(values, colors, strict=True)):
            if not 0 <= v <= maxval:
                raise ValueError((title, v))
            y = -step * i
            u = x + w * v / maxval
            out += rf"\fill[{c}] ({x},{y - 0.155}) rectangle ({u},{y + 0.155});" + "\n"
            text = f"{v:.{digits}f}"
            if c == "berry":
                text = r"\textbf{" + text + "}"
            out += node(
                u + 0.12,
                y,
                text,
                "anchor=west,inner sep=0pt,text="
                + ("berry" if c == "berry" else "ink"),
            )
    return out


def forest(x, key, title, records, ticks):
    out = heading(x, 0.9, key, title)

    def pos(v):
        return x + 3.2 + 5.24 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    for t in ticks:
        a = pos(t)
        style = "muted,dashed" if t == 0 else "grid"
        out += rf"\draw[{style}] ({a},.35)--({a},{0.4 - len(records) * 0.79});" + "\n"
        out += node(a, 0.08 - len(records) * 0.79, "$" + str(t) + "$", "text=muted")
    for i, (label, c, v, lo, hi) in enumerate(records):
        y = -i * 0.79
        assert ticks[0] <= lo <= v <= hi <= ticks[-1]
        out += node(x, y, label, "anchor=west,inner sep=0pt")
        out += (
            rf"\draw[{c},thick,|-|] ({pos(lo)},{y})--({pos(hi)},{y});\fill[{c}] ({pos(v)},{y}) circle (2.7pt);"
            + "\n"
        )
    return out


def v4():
    arms = ["full", "v3", "raw", "v4", "direct"]
    names = ["Full document", "V3", "Raw", "V4", "Direct"]
    colors = ["slate", "slate", "blue", "blue", "berry"]

    def speed(metric, w="independent", b=4):
        return [value("v4/speed", metric, workload=w, batch=b, arm=a) for a in arms]

    yield (
        "v4-speed",
        bars(
            names,
            colors,
            [
                ("End to end (tokens/s)", 200, [0, 50, 100, 150, 200], speed("tps"), 2),
                ("First token (ms)", 3000, [0, 1000, 2000, 3000], speed("ttft"), 0),
            ],
        ),
    )
    yield (
        "v4-repeat",
        bars(
            names,
            colors,
            [
                (
                    "Repeat B1 (tokens/s)",
                    65,
                    [0, 15, 30, 45, 60],
                    speed("tps", "repeat", 1),
                    2,
                ),
                (
                    "Repeat B4 (tokens/s)",
                    210,
                    [0, 50, 100, 150, 200],
                    speed("tps", "repeat"),
                    2,
                ),
            ],
        ),
    )
    arms = ["full", "v3", "pool", "raw", "ce", "v4", "direct"]
    names = ["Full document", "V3", "Mean pooling", "Raw", "CE", "V4", "Direct"]
    colors = ["slate", "slate", "muted", "blue", "blue", "blue", "berry"]
    yield (
        "v4-quality",
        bars(
            names,
            colors,
            [
                (
                    task + " (F1)",
                    55,
                    [0, 10, 20, 30, 40, 50],
                    [value("v4/quality", "score_pct", task=task, arm=a) for a in arms],
                    2,
                )
                for task in ["SQuAD", "HotpotQA"]
            ],
        ),
    )
    out = ""
    for i, task in enumerate(["SQuAD", "HotpotQA"]):
        records = []
        for a, label in zip(arms[:-1], names[:-1], strict=True):
            records.append(
                (
                    label,
                    "berry" if a in ("raw", "v4") else "blue",
                    *[
                        value("v4/paired", k, task=task, ref=a)
                        for k in ["direct_minus_ref", "low95", "high95"]
                    ],
                )
            )
        out += forest(9.5 * i, "ab"[i], task, records, [-25, -10, 0, 10, 20, 35])
    yield (
        "v4-deltas",
        out
        + node(
            9,
            -5.47,
            r"Direct minus control $\cdot$ F1 points $\cdot$ paired 95\% intervals $\cdot$ higher is better",
        ),
    )


def figures():
    yield from v4()
    body = ""
    for j, labels in enumerate(
        [
            ["SQuAD", "HotpotQA", "Archive", "RULER", "Edits"],
            ["Natural B1", "Natural B4", "Repeat B1", "Repeat B4"],
        ]
    ):
        x = j * 9.5
        body += heading(
            x, 0.92, "ab"[j], ["Task score (points)", "End to end (tokens/s)"][j]
        )
        limit = 250 if j else 100
        for t in range(0, limit + 1, 50 if j else 25):
            a = x + 2.15 + 5.15 * t / limit
            body += (
                rf"\draw[grid] ({a},.43)--({a},-4.4);"
                + "\n"
                + node(a, -4.77, str(t), "text=muted")
            )
        for i, label in enumerate(labels):
            y = -i * 1.23 - 0.13 if j else -i
            body += node(x, y, label, "anchor=west,inner sep=0pt")
            for arm, c, offset in [("v2", "blue", 0.17), ("v3", "berry", -0.17)]:
                v = (
                    value(
                        "v3/speed",
                        "tps",
                        corpus=label.split()[0].lower(),
                        batch=label[-1],
                        arm=arm,
                    )
                    if j
                    else value("v3/quality", "score", task=label, ratio=8, arm=arm)
                )
                assert 0 <= v <= limit
                a = x + 2.15 + 5.15 * v / limit
                body += (
                    rf"\fill[{c}] ({x + 2.15},{y + offset - 0.124}) rectangle ({a},{y + offset + 0.124});"
                    + "\n"
                )
                body += node(
                    a + 0.065,
                    y + offset,
                    f"{v:.2f}",
                    f"anchor=west,text={c},inner sep=0pt,font=\\footnotesize",
                )
    yield (
        "measured-v3",
        body
        + node(
            9,
            -5.42,
            r"\textcolor{blue}{\textbf{V2}}\qquad\textcolor{berry}{\textbf{V3}}\qquad $8\times$ compression $\cdot$ B4 shares one encoded prompt",
        ),
    )
    rank = rows("v2/rank")
    assert sum(int(r["count"]) for r in rank) == 300
    body = heading(0, 0.9, "a", r"Teacher edit rank ($n=300$)")
    body += (
        r"""\begin{axis}[at={(.8cm,-4.35cm)},anchor=south west,width=6.6cm,height=4.7cm,scale only axis,
        axis lines=left,axis line style={muted,-},xtick={1,2,3,4},xlabel={Directions for 95\% energy},
        ymajorgrids,grid style={grid},xmin=.5,xmax=4.5,ymin=0,ymax=210]
        \addplot[ybar,bar width=24pt,fill=blue,draw=none,nodes near coords,text=ink] coordinates """
        + "{"
        + " ".join(f"({r['rank']},{r['count']})" for r in rank)
        + "};\n\\end{axis}\n"
    )
    records = []
    for task, c in [("SQuAD", "blue"), ("HotpotQA", "berry")]:
        for ref in ("budget", "isotropic", "rank1"):
            records.append(
                (
                    task.split("QA")[0]
                    + " / "
                    + {"budget": "budget", "isotropic": "iso.", "rank1": "rank 1"}[ref],
                    c,
                    *[
                        value("v2/contrasts", f, dataset=task, arm="geometry", ref=ref)
                        for f in ("gain", "lo", "hi")
                    ],
                )
            )
    yield (
        "geometry",
        body
        + forest(
            8.7, "b", "Geometry minus control (F1)", records, [-10, 0, 10, 20, 30, 40]
        )
        + node(14.3, -5.42, "Paired 95\\% intervals", "text=muted"),
    )
    data = json.loads((ROOT / "evidence/visibility-train.json").read_text())
    vals = [data["visible"][a] for a in ["blind", "v4", "direct", "raw"]]
    n = data["training_rows"]
    yield (
        "diagnostics",
        bars(
            ["Blind", "V4", "Direct", "Raw"],
            ["slate", "blue", "berry", "muted"],
            [
                ("Evidence visible", n, [0, 50, 100, 150, 200], vals, 0),
                (
                    "Evidence missed",
                    n,
                    [0, 50, 100, 150, 200],
                    [n - v for v in vals],
                    0,
                ),
            ],
        ),
    )
    body = ""
    for i, (domain, methods) in enumerate(
        [
            ("P1", ["Empty", "Wrong document", "Head+tail"]),
            ("dev", ["Pooling", "Warmup"]),
        ]
    ):
        records = [
            (
                r["method"]
                + (r" $" + r["ratio"] + r"\times$" if r["ratio"] != "1" else ""),
                ["blue", "berry"][i],
                *[float(r[f]) for f in ("delta_pp", "ci_low", "ci_high")],
            )
            for r in rows("summary", seed=17, domain=domain)
            if r["method"] in methods
        ]
        body += forest(
            i * 9.6,
            "ab"[i],
            ["Document controls (80 groups)", "Early baselines (40 groups)"][i],
            records,
            [-12, -8, -4, 0, 4],
        )
    yield (
        "results",
        body
        + node(
            9,
            -3.85,
            r"Pair accuracy minus full document (percentage points, 95\% intervals)",
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args()
    TEX.mkdir(parents=True, exist_ok=True)
    for name, body in figures():
        tex = TEX / (name + ".tex")
        tex.write_text(PREAMBLE + body + END)
        if args.tex_only:
            continue
        import pymupdf

        with tempfile.TemporaryDirectory() as d:
            if shutil.which("tectonic"):
                cmd = ["tectonic", "--outdir", d, str(tex)]
            else:
                cmd = [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory",
                    d,
                    str(tex),
                ]
            subprocess.run(cmd, check=True)
            pdf = Path(d) / (name + ".pdf")
            with pymupdf.open(pdf) as doc:
                assert len(doc) == 1
                doc[0].get_pixmap(dpi=300, alpha=False).save(FIG / (name + ".png"))
            shutil.copyfile(pdf, tex.with_suffix(".pdf"))
        print("Rendered", name, flush=True)


if __name__ == "__main__":
    main()
