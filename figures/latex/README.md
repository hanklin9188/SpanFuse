# LaTeX figures

The [Python generator](../../tools/paper.py) reads published data snapshots. Each TeX file compiles independently. Use vector PDFs for papers and 300 dpi PNGs for GitHub previews.

| Experiment | Data | Files |
|---|---|---|
| V4 throughput and time to first token | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-speed.tex) · [PDF](v4-speed.pdf) · [PNG](../v4-speed.png) |
| V4 quality | [v4/quality.csv](../../evidence/v4/quality.csv) | [TeX](v4-quality.tex) · [PDF](v4-quality.pdf) · [PNG](../v4-quality.png) |
| V4 paired intervals | [v4/paired.csv](../../evidence/v4/paired.csv) | [TeX](v4-deltas.tex) · [PDF](v4-deltas.pdf) · [PNG](../v4-deltas.png) |
| V4 repeated text | [v4/speed.csv](../../evidence/v4/speed.csv) | [TeX](v4-repeat.tex) · [PDF](v4-repeat.pdf) · [PNG](../v4-repeat.png) |
| V3 main experiment | [v3/quality.csv](../../evidence/v3/quality.csv) · [v3/speed.csv](../../evidence/v3/speed.csv) | [TeX](measured-v3.tex) · [PDF](measured-v3.pdf) · [PNG](../measured-v3.png) |
| Geometry ablation | [v2/rank.csv](../../evidence/v2/rank.csv) · [v2/contrasts.csv](../../evidence/v2/contrasts.csv) | [TeX](geometry.tex) · [PDF](geometry.pdf) · [PNG](../geometry.png) |
| Direct diagnostics | [visibility-train.json](../../evidence/visibility-train.json) | [TeX](diagnostics.tex) · [PDF](diagnostics.pdf) · [PNG](../diagnostics.png) |
| Early controls | [summary.csv](../../evidence/summary.csv) | [TeX](results.tex) · [PDF](results.pdf) · [PNG](../results.png) |

The V2 data come from snapshot `20261226-130118-ijOU` of `geometry-v2`. Rank counts include training records with `k95` in `weights/geometry.json`. Paired intervals come from `contrasts.csv` in the same run. Early controls use seed 17.

## Rebuild

Install Tectonic or TeX Live with standalone, TikZ and PGFPlots. Run the following commands from the repository root. To generate TeX only, run `python tools/paper.py --tex-only`.

```bash
python -m pip install pymupdf
python tools/paper.py
```

Edit the [architecture diagram](../main.drawio) in draw.io Desktop. Run `./tools/export.sh` to export SVG and PDF. The original geometry diagram drew on the sphere and tangent plane in [Jaquier et al., Figure 1](https://proceedings.mlr.press/v100/jaquier20a/jaquier20a.pdf#page=4).

The updated diagram takes its panel layout from [LongLLMLingua, Figure 2](https://arxiv.org/pdf/2310.06839#page=3). The implementation, ablations and performance data are specific to this project.
