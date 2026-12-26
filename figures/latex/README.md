# LaTeX 實驗圖集

圖表由 [Python 腳本](../../tools/paper.py) 讀取公開快照產生。每份 TeX 可獨立編譯。論文排版可直接引用向量 PDF，GitHub 使用 300 dpi PNG。

| 實驗 | 來源 | 圖檔 |
|---|---|---|
| V3 主實驗 | [v3/quality.csv](../../evidence/v3/quality.csv) · [v3/speed.csv](../../evidence/v3/speed.csv) | [TeX](measured-v3.tex) · [PDF](measured-v3.pdf) · [PNG](../measured-v3.png) |
| 幾何消融 | [v2/rank.csv](../../evidence/v2/rank.csv) · [v2/contrasts.csv](../../evidence/v2/contrasts.csv) | [TeX](geometry.tex) · [PDF](geometry.pdf) · [PNG](../geometry.png) |
| Direct 診斷 | [visibility-train.json](../../evidence/visibility-train.json) | [TeX](diagnostics.tex) · [PDF](diagnostics.pdf) · [PNG](../diagnostics.png) |
| 早期對照 | [summary.csv](../../evidence/summary.csv) | [TeX](results.tex) · [PDF](results.pdf) · [PNG](../results.png) |

V2 資料取自 geometry-v2 的 20261226-130118-ijOU 快照。統計 weights/geometry.json 帶有 k95 的訓練紀錄，配對區間取自同次 contrasts.csv。早期對照使用 seed 17。

## 重建

安裝 Tectonic 或含 standalone、TikZ、PGFPlots 的 TeX Live，於專案根目錄執行下列指令。僅輸出 TeX 可使用 `python tools/paper.py --tex-only`。

```bash
python -m pip install pymupdf
python tools/paper.py
```

[架構主圖](../main.drawio) 由 draw.io 編輯。安裝 draw.io Desktop 後執行 `./tools/export.sh` 重新匯出 SVG 和 PDF。主圖的構圖參考[Jaquier 等人的圖 1](https://proceedings.mlr.press/v100/jaquier20a/jaquier20a.pdf#page=4) 對球面與切平面的呈現方式。
