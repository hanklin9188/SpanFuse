# PairPrompt
*Adaptive Soft Prompt Compression with Counterfactual Document Pairs*

**用成對文件檢驗壓縮後的模型是否仍能讀出關鍵差異**

如果只改文件中的一個事實，答案也應該跟著改。這個專案把長文件轉成可重用的連續向量前綴，凍結 Llama 3.2-3B，分別檢驗資訊保留、長度預算與推論成本。

[研究設計](docs/design.md) · [核心實驗](configs/core.json) · [執行指南](GUIDE.md) · [結果快照](evidence/summary.csv)

## 先確認模型有沒有使用文件

**初步結果顯示，完整文件只比空白文件多答對 1.875 個百分點。** 這限制了目前測試區分壓縮方法的能力。此版收錄 seed 17 的讀者對照與開發集基線，Pair 訓練、預算分配和推論收益仍待驗證。

![兩組對照相對完整文件的成對答對率與信賴區間](figures/results.png)

圖中每個點代表相對完整文件的成對答對率差，橫線是以文件組為單位重抽樣的 95% 信賴區間。兩欄來自不同樣本，採用不同橫軸範圍。每一對都要兩題同時正確才計分。

| P1 合成文件對照 · 80 組 | 成對答對率 | 與完整文件相差 | 95% 區間，百分點 |
|---|---:|---:|---:|
| 完整文件 | 18.750% | — | — |
| 空白文件 | 16.875% | −1.875 | [−3.750, 0.000] |
| 錯置文件 | 18.125% | −0.625 | [−1.875, 0.000] |
| 保留首尾 4× | 18.125% | −0.625 | [−2.500, 1.250] |
| 保留首尾 8× | 18.125% | −0.625 | [−3.125, 1.875] |

完整文件下，答案應改變時的正確切換率只有 **1.56%**，答案應維持時的一致率為 **98.96%**。模型可能一直給出相同答案，仍能得到很高的一致率。這也是研究同時檢查兩類題目的原因。開發集另有 40 組，8× Pooling 和 Warmup 均為 15.00%，完整文件為 16.25%。這些差距不足以證明等效或優越。[分層數據](evidence/strata.csv)

## 如何壓縮與驗證

![成對資料、分段編碼、配置預算與凍結讀者](figures/architecture.svg)

- **表示學習**　將文件切成 128-token 片段，編碼為 soft slots 供凍結模型讀取。以單端訓練 B3、成對訓練 Pair 和錯配對照分離訓練目標的影響。[編碼器](spc/model.py) · [訓練](spc/train.py)
- **預算配置**　比較均分與動態規劃。讓不同片段取得不同數量的槽位，檢驗預測品質損失能否比 NLL 更準確地分配預算。[配置](spc/routing.py)
- **系統驗證**　分開計算首次建立、重用 soft prefix 和重用原文 KV 的成本。4×、8× 指文件壓縮目標，加入問題及格式 token 後，實際上下文縮減倍數會降低。[系統實驗](spc/systems.py)

## 重現

僅重畫首頁請執行 `python -m pip install matplotlib && python tools/figures.py`。核心實驗使用 Linux、Python 3.11、CUDA、tmux 與已取得授權的 Llama 3.2-3B base。準備步驟需連網取得評測資料及依賴。

```bash
python -m pip install -r requirements.txt
export PY="$(command -v python)" PLOT_PY="$(command -v python)"
mkdir -p models
ln -s /absolute/path/to/Llama-3.2-3B models/Llama-3.2-3B
./run.sh prepare
./scripts/launch.sh core
```

核心報表為 `results/core/index.html`，日誌在 `results/core/run.log`。首頁採用固定快照，重新訓練的結果留在本機。若需多種子、完整 MANTA 訓練和其他對照，先閱讀 [完整實驗範圍與資源需求](GUIDE.md)。跨專案消融需將 [GESC](https://github.com/hanklin9188/GESC) 和 [URTC](https://github.com/hanklin9188/URTC) 放在同一父目錄。
