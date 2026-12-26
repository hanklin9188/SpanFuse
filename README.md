# PairPrompt

**在固定長度的提示裡，哪些內容需要逐字保留，哪些可以交給學習式摘要？**

Llama 3.2-3B · RTX 4080 SUPER 16 GB · Frozen reader · Counterfactual document pairs

[實驗數據](evidence/v3/) · [配對差異](evidence/v3/paired.csv) · [驗收結果](evidence/v3/verdict.json) · [研究歷程](HISTORY.md) · [實驗方法](docs/v4.md)

![問題導向原文選段、摘要槽位與反事實回應切空間](figures/main.svg)

上排的 **V4 Direct** 用 64 個摘要保留全篇線索，再依問題選取 960 個連續原文位置。下排的 **V2 Geometry** 展示訓練時如何量測「只改一個事實，答案分布往哪裡移動」。球面與回答分布為示意，右側是訓練紀錄的統計。 兩排是獨立實驗，Direct 推論時不估算維度。

[用 draw.io 編輯](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FPairPrompt%2Fmain%2Ffigures%2Fmain.drawio) · [原始圖檔](figures/main.drawio) · [向量 PDF](figures/main.pdf) · [LaTeX 實驗圖集](figures/latex/)

## V3 實測｜長文件檢索改善，短問答仍有損失

![相同預算下 V2 與 V3 的五項任務和四種吞吐情境](figures/measured-v3.png)

在自然文本上將 **8,192 個位置縮至 1,024**。Batch 4 共用一次文件編碼，輸出 128 tokens，暖身 2 次、正式 5 次取中位數。此數字描述相同提示的批次計時，獨立請求另測。

| 自然文本 | 完整輸入 | V2 | V3 | V3 / 完整輸入 |
|---|---:|---:|---:|---:|
| Batch 1 | 36.77 | **55.79** | 51.40 | 1.40× |
| Batch 4 | 75.18 | 171.38 | **202.10** | **2.69×** |

單位為端到端輸出 tok/s。V3 的 HotpotQA F1 由 23.42 提升至 28.14，SQuAD 卻從 21.45 降至 17.83。完整輸入分別為 44.40 和 53.14。

**檢索能力要分清來源。** RULER 48/48 題採用原文覆蓋路徑，無法據此判定軟提示的貢獻。自然段落插入數字的 Archive 得到 29/48，低於 80% 目標。SQuAD、Archive 和速度保留率未通過 V3 驗收。

## V2 消融｜改動一個事實，需要多少個回應方向？

![教師回應的能量維度分布與兩項問答的配對 F1 差異](figures/geometry.png)

對答案機率逐項開根號，得到單位球面上的點 $u=\sqrt p$。以原文件的教師回應 $u_0$ 為錨點，用球面對數映射 $x_i=\mathrm{Log}_{u_0}(u_i)$ 把改寫後的反應放進同一個切空間。把向量排成矩陣 $X$，取 $XX^\top$ 特徵值累計達 95% 能量所需的最小方向數。訓練時加重這些方向上的師生回應差。

**300 筆含編輯的訓練紀錄平均需要 3.51 個方向**，其中 181 筆需要 4 個方向。這是局部回應的有效秩，不能解讀成整個語言模型的內在維度。

圖右為 Geometry 減去各對照的 F1 差與配對 bootstrap 95% 區間。HotpotQA 相對等向損失（iso.）提高 **19.49 分**，區間為 [7.28, 31.49]。相對固定 rank 1 只提高 0.31 分，區間為 [−8.33, 8.33]。兩項任務相對預算對照的區間也都跨過零，尚無證據顯示自適應秩有穩定優勢。

[秩分布](evidence/v2/rank.csv) · [配對差](evidence/v2/contrasts.csv) · [切空間與損失](spc/v2/geometry.py)

## V4 Direct｜每段保留一個摘要，其餘位置給原文

<details>
<summary>展開可驗算的選擇範例</summary>

![文件摘要與問題導向的原文區間共享固定槽位](figures/architecture-v4.svg)

圖中用四個 token 的小視窗展示兩種變化。前兩列只換問題，原文選段由 Paris 移到 Rome。後兩列固定問題，只把 gold 改成 green，檢查修改後的詞是否仍可見。右欄標示選段中的證據，模型答對與否另以生成測試判定。 [驗算圖例](tools/check_figure.py)

[在 draw.io 編輯算例](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FPairPrompt%2Fmain%2Ffigures%2Farchitecture-v4.drawio) · [下載原始圖檔](figures/architecture-v4.drawio) · [SVG](figures/architecture-v4.svg)

</details>

舊版選原文時看不到問題。新版將文件摘要和一段連續原文放在同一預算內。將 8,192 tokens 分為 64 段，每段保留第一個已訓練的摘要 query，剩餘 960 槽交給原文。Cross-attention 只計算會用到的摘要，無需先算完 1,024 個再裁切。摘要只依賴文件，原文區間依問題而變。不同問題需要重新選段，完整前綴不能原封重用。

令 $Q$ 為相異問題 token，$f_D(u)$ 為該 token 在文件中的次數。用滑動視窗找出包含最多稀有問題線索的區間，重複出現只計一次。

$$
I^*=\arg\max_{|I|=h}\sum_{u\in Q\cap D_I}\log\frac{|D|+1}{f_D(u)+1}
$$

### 原文可見性診斷｜200 筆訓練樣本

![200 筆訓練樣本的答案可見與遺失筆數](figures/diagnostics.png)

| 方法 | 原文區間包含答案 | 比例 |
|---|---:|---:|
| 同長度中段 | 6 | 3% |
| V4 各半分配 | 20 | 10% |
| **Direct 每段一個摘要** | **50** | **25%** |
| 全部槽位保留原文 | 62 | 31% |

[原始計數](evidence/visibility-train.json) · [重算程式](v4/audit.py) · [選段器](v4/engine.py)

選段器只看到文件和問題。表中是選段後檢查答案字串的結果，未執行生成。Direct 較各半分配多保留 30 筆，但仍落後純原文 12 筆。要主張摘要值得保留，還需要確認最終問答能否補回這個差距。

正式腳本對照純原文、平均池化、CE 和配對訓練，並加入 Batch 4 獨立文件計時。**Direct 正式品質與速度待測。**

## 執行

只需重畫實驗圖時，依 [LaTeX 圖集](figures/latex/) 安裝依賴後執行 `python tools/paper.py`，無需 GPU。

依 [實驗方法](docs/v4.md) 準備資料與 encoder checkpoint。

```bash
./v4.sh full verify
./v4.sh full
```

完整報告位於 `results/v4/full/index.html`。需要和 [GESC](https://github.com/hanklin9188/GESC) 連跑時，可在 GESC 目錄執行 `./both-v4.sh full`。
