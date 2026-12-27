# SpanFuse

<sub>原名 PairPrompt</sub>

**在有限的上下文裡，哪些內容必須逐字保留？** SpanFuse 讓凍結的語言模型同時讀到少量學習式摘要和一段與問題相關的原文。摘要提供全篇線索，原文保留名稱、數字與可被改寫的事實。

Llama 3.2-3B · RTX 4080 SUPER 16 GB · Frozen reader · 8,192 → 1,024 document slots

![同一份文件的摘要與問題導向原文共享預算，下方展示分散證據與摘要回收的待測方案](figures/main.svg)

[編輯 draw.io](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FSpanFuse%2Fmain%2Ffigures%2Fmain.drawio) · [向量 PDF](figures/main.pdf) · [LaTeX 圖集](figures/latex/) · [V4 數據](evidence/v4/) · [V5 推導與實驗](docs/v5.md)

圖上方為 V4 Direct，下方為 V5 待測假說。圖中的色塊只示意配置，以下數據全部來自 V4 實測。

## 一份預算，兩種記憶

Direct 把 8,192 tokens 切成 64 段，每段只計算第一個已訓練的摘要 query。剩下的 960 個位置給原文。滑動視窗獎勵不同的問題 token，文件中越少見的線索權重越高。重複出現同一線索只計一次。

$$
64\ \text{summaries}+960\ \text{original tokens}=1{,}024\ \text{slots}
$$

這是 **8× 文件位置壓縮**。系統指令與問題另計，短文件會按段取整。編碼器仍須讀完整份文件，速度測試包含編碼與選段。

## 四份獨立文件可以快多少？

![Batch 4 獨立文件的端到端吞吐和首 token 時間](figures/v4-speed.png)

四份文件分別編碼，每份輸出 128 tokens。Direct 相對完整輸入達到 **2.48× 吞吐**，首 token 等待降低 **86.6%**，峰值配置記憶體降低 **43.6%**。各半分配的 V4 在這個工作負載略快。

| 方法 | tok/s | TTFT 毫秒 | TPOT 毫秒 | 峰值配置 GiB |
|---|---:|---:|---:|---:|
| 完整文件 | 74.48 | 2,943 | 30.93 | 12.02 |
| V3 | 174.44 | 395 | 19.92 | 6.78 |
| Raw 全原文 | 176.35 | 382 | 19.85 | 6.82 |
| V4 各半 | **188.32** | 398 | **18.22** | 6.78 |
| Direct | 185.09 | 395 | 18.67 | 6.78 |

## 摘要是否值得占用原文位置？

![兩組問答的完整文件、原文、池化、CE 與配對訓練對照](figures/v4-quality.png)

相較 V3，Direct 的 SQuAD 提高 **23.09** 分、HotpotQA 提高 **22.06** 分。同一預算下，最關鍵的對照是把所有位置用於原文的 Raw，以及在相同選段上替換摘要的 Mean pooling 和 CE。

![Direct 減去各對照的配對 F1 差與百分位區間](figures/v4-deltas.png)

- **SQuAD，128 題。** Direct 相對 Raw 提高 6.74 分，配對 95% 區間為 [1.11, 12.64]。相對完整文件仍低 12.48 分。
- **HotpotQA，64 題。** Direct 得 49.84 分，完整文件為 44.40 分。差值區間為 [−7.07, 17.41]，尚無法判定穩定勝出。
- **訓練貢獻。** 兩個任務都優於平均池化。相對相同路由的 CE，差值區間包含或觸及零，仍需驗證配對訓練本身的貢獻。

| 48 組／任務 | Full | V3 | Blind | Raw | Direct |
|---|---:|---:|---:|---:|---:|
| Archive 數字檢索 | 100% | 60.42% | 0% | 100% | **100%** |
| RULER 數字檢索 | 100% | 100% | 12.5% | 100% | **100%** |
| Edits 前後都完全答對 | 22.92% | 12.50% | 0% | 12.50% | **12.50%** |

Raw 也在兩組檢索拿到滿分。這比較支持問題導向選段的價值。改寫前後都答對的只有 6/48 組，保住數字仍不足以保住對事實改動的反應。

## 哪些情況仍會變慢？

![重複文本 Batch 1 與共用文件 Batch 4](figures/v4-repeat.png)

重複文本 Batch 1 的 Direct 只有 49.46 tok/s，低於 V3 的 62.24。共用文件 Batch 4 則達 201.51 tok/s。共用編碼與獨立請求分開報告，不能用前者推估後者。

## V5 實驗｜當線索散落在兩處

先保留 Direct 已找到的問題詞，只有能嚴格擴大覆蓋時才允許兩段原文。若某段原文已完整保留，就用該段的摘要位置換取相鄰內容。兩個操作分開消融，檢驗能否改善 Edits 並維持速度。[推導、失效條件與驗收](docs/v5.md)

## 重現

依 [環境與模型](docs/v4.md) 備妥 V3 資料和編碼器後執行 `./v5.sh full`。與 [KVQuota](https://github.com/hanklin9188/KVQuota) 相鄰安裝時，從 KVQuota 執行 `./both-v5.sh full` 會連跑兩套並產生同一份報告。歷史 V4 指令為 `./v4.sh full`。

V4 暖身 2 次、正式 5 次取中位數。峰值為 PyTorch 最大配置量。各對照共用同一模型與本地測試框架，未涵蓋外部論文的官方實作。

[實驗協定](docs/v4.md) · [速度](evidence/v4/speed.csv) · [品質](evidence/v4/quality.csv) · [配對差](evidence/v4/paired.csv) · [完整驗收](evidence/v4/checks.csv) · [先前的切空間消融](V3.md) · [歷程](HISTORY.md)
