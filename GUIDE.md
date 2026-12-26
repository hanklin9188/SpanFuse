# Soft Prompt Compression · Llama 3.2-3B

本文檔對應 [研究規格](docs/design.md)。依使用者指定，第一模型改為 Llama 3.2-3B base，輸入及輸出寬度由權重讀取為 3,072。保留原規格作歷史對照。第二模型為 Llama 3.2-1B。

## 第一輪核心實驗

```bash
cd ~/projects/Soft-Prompt-Compression
./scripts/launch.sh core
```

第一輪檢驗三件事。比較 Pair 和 B3 的成對全對率，檢查 DP-loss 在相同預算能否勝過 DP-nll，最後評估 soft prefix 重用在 4K 與 8K 何時節省時間。先看 **results/core/index.html**，逐題差值在 contrasts.csv 與 papers-paired.csv。進度可用 `tail -f results/core/run.log` 查看。

核心設定在 configs/core.json，使用 seed 17、固定 β = 1、4× 和 8× 壓縮，保留單端與錯配消融、幾何分析、81 種分配枚舉和風險校準。SQuAD 和 HotpotQA 各取 64 個測試樣本，論文對照包括共用壓縮器的 MANTA 配置器與 FlexComp 方法重實作。E7 比較 B1、B4，輸出 128 個 token，暖機 2 次、正式 5 次，記錄使用 1 與 4 次的時間。這輪用於篩選假設。

`core` 不執行完整 MANTA 訓練、完整長文題庫、GESC 聯合後端矩陣和 1B 遷移。可重下相同指令續跑。完整版保留 `./scripts/launch.sh all` 及獨立的 results/all 路徑。

下列指令擇一即可。程式使用 nanovllm 環境和 base 繪圖環境，不需要手動切 Conda。已有 URTC 或 GESC 任務時，GPU 指令等待現有檔案鎖釋放。重跑同一指令從同一輸出目錄續跑。自訂位置請設定 `SPC_OUT`，其他專案的 `OUT` 不會影響此處。版本指紋改變請指定新的 SPC_OUT 路徑。

| 指令 | 工作 |
|---|---|
| `./scripts/launch.sh core` | 第一輪核心實驗，背景執行，輸出 results/core |
| `./run.sh prepare` | CPU 建立並驗證 SQuAD、HotpotQA、LongBench 和 RULER，準備外部原始碼，核對模型、詞表、標籤和套件 |
| `./run.sh audit` | CPU 全套預檢、小模型流程、中斷恢復、七個資料切分各取一段短文的五種方法與圖表驗證 |
| `./run.sh verify` | 兩份附錄及單元測試 |
| `./run.sh check` | CPU 隨機小 Llama，實際 tokenizer，縮小矩陣，僅測程式流程 |
| `./run.sh pilot` | 真實 3B 短測，一個 seed、每個主要訓練分支 20 步，含小型延遲測試 |
| `./run.sh smoke` | 單 seed，基礎記憶及主要分支各 500 個更新步，到 P2 結束 |
| `./run.sh gated` | 三個 seeds，各 seed 的 P2 若 8× 成對全對率未超過 B3 或自然 QA F1 下降超過 2 pp，就停止該 seed 後續工作 |
| `./run.sh all` | 全矩陣，三個 seeds。P2 未過仍跑後續，報告標示為探索 |
| `./scripts/launch.sh all` | 同樣的全矩陣，改由 tmux 背景執行，不要和前一列重複啟動 |
| `tail -f results/all/run.log` | 查看進度 |
| `./run.sh report results/all` | 只重畫報告，可將 all 換為其他實驗目錄 |
| `./run.sh ask results/all/17 data/example.txt "What is the code?"` | 完成訓練後，對自訂文件單次壓縮並回答一題或多題 |

輸出入口為 **results/all/index.html**。瀏覽器可直接開啟本機 HTML。圖檔為 PNG、SVG。summary.csv 為分 seed 指標，contrasts.csv 為相同文件跨 seed 平均後做群組 bootstrap 的差值。qa.csv 只計答案 token 的 PPL。strata.csv 依證據位置和任務分組。oracle.csv、risk.csv、geometry.csv、training.csv、timing.csv、factorial.csv、transfer.csv 在對應實驗有資料時生成。各 seed 子目錄保留原始 JSONL、模型及 cost head、校準殘差、階段狀態。故障請查 failure.json 及 run.log。訓練每百步留恢復點，未完成階段會回滾部分寫入的評分。配置代價樣本逐組保存，路由與長文 QA 每十組保存，E7 主矩陣逐配置保存。若核心訓練 OOM，釋放顯存後重下指令。

## 實驗安排

- **P0–P2** 核對原始輸入、輸入嵌入、梯度重算與配額。正式設定採 2,000 個訓練群組、300 dev、500 隔離 pilot，每組兩題。凍結 BF16 reader，Transformer 寬 256，段長 128，64 個巢狀槽。beta 搜尋只用 dev。主比較使用 B3 對照，同一份成對資料與配額，beta 為零。
- **E1–E3** 固定題集的差分譜、隨機基底、隱表示 PCA，主要預算 4× 和 8×，壓力測到 64×。另測無上下文、換文件、截斷、pooling、只用原文、僅差分加答案 CE、反向配對、放大及正規化梯度。測試集只用來評估。
- **E4–E6** 更長文件訓練和 4K、8K 外推。固定 encoder，將真實問題組損失回歸至段落代價表，非單調背包 DP 在精確可達容量求解。候選曲線使用 CPU，單預算採張量 DP，E7 的配置代價與 DP 在 GPU 上執行。小問題枚舉 81 種分配，另測數字密度、能量和 PCA 代理。共同界、直接界、翻轉、連續失真分別校準。校準群組 500，風險水準 5% / 10%，預設容忍值 0.1，無可行解時讀取全文。獨立路由不引用固定配額的覆蓋保證。校準只適用相同分布、相同 reader 和閱讀協議。自由生成不享有候選判讀保證。
- **E7** 首次建置、記憶重用、原文或 soft prefix KV 重用。4K、8K、16K，B1/B4，固定 32、128、512 個輸出，重用 1、4、16 次，10 次暖機、30 次穩態。B4 是同一文件的四條讀取，不能解讀為四份獨立文件的壓縮吞吐。此矩陣很大，尚無實測總工時。另用相鄰專案的 Llama 後端測 soft、權重量化和 GESC 的八組開關，各有 eager 及 graph。若有 choice-1.json 則取其方案，否則採 FP8-INT8 MLP 和 4× sink4。此組只測單一提示對的系統成本及首 token 命中，不能替代全品質評估。OOM 保留記錄。
- **E8** 切換 1B。隱藏維度不匹配時直接轉移標記為不相容，另做投影適配與全部 encoder 參數微調。

## 資料和依賴

預設使用本機 Hugging Face Llama 快照。環境路徑可用 PY、PLOT_PY 更改。實際模型路徑在 configs。使用 Python 3.11 以上，GPU 分支需要已安裝的 CUDA 版 PyTorch。系統延伸依賴同層的 GESC 和 URTC，缺少時會記錄缺失。

自然問答採 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/)（Rajpurkar et al.，CC BY-SA 4.0）。腳本以 SHA-256 核對原始檔，依文章分組，每段取第一題，去除重複段落，針對有標籤的官方 dev 分為 pilot 和 test。衍生檔沿用相同授權。使用本機資料時可依 data/qa.jsonl 欄位提供額外已核實版本和授權的自然問答。
正式矩陣另含 1,050 題。前 200 筆 [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor 驗證集、[LongBench](https://huggingface.co/datasets/THUDM/LongBench) 的 Qasper、2WikiMQA、MultiFieldQA-en 共 550 筆，和 [RULER](https://github.com/NVIDIA/RULER) 的 niah_single_1 noise 4K、8K、16K 各 100 筆。使用相同 reader 提示和正規化 EM、F1，RULER 另列目標字串召回率。資料子集及提示與官方全榜不同。輸入超過 256 段或模型上限會標記 length_limit，CUDA 記憶體不足標記 OOM。請同時看有效樣本數與失敗表。

## 如何判讀貢獻

- 同一種任務的長文證據在開頭、中間和末尾都有樣本。校準與主測試使用相同生成規則和不同亂數流。OOD 另列。幾何診斷提供分組五折預測的 R² 及相對控制變數的增量。
- B3 和 Pair 比較差分監督。另測只重建、錯配教師、同訓練步數下是否允許配置損失更新 encoder。Query-aware 可看問題，Confidence-cascade 是信心門檻代理。兩者均為診斷，不能宣稱已重現 AdaMem 或 FlexComp。
- MANTA-allocator 使用 [MANTA](https://github.com/SII-ljh/MANTA) 的配置器、oracle 與損失，輸入為共用 soft bank 的首層 K/V。這能隔離配置方法的效果。完整 MANTA 另需官方環境和相容權重。
- `./run.sh check && ./scripts/check_resume.sh` 使用 CPU 隨機模型，在臨時副本模擬中斷，逐位元組比較路由和評估輸出。此測試沒有 3B 品質或實際 CUDA Graph 效能意義。

## 兩篇論文比較

`./scripts/launch.sh all` 先驗證本機環境與資料，再執行原有三個 seeds 的研究矩陣。接著重用 seed 17 的 encoder、head-loss 與 elastic 權重，對同一批 SQuAD 和 HotpotQA 各 200 題做補充比較。文件上限 4,096 tokens，greedy 生成上限 32 tokens。觀察結果時請查看截斷數。

1. **固定預算**。每段平均 2、4、8、16 個槽位，SPC 和 MANTA 配置器共用相同表示、固定總容量及精確 DP，另有均勻分配對照。最低預算只有一種配置，供一致性檢查。模型訓練與搜尋資料量並未完全對齊。
2. **[FlexComp](https://arxiv.org/abs/2609.11192)**。以本機 encoder 重實作預算條件訓練、使用生成對數機率的級聯、平衡取樣訓練的 K 預測器。使用 SQuAD 訓練 2,000 筆，另以 pilot 128 筆校準。若沒有合格標籤就明示缺值。重播預算曲線不計作即時推論加速。
3. **[完整 MANTA](https://github.com/SII-ljh/MANTA)**。若沒有指定 MANTA_DIR，主指令會自動啟動 PG-19 預訓練和 MRQA 微調，預設各 20,000 個 optimizer steps，每步累積 16 個樣本。這是額外的長時間訓練。使用官方程式，調整為單卡、凍結權重共用與梯度重算。隔離環境使用 transformers 4.43.1 並沿用主環境的 PyTorch 2.8.0 和 CUDA。若已有相容權重，可於啟動前設定 MANTA_DIR 指向含 output/config.json 和 output/instruction_adapter.pt 的目錄。完整 MANTA 採相同 QA 提示和三個容忍值，訓練資料與其他組不同。其 KV 槽位與 soft token 的運算成本分開解讀。

原始資料快取在 data/native。完整 MANTA 每 2,000 步保存一次權重，上游續跑不恢復 optimizer 狀態。重下同一指令可沿用已完成階段。主頁會在啟動完整 MANTA 前先顯示受控比較，後續完成會再更新。

- `results/all/index.html` 集合原實驗與兩篇比較
- `results/all/papers-comparison.svg` 與 PNG 提供固定預算曲線
- `results/all/papers.csv`、`papers-paired.csv` 收錄 F1、平均槽位與逐題 bootstrap 95% 區間
- `results/all/papers/` 保存回答、門檻、模型、日誌和恢復點

ICAE、DAST、AdaMem 均不在本次 all 流程中。
