# SpanFuse · 保留關鍵事實差異的自適應 Soft Prompt Compression

**Preserving Counterfactual Responses under a Soft Token Budget**  
研究規格 v2.0　｜　2026-12-25　｜　目標平台 RTX 4080 SUPER 16 GB

> **一句話**　讓壓縮器學會哪些細節一改就會改變答案，把有限的 Soft Tokens 優先花在壓縮後容易失去這些差異的段落。推論只讀原文一次，不生成反事實文件，也不先執行完整的教師模型。

**研究狀態**　這是一份可實作、可否證的提案。附錄提供可重跑的數學驗證。所有模型品質、加速、壓縮極限與新穎性主張都待比較實驗。本文的「教師」指同一凍結 LLM 讀取原始上下文的路徑，「學生」指其讀取連續記憶向量的路徑。

## 研究主線

**把「改一個事實，答案是否跟著正確改變」變成可量測的壓縮成本。** 先用成對文件訓練可變長記憶，再於離線評估每個候選長度下的回答風險，最後讓輕量預測頭從原文直接估計成本，在指定品質門檻內選最短配置。部署不需要第二份文件。

| 核心問題 | 直接閱讀 | 可以主張的範圍 |
|---|---|---|
| 模型洩漏了哪些關鍵差異？ | 4.1–4.5 | 對齊問題與候選後的有限差分恆等式 |
| 何時能認證兩個回答都保留？ | 4.5–4.6 | 正間距、同一候選集、給定讀取位置 |
| 需要多少個槽位？ | 7.2–7.5 | 對代理成本精確求解，另列真實品質的條件界與統計校準 |
| 流形與內在維度有何作用？ | 3、4.4、E1 | 解釋哪些變化可壓縮，驗證是否有額外預測力 |
| 高倍率是否真有價值？ | 10–11 | 同時檢查成對正確率、自然問答、旁路和實機成本 |

**核心可否證預測**　同一凍結主模型、訓練文本、編碼器容量與總槽位下，成對目標應比獨立蒸餾兩份文件減少錯綁定。同一品質門檻下，依差分風險配置應比一般 NLL 配置使用更少的實際槽位。若第一項成立而第二項失敗，保留訓練目標並採固定預算。若兩項皆失敗，就不應藉由加入其他模組掩蓋結果。

## 0　閱讀地圖

| 問題 | 章節 |
|---|---|
| 為什麼選這個研究問題，跟既有方法差在哪？ | 1 |
| 流形、內在維度與模型回答之間有什麼關係？ | 2–4 |
| 如何用同一個壓縮器產生不同長度並決定預算？ | 5–7 |
| 如何在 16 GB GPU 訓練與部署？ | 8–9 |
| 如何驗證高壓縮下的品質、速度與理論？ | 10–13 |
| 怎麼先驗算公式與求解器？ | 附錄 A |

## 1　問題、研究假設與定位

### 1.1 先看一個會讓摘要型壓縮失敗的例子

| 文件 | Alice | Bob | 問題 | 正解 |
|---|---:|---:|---|---:|
| 原文 | 100 元 | 200 元 | Alice 有多少錢？ | 100 |
| 只交換歸屬 | 200 元 | 100 元 | Alice 有多少錢？ | 200 |

兩份文件包含相同的人名、數字與主題。若壓縮器只保存「兩個人、兩個金額」，主題摘要可以很好，兩題卻無法同時答對。相反地，改寫語氣或更換不相關的日期，答案應該維持穩定。因此要同時測量**該變的回答是否改變**和**不該變的回答是否穩定**。

### 1.2 三個可以被實驗推翻的假設

| 假設 | 預測 | 否證條件 |
|---|---|---|
| H1　回答變化有可壓縮結構 | 少數回答變化方向能解釋多個未見改動的反應 | 在新實體、模板和任務上，低維基底沒有優於隨機等秩基底 |
| H2　成對訓練有額外價值 | 相同訓練資料、算力與槽位下，關係綁定正確率提升 | 單獨蒸餾兩份文件已同樣有效，或一般任務明顯退化 |
| H3　損失可用低成本預測 | 預測各段失去哪種回答變化，能改善固定總預算分配 | 均分、一般 NLL 配額或簡單實體計數同樣好，且成本更低 |

**首要成功標準**　在未見文件與問題上，以更少的實際 Soft Tokens，達到事先登記的品質門檻。速度另以包含 encoder、配額決策、LLM 與輸入搬移的整體時間驗證。

### 1.3 相近工作與真正需要證明的差異

| 工作 | 已有方向 | 本文應如何區隔與比較 |
|---|---|---|
| [ICAE，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b276510ec2d3f6613a8b60c41ff0438-Abstract-Conference.html) | 把長上下文編成短記憶向量 | 比較相同主模型與記憶長度下的保真能力 |
| [DAST](https://arxiv.org/abs/2502.11493) | 依內容差異動態配置 Soft Tokens | 同容量比較段落配額 |
| [FlexComp](https://arxiv.org/abs/2609.11192) | 單一模型、多壓縮比與輸入路由 | 保留相同多預算訓練，單獨更換訓練訊號 |
| [AdaMem](https://arxiv.org/abs/2609.22100) | RAG 中以問題相關性配置記憶 | 另設已知問題的比較組，不把額外問題資訊當成免費優勢 |
| [MANTA](https://arxiv.org/abs/2612.32455) | 巢狀記憶、容忍度與額外損失預測 | 最重要對照。固定編碼器，直接比較一般損失曲線與反事實回答損失曲線 |
| [The Origins of Representation Manifolds in LLMs](https://arxiv.org/abs/2505.18235) | 語言表示的幾何與非線性結構 | 幾何動機不能直接推定 Soft Token 容量 |

**候選新意**是讓同一個「回答變化保留」目標同時產生訓練訊號、段落成本與可稽核的失敗診斷。可變長度、蒸餾、SVD、背包 DP 與流形本身均為既有工具。以上為相關工作起點，正式投稿前要逐篇核對全文、版本與程式，不宣稱首創。

## 2　符號、任務與架構

令文件 $X=(X_1,\dots,X_B)$ 有 $N$ 個 token，分為 $B$ 段。系統指令、使用者問題 $q$ 與輸出前綴保留原始 token。主實驗是**問題未知、同一份壓縮記憶可被多次使用**。不把答案、測試問題或教師隱狀態藏入部署輸入。

| 符號 | 意義 |
|---|---|
| $F_W$ | 凍結因果語言模型，輸入維度 $d$ |
| $E_\theta$ | 輕量可訓練段落編碼器，共用參數 |
| $m_b,M$ | 第 $b$ 段保留的槽位與總和 $M=\sum_b m_b$ |
| $Z_b(m_b)$ | 連續向量，形狀 $m_b\times d$，直接供主模型使用 |
| $p(X,a),\hat p(X,a;m)$ | 同一讀取位置 $a$ 的完整與壓縮模型輸出分布 |
| $X^{(j)}$ | 對原文做第 $j$ 個有標記的最小改動 |
| $a$ | 問題與共同的 teacher-forced 回答前綴，或固定候選判讀位置 |

主模型讀取順序為系統指令、依原始順序串接的 $Z_1,\ldots,Z_B$、未壓縮問題與生成提示。主模型位置採連續壓縮位置。原文的段序與段內位置於 Encoder 注入。完整與壓縮序列在問題位置按語義對齊，不比較兩邊不同位置的整段 hidden states。

```mermaid
flowchart TD
    A["原始文件"] --> B["分段與輕量編碼"]
    B --> C["各段有序記憶向量"]
    B --> D["預測候選長度的失真"]
    D --> E["固定總預算配置"]
    E --> F["依段序保留向量前綴"]
    C --> F
    F --> G["凍結 LLM"]
    Q["未壓縮的問題"] --> G
    G --> H["答案"]
```

離線教師只參與訓練、校準與評估。上圖是完整部署路徑。主線不依賴 MPHF、Expander、重建全長隱狀態或改寫主模型 Attention。先把研究價值集中在訓練目標與預算配置。

## 3　理論一：從流形轉向模型可觀察的自由度

### 3.1 為什麼不能把 PCA 維度換成 token 數？

把 1,024 個不同帳號排在實數線上，點雲的幾何維度很低，但顛倒帳號與人的對應就可能改變所有回答。反過來，措辭豐富的文件可能對特定問題只傳遞一個布林值。研究對象應是「文件變動如何影響回答」。本節給出局部連續理論，第 4 節再處理真實離散文本。

### 3.2 回答空間與局部度量

假設局部語意因素由 $u\in\mathbb R^r$ 參數化，連續表示 $H=\psi(u)$ 描述一個可微的局部座標圖。令 $a$ 取自有限、事先指定的讀取集合，權重 $\pi_a>0$ 且和為 1。定義堆疊向量

$$
g(u)=\bigoplus_a \sqrt{\pi_a}\sqrt{p_a(u)},\qquad \|g(u)\|_2=1.
$$

平方根逐元素作用。兩個表示的平方距離等於加權 squared Hellinger distance 的兩倍，與 KL 相比，即使有零機率也能比較有限差異。微分時要求相關機率為正。令 $l_a$ 為 logits、$J_a=\partial l_a/\partial u$、$F_a=\operatorname{diag}(p_a)-p_ap_a^\top$。由 $dp_a=F_a dl_a$，

$$
d\sqrt{p_a}=\tfrac12\operatorname{diag}(p_a^{-1/2})F_a J_a\,du.
$$

將 $F_a\operatorname{diag}(1/p_a)F_a=F_a$ 代入，得到

$$
G=J_g^\top J_g=\tfrac14\sum_a\pi_a J_a^\top F_aJ_a,\qquad
\|g(u+\delta)-g(u)\|^2=\delta^\top G\delta+o(\|\delta\|^2).
$$

$G$ 為半正定。其零方向表示所選讀取集合在該點一階看不見的改動，並不保證其他問題或更大改動也不敏感。若在局部有常秩，$\operatorname{rank}J_g$ 描述局部回答像的維度。正式實驗不需構建完整 Jacobian。

### 3.3 命題一：固定槽位的局部限制

設壓縮路徑在固定配額、固定順序的鄰域中寫成 $\hat g(u)=D(C(u))$，其中 $C(u)\in\mathbb R^{Md}$。$D$ 取得相同讀取條件，沒有可變長文字、其他記憶或原文旁路。由鏈式法則

$$
\operatorname{rank}J_{\hat g}\le Md.
$$

令 $A=J_g\Sigma_u^{1/2}$，局部擾動 $\delta=\Sigma_u^{1/2}\xi$，$\mathbb E[\xi\xi^\top]=I$。將 Jacobian 差的期望平方寫成 Frobenius 範數，由最佳低秩近似定理得

$$
\mathbb E\|(J_g-J_{\hat g})\delta\|^2
=\|A-J_{\hat g}\Sigma_u^{1/2}\|_F^2
\ge \sum_{j>Md}\sigma_j(A)^2.
$$

若要求精確保存局部微分，必要條件為 $Md\ge\operatorname{rank}(A)$。若每個 token 先被限制為 $h$ 維並透過固定映射輸出，且無其他通道，則可將 $Md$ 換為 $Mh$。

**限制**　這是局部微分失真的必要條件。$Md$ 通常遠大於可測方向數，此下界經常為零。它不提供可達壓縮率，不能把估計秩除以 $d$ 就當成所需槽位。跨離散路由邊界不可直接套用鏈式法則。因此實際預算由可測的失真曲線決定。

## 4　理論二：離散回答變化的精確分解

### 4.1 不需要可微文字的測量單位

對原文 $X$ 和修改版 $X^{(j)}$，用相同問題、候選與共同前綴，取 $g(X)$ 和 $g(X^{(j)})$。壓縮版對兩份文件使用相同配額，以免把路由差異誤判為表示差異。令

$$
r_j=g(X^{(j)})-g(X),\quad
\hat r_j=\hat g(X^{(j)})-\hat g(X),\quad
D_\Delta=\sum_j w_j\|r_j-\hat r_j\|^2,\quad \sum_jw_j=1.
$$

所有 $w_j\ge0$。教師若把改動視為無關，學生也應維持穩定。教師若改變答案，學生要保留變化的方向與大小。離散差分在此只是割線，不能無條件當作切向量。

### 4.2 命題二：成對損失究竟增加了什麼？

令 $e_0=\hat g(X)-g(X)$，$e_j=\hat g(X^{(j)})-g(X^{(j)})$，則 $\hat r_j-r_j=e_j-e_0$。直接展開得

$$
\|e_j-e_0\|^2=\|e_j\|^2+\|e_0\|^2-2e_j^\top e_0.
$$

因此，成對目標會額外懲罰兩個誤差朝相反方向偏移。若兩份答案都產生相同偏差，成對損失可為零。必須保留原始分布蒸餾。由三角不等式和平方的凸性，對任意 $\gamma>0$，

$$
\sum_jw_j\|e_j\|^2
\le (1+\gamma)\|e_0\|^2+(1+1/\gamma)D_\Delta.
$$

證明為 $e_j=e_0+(\hat r_j-r_j)$，對交叉項套用 $2ab\le\gamma a^2+b^2/\gamma$。此界只涵蓋已指定的改動與讀取分布。單點蒸餾本來就能控制差分的上界，因此成對學習能否在有限容量下帶來額外收益必須以匹配算力的對照驗證。

### 4.3 命題三：從幾何差距到判讀正確性

對單一問題的候選答案機率，令正解 $c$ 是教師最高分，平方根間距為 $\mu=\sqrt{p_c}-\max_{k\ne c}\sqrt{p_k}>0$。若 $\|e\|_2<\mu/\sqrt2$，則學生也選 $c$。因任一對候選差的偏移不超過 $\|{\bf e}_c-{\bf e}_k\|_2\|e\|_2=\sqrt2\|e\|_2$，其中粗體為單位基底。

因此同一問題的修改版若滿足
$$
\|e_0\|+\|\hat r_j-r_j\|<\mu_j/\sqrt2,
$$
就可保留該修改版的教師首選。此處各量均針對單一讀取，禁止拿跨問題平均誤差直接代入。教師錯誤時只保證模仿，候選排序也不等於自由生成。報告「可認證比例」時，分母與教師正確率一併公布。

### 4.4 內在維度如何真正參與實驗

構造 $R=[\sqrt{w_j}r_j]_j$，學生矩陣 $\hat R$ 同理。對 $R=U\Sigma V^\top$，令 $P_k=U_kU_k^\top$。按輸出空間投影，

$$
D_\Delta=\|P_k(R-\hat R)\|_F^2+\|(I-P_k)(R-\hat R)\|_F^2.
$$

若只允許秩 $k$ 的線性近似，最小殘差為 $\sum_{j>k}\sigma_j^2$。定義 $k_{95}$ 為累積能量達 95% 的最小秩，另報總能量 $\|R\|_F^2$。全零時令 $k_{95}=0$。以 $R^\top R$ 的小矩陣算譜即可。

**關鍵實驗**　用一半改動估計 $U_k$，在同一坐標系的另一半測試投影殘差。比較隨機正交基底、一般 hidden-state PCA、只用總能量與簡單實體密度。不同問題集合或候選順序不對齊時不可共用基底。報告秩是否被改動數或候選數截斷。若只有單一二選一問題，幾何診斷維度太小，必須加入多個獨立問題或使用共同詞表。此分析只在離線執行。

### 4.5 核心推論：保留多少差異，才能保住一對答案？

本節將訓練目標與選擇槽位的風險指標連起來。針對同一題的原文和修改版，定義共同誤差 $c=(e_0+e_1)/2$ 與對比誤差 $v=(e_1-e_0)/2$。這裡 $e$ 是單一候選判讀分布的平方根誤差。兩端均權時，成對蒸餾有精確形式

$$
L_\beta=\frac{\|e_0\|^2+\|e_1\|^2}{2}+\beta\|e_1-e_0\|^2
=\|c\|^2+(1+4\beta)\|v\|^2.
$$

**解讀**　單點蒸餾已經看見一部分差異。設 $\beta=1$ 是把對比誤差的平方權重從 1 調到 5。若兩端誤差相同，這項改動沒有額外影響。若兩端剛好相反，則新損失是單點的五倍。這個等式也提示了公平實驗需要控制總梯度尺度。

**推導**　令 $a=1+4\beta$，$\beta\ge0$。對兩個端點分別使用加權 Cauchy–Schwarz，

$$
\max_{i\in\{0,1\}}\|e_i\|^2
=\max_\pm\|c\pm v\|^2
\le (1+a^{-1})(\|c\|^2+a\|v\|^2).
$$

兩端教師皆有唯一首選時，令 $\mu_*=\min(\mu_0,\mu_1)$。結合 4.3 的首選保持條件得到

$$
\boxed{L_\beta < \frac{\mu_*^2}{2(1+a^{-1})}
\quad\Longrightarrow\quad
\text{兩份文件均保留各自教師的首選。}}
$$

**例**　若 $\mu_*=0.2$，$\beta=1$，則充分門檻為 $0.01667$（顯示值經四捨五入，實作使用原式）。若 8 個槽的損失為 0.012、4 個槽為 0.021，只能認證 8 槽。4 槽仍可能答對，需記為未認證。這是數學示例。

### 4.6 從成對結果到文件風險

對每一組有效改動與問題 $j$，用上式構造有界分數

$$
u_j(m)=\min\left\{1,\frac{2(1+a^{-1})L_{\beta,j}(m)}{\mu_{*,j}^2}\right\}.
$$

教師平手時直接取 1，不能在分母加大常數後沿用原保證。令 $I_j=1$ 表示至少一端的教師首選被改變。充分條件的逆否命題給出 $I_j\le u_j$，故

$$
\sum_j w_j I_j\le D_X^{\rm rank}(m)=\sum_j w_j u_j(m).
$$

固定問題集合時這是一條可直接核對的上界。若教師兩端皆正確，它也上界該組成對錯誤。整個資料集的真值成對錯誤率至多是教師原有的成對錯誤率加上此界。其證明是把每次錯誤分成教師已錯與教師原本正確但學生改變首選兩類，使用聯集界。

**不可跳過的反證對照**　直接用已知端點誤差可得到
$u_j^{\rm direct}=\min(1,\max_i 2\|e_i\|^2/\mu_i^2)$，它不大於上述共同門檻界。也可直接測量二元翻轉標籤。共同界的研究假設在於它和訓練目標一致，可能較容易預測；本身並不更緊。三者都必須用相同預測頭比較。若大量樣本飽和在 1，改用 direct 或實際翻轉率作校準標籤，明列版本與結果。

**配對決策邊界**　診斷表示時，兩份文件固定同一配額。評估部署時，每份文件可獨立選配額，此時恆等式仍然成立，但損失已包含配置改變。第 7 節的校準保證針對一份原文所選的配置，套用至該份文件預先定義的配對測試。若要保證兩份各自動態選長度後的表現，另凍結整個部署政策，在獨立文件組重新估計配對風險。兩個協議分開報告。


## 5　壓縮器設計

### 5.1 第一版架構與預算

首版凍結 Qwen3-0.6B。從實際 config 讀取 $d$，下列以 $d=1024$ 為例。文件依句界分成最多 128 個 token 的非重疊段落。固定長度實驗先直接按 128 切段。跨段關係由主模型讀取有序的記憶向量，首版不做全域 Encoder Attention。所有以下設定均為起始超參數。

| 模組 | 形狀或規格 | 用途 |
|---|---|---|
| Input | 凍結詞嵌入 $[B,128,d]$，線性降到 256 | 重用詞表，padding 遮罩 |
| Local encoder | 2 層雙向 Transformer，4 heads，FFN 768，RMSNorm，段內位置與段號編碼 | 整合數字、人物與否定等局部關係 |
| Slot extraction | 64 個可學習 query 對段內特徵做一次 cross-attention | 同時輸出所有可用向量，無需每種長度重跑 encoder |
| Output | $256\to d$ 線性投影，按凍結詞嵌入的典型 RMS 初始化尺度，學習增益 | 對齊主模型輸入尺度 |
| Cost head | mean/max pooling 拼接，MLP $512\to128\to6$，softplus | 預測各候選長度的非負成本 |
| 候選長度 | 每完整段 $\{2,4,8,16,32,64\}$ | 對應 64× 至 2×。首輪只用 8、16、32、64 |
| Full fallback | 整份文件原始 token | 品質風險過高或長度太短時旁路，單獨計入平均成本 |

$Z_b(m)$ 永遠取同一組有序向量的前 $m$ 個。所有槽可讀原始段落，不能在選長度後偷偷把剩餘向量再傳給主模型。尾段保留不超過其有效長度的候選，單 token 尾段保留 1 個槽並單列計數。若額外加入分隔符，它們也計入 $M$。主線用段號嵌入，不插入分隔符。禁止把答案或使用者問題送入可重用記憶。

**選擇理由**　巢狀槽位讓不同預算共享編碼成本。保留更多槽位可能改變主模型的位置與 Attention，所以不假設品質單調。先完整計算 64 槽再選前綴，實際 encoder 成本必須全算。若 profiling 顯示浪費主要來自未採用槽位，才改成先路由再依配額分組產生槽位。

### 5.2 何時加入稀疏保護？

首版不加第二條路。只有當高失真集中在少量片段，而且原始 token 保留基線有效時，才做一個可選改動。在總預算內保留少量高風險原文 span，按來源順序組回。基線比較隨機保留、數字規則與預測風險。此組必須標示 hybrid compression，不混入純 Soft 結果。

若要進一步使用 Expander，須先證明殘差可稀疏近似，在相同總槽位下比較直接保留、一般隨機稀疏映射與有擴張性保證的圖。集合內唯一鄰居仍會受到集合外訊號干擾。若摘要槽加直接保留已更好，即停止圖編碼支線。

## 6　資料、教師訊號與訓練

### 6.1 如何得到可控的反事實文件

先生成結構化紀錄，再渲染成不同語言模板。每一筆記錄包含唯一實體 ID、屬性、時間與來源段號。用確定性程式計算答案，對改動前後各驗算一次。原文與改動版本屬同一資料群組。保留無關改動為負對照。

| 家族 | 有效改動 | 不應影響目標的改動 | 主要指標 |
|---|---|---|---|
| 歸屬交換 | 兩人交換數值，詞袋相同 | 交換無關兩人的數值 | 成對全對率 |
| 否定與條件 | 許可改禁止、必要條件切換 | 同義改寫 | 正確翻轉率 |
| 時間覆寫 | 修改最新一筆，必要時重排日期 | 修改已被覆蓋的早期紀錄 | 最新狀態命中 |
| 多跳關係 | 修改中間指向，需跨段連接 | 修改不在路徑上的節點 | 多跳 EM |
| 無關干擾 | 插入近似實體或重複背景 | 答案不變 | 干擾前後均答對率 |

每份文件抽 2–8 題，含直接、跨段與無關題。改動位置均衡分布在開頭、中段、末端。配對盡量保持 tokenizer 長度與段界，另設長度改變壓力組。候選答案順序隨機化，同一對內固定。不得讓固定模板、答案長度或位置洩漏正解。自然文本若無可信事實修改，只使用真實 QA 與蒸餾，不自動視生成的反事實為真值。

### 6.2 兩種讀取模式

1. **候選判讀**。首版用固定答案標籤 A/B/C/D，先檢查前導空格後是否各為一個 token。若否，對各候選完整答案用 teacher forcing 加總對數機率，再對候選作 softmax。配對內用相同問題和候選順序。候選集合外的錯誤另由自由生成揭露。
2. **開放生成**。蒸餾同一份文件的教師和學生在相同 gold prefix 上的 next-token 分布。兩份文件的答案分歧後，不強行對齊不同 prefix。差分只算首個答案位置、共用前綴或事先對齊的選項。生成評估不餵入 gold prefix。

全詞表蒸餾若超出記憶體，教師離線保存 top-32 token ID、機率與剩餘質量。兩個版本差分時使用同一分區。可用同一對教師 top-k 聯集，另存兩邊在聯集上的精確機率及 other，不能將未入某側 top-k 的 token 當成零。學生以同一集合和餘量計算。合併尾部可能低估失真，需在抽樣子集與全詞表結果比對。候選 KL、聚合 KL、完整 KL 各自報告。

### 6.3 訓練目標

定義 $\mathcal L_{\rm point}$ 為原文與修改版兩邊加權平均的 $\|\hat g-g\|^2$。令 $\mathcal L_{\rm ans}$ 為有驗證標籤的答案 token 平均交叉熵。主目標

$$
\mathcal L_{\rm enc}=\mathcal L_{\rm ans}
+\alpha\mathcal L_{\rm point}+\beta D_\Delta.
$$

先取 $\alpha=1,\beta=1$。開發集只搜尋 $\beta\in\{0,0.25,1,4\}$。教師答錯或教師忽略改動時，保留真值交叉熵，將相應成對蒸餾權重降為零並記錄比例。評估集不因此剔除。自然 QA 未配對者只使用前兩項。用實際有效樣本數正規化每個 loss。相同配對資料的 $\beta=0$ 是最關鍵控制組。

### 6.4 訓練流程

| 階段 | 操作 | 進入下一階段的條件 |
|---|---|---|
| A　接線 | 選 32–64 份短文件，先用原始 embedding 經 inputs_embeds 重播，再固定 2× 過擬合 | 未壓縮 logits 與標準路徑吻合，梯度能從 LLM 回到 encoder |
| B　基礎記憶 | 512–1024 token，2×、4× 等頻。用自然 QA、重建抽樣片段與 point loss | 在未見文件優於無上下文與等長 pooling |
| C　差分訓練 | 1K–2K，抽最大、最小和中間長度，配對共用配額。每四步一次非均勻分配 | 先確認 4×、8×，再開 16×。保留固定資料量的單點蒸餾對照 |
| D　成本學習 | 凍結 encoder，離線取得不同配置的真實模型失真，訓練 cost head | 在留出文件比較選擇後的實際 regret，不能只看回歸誤差 |
| E　校準與封存 | 固定所有超參數，另用獨立 calibration split 選整體風險上限 | 一次性跑測試矩陣，失敗後若重訓須換新測試集 |

建議 AdamW，encoder LR $2\times10^{-4}$，cost head $5\times10^{-4}$，weight decay 0.01，warm-up 3%，gradient norm clip 1。microbatch 1 對，必要時兩次前向分開重算，累積到 8 對。先 500 步 smoke test，每 100 步記錄 held-out 4×/8×、峰值與耗時，再決定正式訓練步數。正式比較對齊訓練 token、教師查詢次數與 GPU 小時，三者無法同時相同時分別提供等資料與等算力結果。參數皆為規劃值。

## 7　由回答失真推導預算配置

### 7.1 真實目標與可求解近似

令 $D_X(m)$ 是在文件 $X$ 的問題與修改分布上，$\mathcal L_{\rm point}+\beta D_\Delta$ 的平均，部署時未知。理想問題為

$$
\min_m\sum_b m_b\quad\text{使得}\quad D_X(m)\le \epsilon.
$$

不同段落會相互影響，改變某段長度也會改變之後的位置。不存在普遍的段落失真可加定理。令可學習的代理分數為

$$
\hat D_X(m)=c_0(X)+\frac1B\sum_b c_\phi(H_b,m_b).
$$

首版取 $c_0=0$。cost head 只看原始文件的 encoder 特徵。對每份文件抽均分、局部縮短、固定總長交換、隨機混配與極端配置，測量完整學生路徑。以 Huber 回歸整份文件的失真，再加同文件配置的排序損失

$$
\mathcal L_{\rm rank}=\operatorname{softplus}
\left[-\operatorname{sign}(D_X(m)-D_X(m'))(\hat D_X(m)-\hat D_X(m'))/t\right].
$$

跳過真實差距小於重複測量噪聲的配置對。$t$ 取開發集非零差距中位數並設正下限。總成本訓練使用標準化後的 Huber 加 $0.1\mathcal L_{\rm rank}$。局部分數只有整體預測意義，不能當作真實因果貢獻。

### 7.2 命題四：離散配額的精確代理解

每段候選集合為 $\mathcal K_b$。忽略不依賴配置的常數，以前 $b$ 段恰好保留 $s$ 個槽的最小分數為

$$
F_0(0)=0,\quad F_0(s\ne0)=+\infty,\qquad
F_b(s)=\min_{k\in\mathcal K_b,\ k\le s}
[F_{b-1}(s-k)+c_\phi(H_b,k)].
$$

任何可行配置的最後一段都有唯一長度 $k$。固定 $k$ 後，前段若非最佳可直接替換。反向將前段最佳配置與 $k$ 拼接即可達成上式，因此依歸納法得到精確最小代理分數。時間 $O(BM_{\max}|\mathcal K|)$，滾動分數只需 $O(M_{\max})$，回溯另存 $O(BM_{\max})$ 索引。以候選最大公因數縮小表格。不可達狀態直接跳過。

- 固定上限 $M$ 時取 $\min_{s\le M}F_B(s)$，平手取較短。匹配精確 token 的對照只取 $F_B(M)$。
- 最短可接受序列取符合預測門檻的最小可達 $s$。不假設 $F_B(s)$ 對精確槽位單調。若無解則全長旁路。
- 若要固定 CUDA Graph 形狀，僅允許預先設定的容量桶。實際使用長度、padding 長度、容量桶和有效吞吐分別報告。

### 7.3 代理誤差的條件式保證

若對同一文件所有可行配置都有 $|D_X(m)-\hat D_X(m)|\le\delta$，且 $\hat m$ 為固定容量下代理最小解、$m^*$ 為真實最佳解，則

$$
D_X(\hat m)\le\hat D_X(\hat m)+\delta
\le\hat D_X(m^*)+\delta\le D_X(m^*)+2\delta.
$$

這是條件命題。不能把平均 MAE 當成一致誤差。小問題可枚舉所有配置檢查，大問題改報樣本內 oracle regret 與選擇後偏差。

### 7.4 讓品質門檻有統計意義

若要宣稱有校準的壓縮決策，先凍結模型及 DP，對每份獨立校準文件，在預先固定的有限容量清單 $\mathcal B$ 各求一個配置 $\hat m_s$。以同一個評估協議觀測損失，計算

$$
r_i=\max_{s\in\mathcal B\ {\rm feasible}}
[D_i(\hat m_s)-\hat D_i(\hat m_s)].
$$

令 $n$ 為校準文件數，$j=\lceil(n+1)(1-\alpha_{\rm risk})\rceil$。取 $q$ 為第 $j$ 小的 $r_i$，若 $j>n$ 取正無窮；可保守地取 $q_+=\max(0,q)$。部署選滿足 $\hat D_X(\hat m_s)+q_+\le\epsilon$ 的最小 $s$，否則讀原文。

**證明**　校準文件與新文件在相同協議下可交換時，新文件最大殘差的秩由對稱性給出至少 $1-\alpha_{\rm risk}$ 的邊際覆蓋，平手時採保守分位數。最大值同時涵蓋清單中每個決策，故據此再選容量仍有效。全長旁路在相對教師失真上為零。

**界線**　控制的是跨新文件及按相同方式抽樣的問題組，無條件發生「採用壓縮且觀測失真超標」的機率。它不保證已接受壓縮者的條件失敗率、任意單題的正確率、真實未知問題分布的期望或跨域覆蓋。若改用 URTC 權重、KVQuota 或改變讀取協議，須重新校準。報告接受率、旁路率、邊際覆蓋、接受後違規率和分域結果。可參考 [Angelopoulos & Bates 的 conformal prediction 導論](https://arxiv.org/abs/2107.07511)。

### 7.5 從風險門檻到最大可接受壓縮率

主研究採兩條明確分工的曲線。訓練編碼器用第 6 節不截斷的差分損失。對有固定答案候選的風險控制實驗，將第 7.1–7.4 節的 $D_X$ 換成第 4.6 節的 $D_X^{\rm rank}$，重新學習與校準成本頭。自由生成另用 7.1 的失真，禁止把候選保證延伸到整段生成。

對一份文件及容許值 $\epsilon$，定義 $s^*(\epsilon)$ 為真實成本不超標的最短可行長度，允許全長回退。假設所有候選配置的預測誤差均不超過 $\delta$，且全長路徑的相對教師損失為零。以 $\hat D+\delta\le\epsilon$ 篩選得到最短長度 $\hat s$。當 $\epsilon\ge 2\delta$，

$$
\boxed{s^*(\epsilon)\le\hat s\le s^*(\epsilon-2\delta)}.
$$

**證明**　任何通過篩選的分配都真實可行，故不能比真實最短解更短。取在 $\epsilon-2\delta$ 下的真實最短解，其預測值加 $\delta$ 仍不超過 $\epsilon$。DP 對該長度挑出的預測成本只會更小，故也能通過。若該最短解為全長，右側自然成立。取倒數並乘 $N$ 即得壓縮倍率區間。此推論不要求增加 Soft Tokens 必然提升真實品質。

上式指出高壓縮率取決於兩件事：編碼器能否把真實失真曲線壓低，以及成本頭能否縮小預測誤差。當品質曲線很陡時，看似小的預測偏差也可能造成大量額外槽位。校準分位數只提供單側邊際保證，不能冒充這裡的雙側一致 $\delta$。僅在 E4 可窮舉的子問題中驗算雙側區間。

**容量選擇範例**　示例設定 $N=1024$，失真上限為 0.05，校準餘量為 0.012。數字完全為示意。

| 候選槽位 | 預測風險 | 加校準餘量 | 決策 |
|---:|---:|---:|---|
| 32 | 0.160 | 0.172 | 超標 |
| 64 | 0.042 | 0.054 | 超標 |
| 128 | 0.030 | 0.042 | 最短通過，採 8× |
| 256 | 0.032 | 0.044 | 也通過，但更長 |

為了避免用錯門檻，風險上限 $\epsilon$、統計失敗機率 $\alpha_{\rm risk}$ 和 QA 的 pp 容忍值必須分開登記。三者不可相互替代。主線以開發集決定候選容量與門檻後封存，不能用測試結果反向調整。


## 8　16 GB 實作與重現路線

### 8.1 建議專案結構

| 規劃模組 | 責任與輸出 |
|---|---|
| `data/build_pairs.py` | 產生文件、改動、正解與群組切分，保存 tokenizer 版本與有效長度 |
| `teacher/cache.py` | 凍結教師批次產生所需 logits，依文件與讀取 ID 分片 |
| `model/encoder.py` | 產生 slot bank、pooling 特徵與各長度成本 |
| `model/reader.py` | 接 inputs_embeds、position_ids、mask，定位答案 logits |
| `train/distill.py` | point、pair、gold 損失與 checkpoint |
| `analysis/geometry.py` | 差分矩陣、Gram 譜、投影與 margin 診斷 |
| `policy/allocate.py` | DP、校準分位數、旁路與日誌 |
| `bench/eval.py` | 教師、學生、任務指標與 paired bootstrap |
| `bench/runtime.py` | 冷啟、穩態、批次、延遲、顯存、重用實驗 |

### 8.2 可直接翻成程式的資料流

```text
train_step(original, edit, probes, allocation):
    teacher = read_cached_distributions(pair_id, probe_ids)
    for doc in [original, edit]:
        hidden, bank = encode_in_local_chunks(doc)
        memory = gather_ordered_prefixes(bank, allocation)
        output[doc] = frozen_reader(memory, probes, common_prefix)
    point = mean_squared_root_distance(output, teacher)
    change = squared_norm((sqrt(output.edit) - sqrt(output.original))
                          - (sqrt(teacher.edit) - sqrt(teacher.original)))
    loss = answer_cross_entropy + alpha * point + beta * weighted(change)
    backpropagate_to_encoder_only(loss)

compress_once(document, capacity_list, tolerance):
    if short_document(document): return raw(document)
    hidden, bank = encode_in_local_chunks(document)
    costs = cost_head(pool(hidden))
    table, parents = multiple_choice_dp(costs, capacity_list)
    s = shortest_feasible_capacity(table, calibrated_slack, tolerance)
    if no_feasible(s): return raw(document)
    assignment = backtrack(parents, s)
    return gather_ordered_prefixes(bank, assignment)

answer(memory, question):
    return frozen_reader.generate(system, memory, question)
```

### 8.3 GPU 注意事項

- 第一階段用 Hugging Face + PyTorch 做正確性。主模型參數設 `requires_grad_(False)`、eval，學生 forward 仍要保留到 inputs_embeds 的反向圖。只有教師端可用 inference mode。訓練中關閉生成 KV，啟用相容的非重入 activation checkpointing 並實測梯度。
- BF16 主運算，softmax、平方根距離累積、Gram、DP 使用 FP32 或更高。若平方根微分不穩，直接從 log-softmax 計算 $\exp(\log p/2)$。只投影需要的答案行，避免產生全長 × 全詞表 logits。
- 先做 512、1024、2048 的 batch 1 記憶體曲線。配對同時放不下時，在關閉 dropout 或嚴格重放 RNG 下先無梯度取兩邊讀取結果，計算損失對兩邊 logits 的梯度，再各重算一次做向量反向乘積。更新前累積兩邊梯度。小例先與完整反傳核對。
- 若 OOM，順序調整為縮短訓練序列、微批 1、逐段 encoder、減少同時讀取題數、減少 encoder 寬度。量化凍結 backbone 會改變教師基準，獨立立項。模型可載入不代表 16 GB 可完成任意長度反傳。
- 基準 allocator 可先在 CPU 跑，必須計入 GPU 到 CPU 同步。正式路徑按段序逐行 DP，候選長度與預算欄並行，GPU 上回溯與 prefix scan 輸出。先量測 CPU DP 佔比，再決定 Triton 是否值得。
- 先確認 reader 能用 embedding 輸入且生成第一步相符，再接 nano-vLLM。若後端只接受 token IDs，新增第一輪 embedding buffer。後續 decode 仍使用正常 token。CUDA Graph 按有效容量分桶，固定 buffer，遮罩 padding，壓縮與重用均確認不同請求不共用錯誤資料。

### 8.4 成本模型

令段長 $L$、局部寬 $h$、最大槽 $K$。忽略固定層數，局部 self-attention 為 $O(NLh)$，局部線性層 $O(Nh^2)$，slot attention 為 $O(NKh)$，另加輸入與輸出投影、DP、搬移。主模型僅讀 $M+Q$ 個 prefill 位置，其中 $Q$ 是固定指令和問題長度。主模型注意力與 FFN 的理論剩餘比例分別約為 $((M+Q)/(N+Q))^2$ 與 $(M+Q)/(N+Q)$。不得直接換算成整體加速。

**儲存陷阱**　若 $N=8192,d=1024,M=1024$，BF16 Soft Tokens 占 2 MiB，原始 int32 token IDs 只占 32 KiB。Soft 記憶比原始 ID 大 64 倍，但比同長度原始 BF16 embedding 小 8 倍。主張應以縮短主模型輸入、降低 KV 和時間為主，另計磁碟與傳輸。原始 ID 不需永久存完整 embedding。

若文件被問 $R$ 次，計算
$$
T_{\rm soft}(R)=T_{\rm enc}+T_{\rm route}+T_{\rm transfer}+\sum_{i=1}^R T_{\rm reader}^{(i)}.
$$
完整對照需同時給每次重算、原文 prefix KV 重用與 soft prefix KV 重用。兩邊皆重用時都計入首次建置與常駐成本。把同一段 Soft Tokens 送入主模型仍有 prefill 成本，不能當作已生成 KV。

## 9　最小可行研究與資源順序

| 階段 | 規模建議 | 產物與停止規則 |
|---|---|---|
| P0　理論與接線 | 附錄加 32 份短文件 | 所有等式、原始 forward、遮罩、梯度與槽數對齊 |
| P1　教師可辨識性 | 500 個配對，512–1K | 按任務報 full、無 context、錯置 context。教師不能可靠辨別的任務不能作唯一主證據 |
| P2　核心判定 | 2,000 訓練配對、300 開發、500 獨立試驗，4×/8× | 同架構比較 point 與 point+pair。無品質增益時暫停動態配額 |
| P3　完整訓練 | 起始 10k 文件群組，依 pilot 變異與 GPU 小時調整 | 1K–2K 訓練，4K–8K 外推。凍結模型後訓練配額，另留校準集 |
| P4　泛化 | 真實 QA、多跳、長文件與第二模型 | 若僅合成有效，主張限定為結構化記憶或 binding |
| P5　系統 | 4K、8K、16K，在模型及 GPU 可用範圍內 | eager、graph、重用與全路徑比較。先驗證單模組後整合 URTC/KVQuota |

所有規模是建議起點。pilot 與正式測試文件隔離。先量每步秒數與教師資料量，再估算訓練花費。首版只應優先完成 P0–P2。

## 10　完整實驗矩陣

### 10.1 資料切分與測試集

- 合成資料按原始文件群組切分，同一組所有改動、問題和 paraphrase 同側。另保留未見模板、未見實體池、不同數值範圍與多段干擾。以正規化文字及來源 ID 去重。保存 train、dev、calibration、test 清單與隨機種子。
- 自然 QA 選有授權且能取得上下文與答案的 SQuAD 類單跳、HotpotQA 類多跳、LongBench 中可重現的英文 QA 子集。長距檢索用 RULER 類合成任務。實際載入前核對資料授權、split、版本、提示與官方評分腳本。無標籤測試集不做自評。
- 建議正式校準至少 500 個獨立文件群組，正式樣本數按 pilot 成對差值的變異決定。粗估平均差檢測所需獨立群組數 $n\approx(1.96+0.84)^2s_\Delta^2/\Delta_{\min}^2$。例如 $s_\Delta=0.3$、欲分辨 2 個百分點約需 1,764 組，另留無效樣本餘裕。若算力不足，報區間與可分辨差距，不宣稱等效。
- 固定模型版本、tokenizer、system prompt、generation config、temperature、padding 與 truncation 策略。測試問題不參與壓縮。另列 query-aware 上限組，不能和問題未知組混排名。

### 10.2 強基線

| 編號 | 方法 | 控制的問題 |
|---|---|---|
| B0 | Full BF16、無上下文、打亂文件 | 教師能力與上下文依賴 |
| B1 | Head+tail 截斷、等段 pooling + trainable projection | 簡單規則是否足夠 |
| B2 | 相同 encoder，固定均分，單點蒸餾 | 主要對照 |
| B3 | 相同反事實文本都參加單點訓練，不使用差分 | 排除多看到資料的影響 |
| B4 | 相同 encoder + 一般回答 NLL 失真曲線 + 同一 DP | 排除自適應路由本身的收益 |
| B5 | 同成本 head，實體密度、局部 PCA、總能量作特徵 | 幾何資訊是否必要 |
| B6 | 能相容的 ICAE、FlexComp、MANTA、DAST 公開版本 | 外部方法比較，分列原生模型與受控重現 |
| O1 | 已知測試問題或以真實成本枚舉選配置 | 只作診斷 oracle，不列可部署方法 |
| O2 | 完整模型 + 原文 prefix caching | 多次重用的強系統基線 |

不同 backbone、訓練規模或缺少公開權重時標明差異。無法取得原碼時標為受控代理實驗，不能用原論文名稱暗示已完整重現。

### 10.3 八個實驗與必要圖表

| 實驗 | 操作 | 主結果與判讀 |
|---|---|---|
| E1　幾何有效性 | 同一文件多個修改，拆成估計與未見方向。比較 $k_{95}$、能量、局部 PCA | 譜衰減圖、跨改動投影誤差、預測壓縮損失的增量 $R^2$。資料維度小造成的假低秩須揭露 |
| E2　成對目標 | B2、B3、完整方法固定均分。訓練資料、步數、讀取題完全相同 | 4×/8× 成對全對率、無關改動穩定率、真實 QA F1 |
| E3　高倍率極限 | 2×、4×、8×、16×、32×、64×，失敗照列 | 品質對實際槽位的曲線、首個未達標倍率、全長 fallback 比率 |
| E4　配置價值 | 同一 checkpoint 比均分、NLL、本文、oracle。取 4 段每段 3 種長度，枚舉 81 組 | 真實 regret、代理排名、改變兩段的交互項、DP 執行時間 |
| E5　尾端風險 | 變更證據位置、跨段距離、相似實體數、否定和衝突紀錄 | 最差組別、p95 失真、錯綁定樣例與置信間距通過率 |
| E6　門檻校準 | 風險水準 5%/10%，同域與跨域分離，固定候選清單 | 覆蓋率對壓縮接受率、各域有效倍率與違規率 |
| E7　實機成本 | batch 1/4，生成 32/128/512 tokens，文件重用 1/4/16 次 | TTFT、TPOT、端到端、峰值、冷啟與打平點 |
| E8　可轉移性 | 第二個可容納的 1B 級 reader，在其嵌入尺度重訓投影或完整 encoder | 明確分列同權重直接轉移、只重訓 adapter 與完整重訓 |

E4 的交互項可用 $I_{ij}=D(m^{ij})-D(m^i)-D(m^j)+D(m^0)$，其中 $m^0$ 為固定基準，$m^i$ 只縮短第 $i$ 段。交互量大時，先測候選前幾名重排是否有效。若必須重跑主模型才可選配置，計入成本，不能列為單次 encoder 路由。

### 10.4 核心理論的額外反證實驗

- **梯度尺度控制**。比較原成對 loss、單點 loss、放大單點梯度至相近尺度，以及把兩種誤差權重除以其平均值的版本。固定更新步數、優化器、裁剪閾值與資料順序。若增益僅來自調大梯度，不主張差異保留機制。
- **三種風險標籤**。以完全相同的 cost head 與訓練樣本，比較共同上界、直接端點上界、真實首選改變率。記錄飽和比例、校準餘量、接受率和接受後真實錯誤。以達標文件總槽位數決定效益。
- **容量區間稽核**。E4 每份文件在 81 種配置上取得最大絕對誤差。對允許值高於兩倍誤差的案例驗算 7.5，報告無法套用比例、區間寬度及額外槽位。這是診斷，不可用測試文件的最大誤差進行實際路由。
- **端到端配對**。固定同配額得到表示誤差，再讓文件各自路由。若後者退化，按兩側長度差分組，測同總槽位重分配與回退對結果的影響。

### 10.5 對照消融順序

1. **先驗證目標**。固定槽位下，point、point+pair、pair only、point+錯配改動。最後一組只作負對照。
2. **再驗證配置**。固定 encoder 及同一 DP，預測單點失真、差分失真、兩者組合。比較凍結與共同訓練的影響。
3. **再檢驗幾何**。去掉譜特徵，改用同成本的單一能量。若幾何不能增加預測力，保留為離線分析，不放進推論。
4. **最後才做系統延伸**。固定壓縮器，比較 BF16、URTC、KVQuota、URTC+KVQuota，每種再分有無 Soft Compression，構成 $2^3$ 設計。保持 prompt、seed、輸出長度與容量測量一致。分別報各階段失真與聯合結果，不能將三個壓縮倍率直接乘成速度。

## 11　評分、報表與驗收

### 11.1 先定義分母

$$
R_{\rm context}=\frac{\sum_i N_i}{\sum_i M_i},\qquad
R_{\rm full\ input}=\frac{\sum_i(N_i+Q_i)}{\sum_i(M_i+Q_i)}.
$$

旁路令 $M_i=N_i$。額外保護文字、分隔符、額外 soft slots 一律計入。另報 padding 後實際 kernel 長度。不能以平均單筆倍率掩蓋長文件旁路。

- 主品質指標為成對全對率 $\frac1n\sum_i \mathbf1[\hat y_i=y_i\land\hat y'_i=y'_i]$。另報教師本身的成對全對率。單純答案翻轉可能是兩邊都錯，必須同時報正確翻轉。
- 不變性指標同時報兩次輸出一致與兩次均正確。報原本教師答對但壓縮後答錯的條件流失率，以及反向改善數。自由回答用 EM、token F1 與任務官方指標。
- NLL 和 PPL 只在相同答案 token 上計算，PPL 取全部有效答案 token 的平均 NLL 再指數化。禁止把被刪除的 context token 排除後宣稱全文 PPL 改善。
- 報時間時固定輸出長度另加自然停止。至少 10 次暖機、30 次穩態作初測。若列 p99，至少擴到 1,000 個獨立計時請求並報樣本量。以同步的 CUDA events 與 wall clock 分別量 GPU 和端到端。清楚列出 tokenizer、host transfer、encoder、allocator、主模型 prefill、第一個輸出及後續生成。
- 以文件群組做 paired bootstrap 10,000 次，主結果報 95% 區間。至少三個訓練 seeds，分列各 seed 與平均，不把同一文件的多個問題視為獨立。模型與門檻只依 dev 選取，校準集只做最後校準。

### 11.2 預先登記的目標，全部尚待實測

| 推進階段 | 整體有效上下文倍率 | 一般 QA 相較 Full | 成對全對率相較 Full | 系統目標 |
|---|---:|---:|---:|---|
| 可行 | ≥4× | 下降 ≤2 pp | 下降 ≤3 pp | 報出首次與重用成本 |
| 主目標 | ≥8× | 下降 ≤2 pp | 下降 ≤3 pp | 單次端到端 TTFT 優於 Full |
| 挑戰 | ≥16× | 下降 ≤2 pp | 下降 ≤3 pp | 相同品質下優於最強可比壓縮基線 |
| 壓力 | 32×、64× | 不降低評分標準 | 不降低評分標準 | 公布崩潰的任務與長度 |

以相同品質門檻比較最高可行倍率。正式達標要求品質差的單側 95% 信賴下界不低於負容忍值。主比較預先指定 8×、B3/B4 和成對全對率，其餘探索結果個別標示。對低基線準確率的任務另檢查 full 與 no-context 的差距，防止「兩者都猜錯」造成假保真。若沒有倍率達標，報告完整 Pareto 曲線。

### 11.3 可直接填寫的結果表

| 方法 | 有效倍率 | 成對全對 % | 自然 QA F1 | p95 失真 | 旁路 % | 編碼 ms | TTFT ms | 峰值 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 1 | — | — | 0 | — | — | — | — |
| B3 同資料單點 | — | — | — | — | — | — | — | — |
| B4 NLL 配額 | — | — | — | — | — | — | — | — |
| 成對蒸餾均分 | — | — | — | — | — | — | — | — |
| 成對蒸餾與自適應配額 | — | — | — | — | — | — | — | — |

每次請求保存 run ID、模型與 tokenizer revision、資料版本、群組 ID、seed、修改類型、答案、各段長度、原始與實際槽位、預測與觀測失真、是否旁路、原始與壓縮答案、延遲、allocated/reserved peak、失敗狀態。OOM 與超時不可無聲刪除。

## 12　三個最重要的審稿問題

**一、是不是只是多加一個 loss 的 MANTA？**  
必須有相同資料的單點對照、相同配置器的一般 loss 對照與真實跨段 binding 評估。若僅有成對訓練有效，將工作定位為改善壓縮保真的蒸餾方法，不主張新求解器。

**二、幾何定理是否與 Soft Token 數無關？**  
誠實報告秩下界非零的比例。主結果來自可觀測的差分誤差與 margin 條件。若內在維度不能在控制長度、實體數與總能量後改善預測，就刪除「以維度決定壓縮率」的主張。

**三、模型會不會只學會合成模板，而且比完整模型更慢？**  
跨模板、跨域、自然 QA、長度外推與原文 prefix reuse 都是必要對照。若方法只在多次重用時打平，明列打平次數，定位為離線文件記憶。若只有特殊事實有效，縮小結論到關係保持，不宣稱通用壓縮。

## 13　第一個應該做的決策

先固定 4× 和 8×，用同一批已驗算的反事實資料與同一個 Encoder，比較 B3 和成對目標。只有在未見模板的成對全對率提高，而且自然 QA 沒有明顯退化時，才值得訓練配置器。這一步能最快回答整篇最重要的問題：在相同的記憶容量下，保留回答對細節的反應，是否真的比只擬合答案更有效？

## 附錄 A　可獨立執行的數值稽核

以下程式僅依賴 Python 和 NumPy。使用 CPU FP64 合成資料，對照局部 Fisher 度量、成對恆等式、margin 條件、譜尾界與非單調配額 DP。程式不需要模型權重。將區塊存成 `verify.py` 後執行 `python verify.py`。

```python
import itertools
import numpy as np

rng = np.random.default_rng(20261225)
norm = np.linalg.norm

def softmax(x):
    y = np.exp(x - x.max())
    return y / y.sum()

def solve(C, K):
    table = {0: (0., ())}
    for row in C:
        nxt = {}
        for s, (v, path) in table.items():
            for k, c in zip(K, row):
                cand = (v + c, path + (k,))
                nxt[s+k] = min(nxt.get(s+k, (float("inf"), ())), cand)
        table = nxt
    return table

checks = 0
cert = 0
for _ in range(100):
    J = rng.normal(size=(9, 5))
    v = rng.normal(size=5)
    x = rng.normal(size=9)
    p = softmax(x)
    F = np.diag(p) - np.outer(p, p)
    G = J.T @ F @ J / 4
    h = 1e-5
    d = (np.sqrt(softmax(x+h*(J@v))) -
         np.sqrt(softmax(x-h*(J@v)))) / (2*h)
    assert np.isclose(d@d, v@G@v, rtol=1e-7, atol=1e-9)
    a, b = rng.normal(size=(2, 9))
    for strength in (0.01, 0.5, 2.):
        u, w = rng.normal(size=(2, 9))
        t0, t1 = np.sqrt(softmax(a)), np.sqrt(softmax(b))
        s0 = np.sqrt(softmax(a+strength*u))
        s1 = np.sqrt(softmax(b+strength*w))
        e0, e1 = s0-t0, s1-t1
        delta = (s1-s0)-(t1-t0)
        assert np.allclose(e1-e0, delta)
        assert e1@e1 <= 2*(e0@e0+delta@delta)+1e-12
        mu = np.sort(t1)[-1]-np.sort(t1)[-2]
        if norm(e0)+norm(delta) < mu/np.sqrt(2):
            cert += 1
            assert s1.argmax() == t1.argmax()
    A = rng.normal(size=(12, 7))
    U, sv, V = np.linalg.svd(A, full_matrices=False)
    R = (U[:, :3]*sv[:3]) @ V[:3]
    assert np.isclose(norm(A-R)**2, sum(sv[3:]**2))
    K = (2, 4, 8)
    C = rng.random((4, 3))
    dp = solve(C, K)
    ref = {}
    for ix in itertools.product(range(3), repeat=4):
        s = sum(K[i] for i in ix)
        loss = sum(row[i] for row, i in zip(C, ix))
        ref[s] = min(ref.get(s, np.inf), loss)
    assert dp.keys() == ref.keys()
    for s, (loss, path) in dp.items():
        assert sum(path) == s and np.isclose(loss, ref[s])
        checks += 1
print("Fisher=100 pairs=300 certified=%d SVD=100 DP=%d" % (cert, checks))
```

**實際執行結果**　NumPy 2.3.5，固定 seed 20261225，100 次 Fisher 有限差分、300 組配對、100 次 SVD 與 1,200 個可達預算的 DP 對照均通過斷言。300 組中有 96 組滿足充分條件，全部保留原首選。其餘 204 組未被該條件認證，不代表答錯。這些數字只驗算公式與程式，沒有評估訓練後的 LLM。

## 附錄 B　成對認證與最短槽位區間驗算

下列程式是獨立的 CPU 合成測試。第一部分比較成對上界與端點上界，第二部分針對四段、每段三個選項與全長回退，窮舉驗算雙側區間。這裡的擾動是人工生成的有界誤差，不能推論真實模型有相同的誤差尺度。

```python
import numpy as np
from itertools import product
rng = np.random.default_rng(42)
def root(x):
    p = np.exp(x-x.max())
    return np.sqrt(p / p.sum())

certified = 0
for _ in range(2000):
    x = rng.normal(size=(2, 5))
    y = x + rng.choice([.005, .05, .5]) * rng.normal(size=x.shape)
    p, s = [np.stack([root(v) for v in z]) for z in (x,y)]
    e = s-p
    b = rng.choice([0., .25, 1., 4.])
    a = 1+4*b
    c,v = e.mean(0), (e[1]-e[0])/2
    loss = (e*e).sum()/2 + b*((e[1]-e[0])**2).sum()
    assert np.isclose(loss,c@c+a*(v@v))
    mu = np.diff(np.sort(p)[:,-2:],axis=1).ravel()
    u = min(1., 2*(1+1/a)*loss/(mu**2).min())
    direct = min(1., (2*(e*e).sum(1)/mu**2).max())
    flip = int(np.any(p.argmax(1)!=s.argmax(1)))
    assert flip <= direct+1e-12 and direct<=u+1e-12
    certified += int(u<1)
print("pairs=2000 certified=", certified)

K = np.array([2,4,8])
P = list(product(range(3),repeat=4))
slots = np.array([K[list(m)].sum() for m in P]+[64])
for _ in range(500):
    C = rng.random((4,3))
    pred = np.array([C[np.arange(4),list(m)].mean() for m in P]+[0.])
    true = np.clip(pred+rng.uniform(-.04,.04,len(pred)),0,1)
    true[-1]=0.
    delta = abs(true-pred).max()
    eps = rng.uniform(.1,.8)
    lo = slots[true<=eps].min()
    hi = slots[true<=eps-2*delta].min()
    selected = slots[pred+delta<=eps].min()
    assert lo<=selected<=hi
print("budget intervals=500")
```

**執行紀錄**　2,000 組配對與 500 組容量區間均通過斷言。1,095 組滿足成對共同界的充分條件，均未改變教師首選。其餘案例沒有被該條件認證。這些人造資料不代表模型任務的可認證比例。
