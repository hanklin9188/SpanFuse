# SpanFuse — Text Span Fusion for Context Compression

<sub>Formerly PairPrompt</sub>

**Which parts of a document should a model read verbatim when context is limited?** SpanFuse gives a frozen language model a small set of learned summaries and a passage selected for the question. The summaries provide context across the document. The passage preserves names, numbers and facts that may change under edits.

Llama 3.2-3B · RTX 4080 SUPER 16 GB · Frozen reader · 8,192 → 1,024 document slots

![Summaries and question-relevant text share a document budget. The lower panel illustrates how V5 handles scattered evidence and redundant summaries.](figures/main.svg)

[Edit in draw.io](https://app.diagrams.net/#Uhttps%3A%2F%2Fraw.githubusercontent.com%2Fhanklin9188%2FSpanFuse%2Fmain%2Ffigures%2Fmain.drawio) · [Vector PDF](figures/main.pdf) · [LaTeX figures](figures/latex/) · [V4 results](evidence/v4/) · [V5 theory and experiments](docs/v5.md)

The upper panel shows V4 Direct. The lower panel illustrates the V5 hypothesis. The blocks show how the budget is divided and are schematic. All measurements below come from V4.

## One budget for summaries and source text

Direct splits 8,192 tokens into 64 segments. It computes only the first trained summary query for each segment, leaving 960 positions for source text. A sliding window scores distinct question tokens, giving more weight to those that occur less often in the document. Each matching token type counts once.

$$
64\ \text{summaries}+960\ \text{original tokens}=1{,}024\ \text{slots}
$$

This gives **8× compression of document positions**. System instructions and the question use additional slots. Short documents use per-segment rounding. The encoder still reads the entire document, and timing includes both encoding and passage selection.

## How fast is a batch of four independent documents?

![End-to-end throughput and time to first token for four independently encoded documents](figures/v4-speed.png)

Each request has its own document encoding and generates 128 tokens. Against full input, Direct delivers **2.48× throughput**, cuts time to first token by **86.6%**, and reduces peak allocated memory by **43.6%**. The V4 control with an even budget split is slightly faster on this workload.

| Method | tok/s | TTFT (ms) | Time per output token (ms) | Peak allocated (GiB) |
|---|---:|---:|---:|---:|
| Full document | 74.48 | 2,943 | 30.93 | 12.02 |
| V3 | 174.44 | 395 | 19.92 | 6.78 |
| Raw (source text only) | 176.35 | 382 | 19.85 | 6.82 |
| V4 (even split) | **188.32** | 398 | **18.22** | 6.78 |
| Direct | 185.09 | 395 | 18.67 | 6.78 |

## Are learned summaries worth the slots they take from source text?

![Question answering with full documents, source text alone, mean pooling, cross-entropy training and paired training](figures/v4-quality.png)

Direct improves F1 over V3 by **23.09 points on SQuAD** and **22.06 points on HotpotQA**. Raw spends the same budget entirely on source text. Mean pooling and cross-entropy training (CE) change how the summaries are produced while keeping passage selection fixed.

![Direct minus each control in F1 points, with paired percentile intervals](figures/v4-deltas.png)

- **SQuAD, 128 questions.** Direct gains 6.74 points over Raw, with a paired 95% interval of [1.11, 12.64]. It still trails the full document by 12.48 points.
- **HotpotQA, 64 questions.** Direct scores 49.84 versus 44.40 for the full document. The difference interval of [−7.07, 17.41] leaves the ranking uncertain.
- **Training objective.** Direct beats mean pooling on both tasks. The intervals for the differences against CE include or touch zero, so the independent contribution of paired training remains uncertain.

| 48 cases per task | Full | V3 | Blind | Raw | Direct |
|---|---:|---:|---:|---:|---:|
| Archive digit retrieval | 100% | 60.42% | 0% | 100% | **100%** |
| RULER digit retrieval | 100% | 100% | 12.5% | 100% | **100%** |
| Edits (both answers exactly correct) | 22.92% | 12.50% | 0% | 12.50% | **12.50%** |

Raw also gets both retrieval tasks entirely right. This points to the value of question-aware passage selection. Direct answers both the original and the edited question correctly in just 6/48 pairs. Recovering numbers alone does not establish that the reader can follow changes to facts.

## When does Direct slow down?

![Repeated text at batch size 1 and a shared document at batch size 4](figures/v4-repeat.png)

On repeated text at batch size 1, Direct reaches 49.46 tok/s versus 62.24 for V3. At batch size 4 with a shared document, Direct reaches 201.51 tok/s. Shared encoding and independent requests are separate workloads. Their throughput figures are not interchangeable.

## V5 experiment · What if the evidence is in two places?

V5 preserves every question token type matched by Direct. It allows two passages only when they expand that set. When the selected text covers a whole segment, V5 trades its summary slot for an adjacent token. Separate ablations test whether each change improves Edits while preserving speed. [Derivation, failure modes and evaluation](docs/v5.md)

## Reproduce the experiments

Prepare the V3 data and encoder using the [setup instructions](docs/v4.md), then run `./v5.sh full`. With [KVQuota](https://github.com/hanklin9188/KVQuota) in a sibling directory, run `./both-v5.sh full` from KVQuota to evaluate both projects and generate a combined report. Use `./v4.sh full` for the historical V4 experiments.

V4 reports medians of 5 timed runs after 2 warmups. Peak memory is the maximum PyTorch allocation. All controls use the same model and local evaluation framework. These comparisons do not cover official implementations from other papers.

[Protocol](docs/v4.md) · [Speed](evidence/v4/speed.csv) · [Quality](evidence/v4/quality.csv) · [Paired differences](evidence/v4/paired.csv) · [All acceptance checks](evidence/v4/checks.csv) · [Earlier tangent-space ablation](V3.md) · [History](HISTORY.md)
