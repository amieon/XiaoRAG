# MMLongBench-Doc 116 题：v1 与 v2 两次在线运行结果

最后更新：2026-12-23。

同一套 116 题任务集（`outputs/eval/mmlong-exp-116/tasks.jsonl`，task_set sha256 `0937e1005260a80eef1601f9f5c5b3f5fdb33e15b40a70bfb35f31d5f5a600fa`）上跑了两次完整在线评测：v1（旧解析 + 旧索引 + 仅 BM25），v2（新解析，仅 e08 变化 + 带页码偏移的新索引 + `local_hybrid` 检索 + reviewer 选证/点名打开字段）。两次都真实调用 DeepSeek（`deepseek-flash`，`https://api.deepseek.com/v1`），冻结的对话参数相同。这是 116 题的实验记录，不是最终报告，也不能用前 30 题（v9）结果代替。

## 1 总成绩

| 指标 | v1 | v2（首跑） | v2（并入 3 题重跑） |
|---|---:|---:|---:|
| 题数 | 116 | 116 | 116 |
| run error | 1 | 3 | 0 |
| 确定性判对（det_correct） | 43（37.07%） | 50（43.10%） | 50（43.10%） |
| 语义裁判判对（judge_correct） | 16 | 16 | 16 |
| **通过（det 或 judge）** | **59/116（50.86%）** | **66/116（56.90%）** | **66/116（56.90%）** |
| answer_score_mean | 0.4062 | 0.4702 | 0.4780 |
| human_review_required | 59 | 55 | 57 |
| 可回答题通过 | 36/80（45.00%） | — | 39/80（48.75%） |
| unanswerable 通过 | 23/36 | — | 27/36 |

口径与异常说明：

- v1 唯一 error 是 000370（`chat_model_contract_validation_failed:chat_answer_references_evidence_outside_current_context`）。000370 在 v2 通过，但它属于「v1 异常」而不是真正的答案翻转。
- v2 首跑 3 个 error（000220、000739、000910）均为 `ConnectionResetError: [WinError 10054]`。用 3 题子集 `outputs/eval/mmlong-exp-116-v2-retry/`（task_set sha256 `00c389e3…`）重跑得 0 error，但这 3 题**仍然全错**：000220 拒答措辞（"cannot provide"）不在 `_UNANSWERABLE_MARKERS` 被判 0；000739 日期 list 错、部分分 0.9；000910 拒答（page recall 1.0）。因此合并后总通过数仍是 66，只有 answer_score_mean 0.4702→0.4780、human_review 55→57。
- 3 题重跑结果**没有写回** v2 主文件；以上「并入」数字由分析脚本把 `-v2-retry-score/-retry-judge` 覆盖到主文件后统计得到。

## 2 两次的配置差异

| 维度 | v1 | v2 |
|---|---|---|
| 任务集 | 116 题，sha256 `0937e100…` | 同左 |
| 解析目录 | `var/mmlong-exp-116/parsed` | `var/mmlong-exp-116-v2/parsed`（9 篇里仅 e08 不同） |
| 索引 | `var/mmlong-exp-116/unit-index` | `var/mmlong-exp-116-v2/unit-index`（多 `page_number_offsets`） |
| 检索后端 | `local_bm25`（未传 `--retrieval-backend`） | `local_hybrid`（BM25+dense，RRF `rrf_k=60`，两路权重 1.0） |
| dense 模型 | — | `models\bge-small-zh-v1.5`（512 维，CPU） |
| 页偏移 | 无 | 5 份：e03 −3、e05 −1、e02 +12、e09 −2、e07 0 |
| reviewer 字段 | 无 | `answer_evidence_ids`、`open_evidence_ids` |
| 对话参数 | `max_replan_rounds=1`、`max_refill_rounds=2`、`max_top_k=20`、`max_candidate_k=50`、上下文 20000 字符、`evidence_view_chars=20000`、`max_model_calls=12`、`max_model_tokens=400000`、planner 2400 / reviewer 16384 / answer 8192、`concise_answers=true`、`direct_plan=true` | 同左 |

## 3 分型结果

### 3.1 按答案类型（通过/总数）

| 类型 | v1 | v2（并入重跑） |
|---|---|---|
| integer | 15/35 | 18/35 |
| list | 9/14 | 8/14 |
| number | 5/12 | 4/12 |
| text | 7/19 | 9/19 |
| unanswerable | 23/36 | 27/36 |

### 3.2 按证据来源标签（一题可多标签；39 题上游无标签）

| 标签 | v1 | v2 |
|---|---|---|
| TXT（Pure-text） | 15/23 | 15/23 |
| LAY（Generalized-text） | 2/7 | 4/7 |
| CHA（Chart） | 2/12 | 2/12 |
| TAB（Table） | 13/24 | 13/24 |
| FIG（Figure） | 8/25 | 9/25 |

### 3.3 按页型

| 页型 | v1 | v2 |
|---|---|---|
| SIN（单页） | 23/44 | 27/44 |
| MUL（跨页） | 13/35 | 12/35 |
| UNA（unanswerable） | 23/36 | 27/36 |
| evidence_pages_missing | 0/1 | 0/1 |

## 4 页级指标（top-10，基于 runs.jsonl 的 retrieved）

| 指标 | v1 | v2 |
|---|---|---|
| page recall @10 | 97/125 = 0.776 | 103/125 = 0.824 |
| 页组完整 @10 | 59/79 = 0.747 | 62/79 = 0.785 |
| 分布（全中/部分/全漏） | 59 / 8 / 12 | 62 / 8 / 9 |

K 曲线（同一口径，用 retrieved 截断后自算）：

| K | v1 recall | v1 complete | v2 recall | v2 complete |
|---:|---:|---:|---:|---:|
| 5 | 0.664 | 0.582 | 0.704 | 0.646 |
| 10 | 0.776 | 0.747 | 0.824 | 0.785 |
| 15 | 0.832 | 0.772 | 0.864 | 0.823 |
| 20 | 0.864 | 0.810 | 0.904 | 0.873 |

v2 在 K=20 时平均命中不同页数 9.1；命中页占全部召回页比例 v1 0.138 → v2 0.154。

## 5 题级翻转

- 新通过 14 题：000370、000384、000388、000395、000398、000446、000448、000510、000515、000729、000735、000904、000906、000908（其中 000370 是 v1 报错题）。
- 新失败 7 题：000228、000369、000376、000397、000451、000522、000907。
- 页级召回提升 9 题：000218、000223、000378、000390、000391、000412、000423、000524、000907。
- 页级召回下降 5 题：000221、000364、000451、000731、000736。

## 6 新功能触发情况（v2）

在 113 个有 `task_contexts` 的 turn 中：

- reviewer 输出 `answer_evidence_ids`：62 个 turn；
- reviewer 输出 `open_evidence_ids`：17 个 turn；
- 最终上下文中出现 `retrieval.mode="opened"` 的证据：只有 2 题（000412、000445），共 2 条。

原因：17 次点名里 12 次发生在最后一轮（`max_replan_rounds=1` 之后没有下一轮可执行）、3 次发生在 terminal `ready`、2 次成功注入。**「点名打开图块正文」在本次运行里基本没有被验证到**。retry 3 题另计：2 turn 有 `answer_evidence_ids`、1 turn 有 `open_evidence_ids`、opened 0。

## 7 失败归因（v2 未通过 50 题）

初版（12-19 分析）与 12-23 复核修订后：

| 类别 | 数量 | 题号 |
|---|---:|---|
| 解析 / 图内 OCR / 表格结构 / 图清单 | 13 | A1 8：000412、000413、000526、000527、000530、000732、000736、000738；A2 2：000416、000418；复核新增 3：000378、000396、000422 |
| 视觉语义理解 | 7 | 000389、000390、000393、000423、000452、000730、000910 |
| 检索 / 上下文 | 9 | 原 C 7：000385、000451、000507、000511、000517、000519、000522；复核新增 2：000225、000227 |
| 模型或口径 / 金标 | 12 | 该答却拒答 5：000221、000380、000397、000450、000907；金标/语义 2：000229、000734；取错值 3：000373、000391、000739；口径/范围 000514；金标口径歧义 000219 |
| unanswerable 未通过 | 9 | 拒答标记缺词 3：000220、000226、000369；前提/实体不符仍作答 6：000224、000228、000374、000376、000400、000447 |

### 7.1 复核撤销的标签：「计数算术错 7 题」

原归类把这 7 题记为「计数算术错」（000219、000225、000227、000378、000396、000422、000514）。12-23 逐题回查最终上下文、解析文本和索引后撤销，**没有一道是模型算错**：

| 题 | 金标 | 模型答 | 上下文/索引里实际有什么 | 结论 |
|---|---|---|---|---|
| 000219 | 4087 | 1038 | p6 表 41/32/27% + 「sample of 6,010 adults」「65+ (n=1,526)」 | 1038 = 68%×1,526；4087 = 68%×6,010，两次乘法都对，差在基数口径 → 金标歧义 |
| 000225 | 1251 | 「82%（未给绝对人数）」 | p4/5 表 OCR 列错位（88/84/79/71/111、6/8/8/7/82、94 92 87 散行）；金标页 p16 只检索到 82 字脚注，997 字附录表未进上下文 | 1251 = 1,526×82% → 表格结构 + 检索 |
| 000227 | 301 | 56 | p18/p20 附录表均不在上下文（仅 82 字脚注占 rank 1、2）；上下文里的 87 来自另一张错位表、31 来自 p10 表 | 301 = 537×(87%−31%)，模型算成 87−31=56（百分点差）→ 检索 |
| 000378 | 6 | 5 | asset inventory 全文只有 5 个 `chart`（p2×3、p3×1、p13×1），金标页 p4 解析为 1 张 `table` | 模型数的正是清单里的 5 → 解析（第 6 张图丢了/被当成表） |
| 000396 | [23,21] | [22,14] | p13 平铺列表「Strengths」到「Weaknesses」之间正好 22 项、其后 14 项；p14 有续页但无列标签且条目重复交错 | 22/14 是它看到的条数 → 表格列/续页结构 |
| 000422 | 20 | 18 | 幻灯片表格块 1 表头 4 列、值 5 格；块 2 表头 5 列、值 4 格；另有 5 条空文本证据占位 | 18 是错位表能数出的数 → 表格结构 |
| 000514 | 12 | 24 | p8 的 TX01–TX24 全列 + p9「Greater San Antonio: 13–14 / Greater Houston: 15–18 / Greater Dallas–Fort Worth: 19–24」都在上下文 | 12 = 2+4+6，模型数了全部 24 个德州市场 → 唯一算模型理解/口径 |

### 7.2 复核时发现的系统性现象（未修）

- **附录页脚注单元抢占 top-k**：e05 的每页附录页都挂一条 82 字脚注单元（内容就是 "Pew Research Center's Internet Project July 18–September 30, 2013 tracking survey."）。当问句原样包含调查全名时，BM25/向量都精确命中该脚注，把真正的附录表挤出 top-k——000225 的 top 命中里有 9 条这种脚注、000227 有 7 条（000227 最终上下文只有 8,082 字符，大半是脚注和无关页）。全量 116 题最终上下文的 4,338 条证据里，`tracking survey / PEW RESEARCH CENTER / Source: / Note` 这类样板脚注共 171 条。
- **`<fcel>` 平铺表在列数不齐时错位**：这类表没有转为对齐的 row/cell（`record_type=table_row`），而是整块文本；表头列数与值格数不等时（000225 的 p4/5、000422 的幻灯片页）模型只能按错位文本计数。

## 8 离线侧改动（v1 → v2）

- 解析：9 篇里仅 **e08** 变化（VLM 循环截断，commit `1f8cb3d` 接入主链后重跑）：字符数 54,854 → 20,150；最长块 19,991 → 1,552；>2000 字符块 3 → 0；页数与块数不变（23 页 / 168 块）。
- 索引（`var/mmlong-exp-116-v2/unit-index`）：unit_count 971→968、asset_unit_count 862→859、search_record_count 2121→2118；parent 369、table_row 820、asset_file 1872、searchable_asset 330 不变；embedding 仍是 `models\bge-small-zh-v1.5`（512 维），BM25 分词器 `unicode-cjk-bigram-v2`。
- 新增 `page-number-offsets.json`，页码偏移写入索引清单；`build_retrieval_index.py --page-offsets`。
- 在线三项改动（commit `69cdf5c`、`63cd0ca`）：页码提示同时匹配物理页/印刷页；`answer_evidence_ids` 过滤回答器证据视图；`open_evidence_ids` 点名注入图块正文。

## 9 命令

v2 离线（脚本 `var\exp116\run-offline-v2.ps1`，2026-12-19 16:22→16:47，约 25 分钟）：

```powershell
& .venv-ocr\Scripts\python.exe scripts\offline\run_parser.py --input datasets\MMLongBench-Doc\data\documents\<pdf> --output var\mmlong-exp-116-v2\parsed\documents\eXX --config config\parser.json
& .venv\Scripts\python.exe scripts\offline\classify_headings.py --input var\mmlong-exp-116-v2\parsed --mode native --output var\mmlong-exp-116-v2\headings.jsonl
& .venv\Scripts\python.exe scripts\offline\build_chunks_batch.py --input var\mmlong-exp-116-v2\parsed --output-root var\mmlong-exp-116-v2\chunks --structure-strategy chapter_tree --mode hybrid --predictions var\mmlong-exp-116-v2\headings.jsonl
& .venv\Scripts\python.exe scripts\offline\export_retrieval_units.py --input var\mmlong-exp-116-v2\chunks --security config\security.json --producer chapter_tree --output var\mmlong-exp-116-v2\retrieval --asset-inventory --model models\bge-small-zh-v1.5
& .venv\Scripts\python.exe scripts\offline\page_number_offsets.py --parsed-dir var\mmlong-exp-116-v2\parsed\documents --output var\mmlong-exp-116-v2\page-offsets.json
& .venv\Scripts\python.exe scripts\offline\build_retrieval_index.py --export var\mmlong-exp-116-v2\retrieval\merged --output var\mmlong-exp-116-v2\unit-index --page-offsets var\mmlong-exp-116-v2\page-offsets.json
```

v2 在线（用户本机执行，输出目录均为新空目录）：

```powershell
& .venv\Scripts\python.exe scripts\eval\run_xiaorag.py --tasks outputs\eval\mmlong-exp-116\tasks.jsonl --task-manifest outputs\eval\mmlong-exp-116\manifest.json --index var\mmlong-exp-116-v2\unit-index --output-dir outputs\eval\mmlong-exp-116-v2-run --principal group:engineering --accept-quality unknown --direct-plan --base-url https://api.deepseek.com/v1 --model deepseek-flash --retrieval-backend local_hybrid --max-replan-rounds 1 --max-refill-rounds 2 --max-top-k 20 --max-candidate-k 50 --max-context-budget-chars 20000 --evidence-view-chars 20000 --max-model-tokens 400000 --max-model-calls 12 --max-search-calls 24 --planner-max-tokens 2400 --reviewer-max-tokens 16384 --answer-max-tokens 8192 --concise-answers
& .venv\Scripts\python.exe scripts\eval\judge_answers.py --tasks outputs\eval\mmlong-exp-116\tasks.jsonl --task-manifest outputs\eval\mmlong-exp-116\manifest.json --runs outputs\eval\mmlong-exp-116-v2-run\runs.jsonl --output-dir outputs\eval\mmlong-exp-116-v2-judge --base-url https://api.deepseek.com/v1 --model deepseek-flash --judge-max-tokens 8192
& .venv\Scripts\python.exe scripts\eval\score_run.py --tasks outputs\eval\mmlong-exp-116\tasks.jsonl --task-manifest outputs\eval\mmlong-exp-116\manifest.json --runs outputs\eval\mmlong-exp-116-v2-run\runs.jsonl --output-dir outputs\eval\mmlong-exp-116-v2-score --top-k 10
```

v1 在线见 `var\exp116\run-exp116.ps1`：与 v2 参数逐字相同，只是 `--index var\mmlong-exp-116\unit-index`、没有 `--retrieval-backend`（记录为 `local_bm25`），输出 `outputs\eval\mmlong-exp-116-v1-{run,judge,score}`。3 题重跑把 `--tasks/--task-manifest` 换成 `outputs\eval\mmlong-exp-116-v2-retry\{tasks.jsonl,manifest.json}`，输出 `-v2-retry-{run,judge,score}`。

## 10 产物路径

| 内容 | 路径 |
|---|---|
| v1 runs / judge / score | `outputs/eval/mmlong-exp-116-v1-run`、`-v1-judge`、`-v1-score` |
| v2 runs / judge / score（含 3 个 error） | `outputs/eval/mmlong-exp-116-v2-run`、`-v2-judge`、`-v2-score` |
| v2 3 题子集与重跑 | `outputs/eval/mmlong-exp-116-v2-retry`、`-v2-retry-run`、`-v2-retry-judge`、`-v2-retry-score` |
| v1 离线产物 | `var/mmlong-exp-116/{parsed,headings.jsonl,chunks,retrieval,unit-index}` |
| v2 离线产物 | `var/mmlong-exp-116-v2/{parsed,headings.jsonl,chunks,retrieval,page-offsets.json,unit-index}` |

## 11 已知未做 / 下一步

- 3 题重跑结果未写回 v2 主 score 文件，只在我的分析脚本里合并。
- 拒答标记加权（把 `cannot provide` / `cannot be determined` / `does not mention` 加进 `_UNANSWERABLE_MARKERS`）预计可免费把 66→69，**尚未批准执行**；`does not state` 不能加（会误伤 000374）。
- `open_evidence_ids` 在最后一轮不生效（`max_replan_rounds=1`）未修。
- 7.2 的脚注单元抢位、`<fcel>` 平铺表列错位只在归因里记录，尚未改代码。
- 索引 embedding 仍是中文模型 `bge-small-zh-v1.5` 跑英文文档；`models/bge-reranker-v2-m3` 已在本地但未接入评测入口。
