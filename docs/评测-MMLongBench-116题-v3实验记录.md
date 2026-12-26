# MMLongBench-Doc 116 题：v3 实验记录与口径说明

最后更新：2026-12-26。

> **一句话定位**：v3 是第一次把「bge-m3 混合检索 + Vision Final Open 整页看图 + 视觉证据级联 B + MAGE-Lite 邻页扩展 + 答案上下文整页交付（`conservative_append`）」合并跑通的前 116 题完整在线版本；它相对 v2 提升了总分与跨页表现，但事后核实其回答器 prompt 存在**金标类型泄漏**与**强制脏拒答前缀**，因此 v3 分数只能作为**带局限的历史口径**记录，论文主对比表应使用后续干净口径版本（v4+）。本文记录它到底做了什么、跑出来什么、哪些地方不能照搬。

## 1 版本坐标与产物位置

- **运行时间**：2026-12-25 晚完成主跑（`run-manifest.json` 最后写入 19:49）。
- **代码快照**：`947614f`（MAGE-Lite / SLIDERS-Lite 接入，2026-12-25 16:03）+ 当时尚未提交的 `db97b51` **部分**内容。已在的部分：「答案上下文整页交付（`answer_context_delivery`）」（v3 有 113/116 个 turn 带 `answer_context_page_delivery` trace）与「DeepSeek 关思考重试 / HTTP 传输重试」（`000422`、`000910` 有 `answer_retry_count=1`）。**未在**的部分：`db97b51` 后半段的 `answer_view_evidence_ids`（`chat.py` 写入 + `runner.py` 读取）——v3 的 116 个 turn 一个都没有该字段，包括那 2 个重试 turn，而 `db97b51` 的重试路径是会写它的。因此快照精确落在「重试已写、视图 ID 字段未写」之间。`43b7b49`（金标泄漏修复、partial 前缀删除、`answer_view_filter_mode`）、`309e81c`（视图紧凑化）、`7d0b8ee`（prompt 精简）、`356cd01`（门控/逗号修复）均未包含。
- **任务集**：`outputs/eval/mmlong-exp-116/tasks.jsonl`，116 题 / 9 篇文档，`task_set_sha256 = 0937e1005260a80eef1601f9f5c5b3f5fdb33e15b40a70bfb35f31d5f5a600fa`（与 v1/v2 完全相同）。其中 SIN 44、MUL 36、UNA 36（UNA 占 31.0%，高于官方全集 223/1082 ≈ 20.6%）。
- **模型**：主流程回答/审稿模型 `deepseek-flash`（`https://api.deepseek.com/v1`，`timeout=180`）；事后官方口径评分也使用 `deepseek-flash` 做答案抽取器（非官方默认 GPT-4o）。
- **模型用量**：主跑 116 题合计 `used_tokens = 6,169,327`、`used_calls = 306` 次模型调用（`turns` 的 `model_usage` 求和；不含事后补跑的官方抽取器调用）。
- **产物目录**：
  - 主跑与轮次轨迹：`outputs/eval/mmlong-v3-full116-run-v1/`（`runs.jsonl`、`turns/*.json`、`run-manifest.json`，116/116 完成，`error_count = 0`）；
  - 本地规则分与裁判：`mmlong-v3-full116-score-v1/`、`mmlong-v3-full116-judge-v1/`；
  - 官方抽取与规则分：`mmlong-v3-official-ext-flash-v1/`（`extracted.jsonl`、`official_scores.jsonl`、`official_summary.json`）。

## 2 v3 到底做了什么（相对 v2）

v2 配置与结果详见 `docs/评测-MMLongBench-116题-v1与v2结果.md`。v3 在同一任务集上叠加了以下模块（开关均来自 `run-manifest.json` 的 `frozen` 字段核实）：

1. **混合检索换成 bge-m3**：向量模型由 v2 的 `models/bge-small-zh-v1.5` 改为 **`models/bge-m3`**，索引换为 `var/mmlong-exp-116-bgem3/unit-index`（`index_id = sha256:8ccfb5…`），后端仍为 `local_hybrid`（BM25 + dense RRF，两路权重 1.0，`rrf_k=60`），不启用 Cross-Encoder 重排器（`reranker_model=null`），`boilerplate_demotion=false`。
2. **首计划确定性直检（`--direct-plan`）**：首计划不调 planner LLM，直接按问题建单组语义检索，省规划调用、降低首搜随机性。
3. **Vision Final Open（`vision_final_open=true`）**：把 Final Open 阶段的整页图与局部裁块直接交给带图片输入的 DeepSeek 回答器（`vision_max_crops=4`、`vision_max_pages=2`，页图来自 `var/mmlong-exp-116-v2/parsed/documents`）。
4. **视觉证据级联 B 模式（`vision_cascade_mode=b`）**：计数/枚举类问题先做分批单图 bbox 观察与程序合并（`max_images=10`、`max_calls=24`、`max_verifier_calls=2`、`max_tokens=1600`）；采用保守接管策略 `--vision-cascade-unresolved keep_original`（只认完整且引用合法的 `answered` 才跳过原回答器，`partial`/失败一律回退原审稿 + 看图终答，不重复跑第二次级联）。
5. **MAGE-Lite 邻页扩展（`--neighbor-expansion auto`）**：预算内按门控补入同页缺失节点或前后 1 页邻居（最多 2 锚点、4 条新增证据、2 个新页面，从低分尾部置换，不膨胀证据条数预算）。
6. **答案上下文页面交付（`answer-context-page-delivery conservative_append`）**：在 Final Open 图片之外，按门槛只增不减地补入候选证据整页图供模型核对原文（`conservative` 为替换，`conservative_append` 为只增不减）。
7. **SLIDERS-Lite 显式关闭（`evidence_synthesis=off`）**：`947614f` 引入了结构化证据表 + 保守计算，但在 fresh7 小批测试中出现误接管/负收益，因此 v3 全量将其关闭，仅保留代码作后续消融的负面对照（该实验记录见 `docs/MMLongBench-Doc官方评测与同行水平对比.md` 与 lite20/fresh7 相关目录）。
8. **预算与重试调整**：单轮模型调用上限 `max_model_calls` 由 v2 的 12 提高到 **24**（`max_model_tokens` 400,000 → 300,000，`max_search_calls=24`，`evidence_view_chars=20,000`）；引入长度截断（`finish_reason=length`）空正文时关思考保视图重试、HTTP 瞬时错误有界重试。

## 3 跑出来的成绩

### 3.1 本地旧口径（`score_run.py` + 本地 judge）

| 指标 | v2（并入 3 题重跑） | v3 |
|---|---:|---:|
| run error | 0（首跑 3 个断连已补） | 0 |
| 本地 det 判对 | 50/116（43.10%） | 50/116（43.10%） |
| 本地 merged 通过率（det 或 judge） | 66/116（56.90%） | **67/116（57.76%）** |
| 本地 SIN / MUL merged | 27/44、12/36 | 29/44、16/36（跨页 +4 题） |
| 本地 UNA merged（关键词判拒答） | 27/36 | 22/36（关键词漏判英文拒答所致，非真拒答变少） |

### 3.2 官方规则分口径（官方抽取提示词 + 官方 `eval_score.py`，`deepseek-flash` 抽取）

> 这是用 `scripts/eval/score_official_mmlong.py` 事后对 v2/v3 已落盘的预测文本补跑的官方规则分（`extractor_is_official_default_gpt4o=false`）。v2 目录为 `outputs/eval/mmlong-v2-merged-official-ext-flash-v1`（并入重跑版本），v3 目录为 `mmlong-v3-official-ext-flash-v1`。

| 指标 | v2（flash 抽取） | v3（flash 抽取） | 说明 |
|---|---:|---:|---|
| overall Acc（含 ANLS 部分分） | 55.55% | **57.24%** | v3 更高 |
| overall F1（官方 P/R/F1 公式） | **49.91%** | 48.21% | v3 略降，原因见下 |
| 严格满分率（score==1.0） | 52.59%（61/116） | **54.31%**（63/116） | 配对翻转 v3 净胜 +2 题（11 转对、9 转错） |
| SIN 准确率 | **50.99%** | 48.64% | |
| MUL 准确率 | 33.33% | **41.67%** | 跨页明显提升，已与原论文 GPT-4o 全量 MUL（41.5%）同档 |
| UNA 准确率 | 83.33%（30/36） | 83.33%（30/36） | **含泄漏与抽取器水分，见 §4** |
| 可回答题 Recall / Precision 分量 | 43.04% / 59.37% | **45.50%** / 51.27% | v3 可回答题误拒从 28 次降到 15 次（多答 13 题），多答中一部分答错拉低 Precision，调和后 F1 略降 |

### 3.3 检索与上下文过程指标（任务书相关）

> 因 v3 的 `runs.jsonl` 中 `context_evidence` 字段记录失真（见 §4 第 3 条），以下真实上下文指标均由离线审计脚本读取 `turns/*.json` 重建回答器视图得出。
>
> **两条口径警告（2026-12-26 复核）**：
> 1. 下面的「Top-10 页召回」取自 `runs.jsonl.retrieved`，而 v3 的 `retrieved` 只保留**最后一次**检索（`observe_final_hits` 每次先清空 `observations`；该行为由 `92b1f2d` 引入，v3 快照已有，2026-12-26 已修复为只覆盖本次检索段、保留此前各次检索）。为避免把三个不同集合混为一谈，v3 离线复核的三组数字分别是：
>    - **上下文证据页并集（`task_contexts` 全部证据页，含邻页/父表扩展与 open 注入页）**：v3 为 **116/125 = 92.8%**、金标页全齐 **71/79 = 89.9%**；v2 同口径为 **116/121 = 95.9%**、**72/77 = 93.5%**。它说明 v3 的**最终上下文页覆盖**低于 v2，但不能当成“纯检索 Top-10 召回”（其中混入了程序扩展页，遵循邻页证据不参与检索覆盖计数的原则不应混称）。典型现象：`000221` 在 v2 的 `retrieved` 有 44 行 / 22 单元，v3 因只记最后一轮检索只剩 11 行 / 10 单元。
>    - **纯多轮检索并集（各次 `_search` 最终返回命中合并、各轮 rank ≤ 10 计入，不含扩展注入页）**：v3 离线纯检索回放 micro **86.40%**、宏平均 Recall@10 **85.93%**、完整页组 **64/79（81.0%）**。修复后的 `runner.py` 新跑批写出的 `retrieved` 属于这一口径，跨版本对比时必须用同口径重算基线，不能直接跟旧 `runs.jsonl` 的最后一次检索值比。
>    - **首轮单次检索 Top-10（与常规单次 Recall@10 最可比）**：v3 离线回放 micro **82.40%**、完整召回 **61/79**。
> 2. 「真实 Context」三个数字（85.25% / 61/79 / 37/61，视图平均 13.94 条）绑定 v3 当时的视图构造。HEAD 的 `var/mmlong-official-audit/offline_context_audit.py` 用 `309e81c` 之后的紧凑视图重建，复现不出（strict 50/61 = 81.97%、金标页全齐 58/79、全齐答对 36/58 = 62.1%、视图平均 9.62 条）。引用时请注明快照，不要当成可复现口径。

- **Top-10 页召回**：微平均 105/125 = **84.00%**，任务书式宏平均 Recall@10 = **83.40%**（目标 ≥90%，未达）；Top-10 完整必要金标页组召回 61/79 = **77.22%**（可评页任务 79 题；目标 ≥85%，未达）。
- **真实 Context 必要证据组保留率（`strict` 视图过滤）**：52/61 = **85.25%**（任务书目标 ≥95%，**未达**；v2 为 93.44%）。主因是 reviewer 判 `ready` 后代码用 `only_ids` 硬过滤掉未点名证据（如 `000385` 视图原有 58 条、reviewer 只点名 1 条）。
- **真实 Context 金标页全齐**：61/79（77.2%）；在金标页全齐的 61 题中，本地 merged 语义判对为 **37/61 = 60.7%**（其余 24 题属跨页绑定、表格列错位或图内读数错误）。

## 4 必须知道的局限与口径声明（写论文前必读）

1. **金标 `answer_spec.type` 泄漏进 system prompt（影响最大）**
   - v3 开了 `--concise-answers`，当时 `_answer_output_instruction` 按 `task["answer_spec"]["type"]` 拼不同指令：36 道金标 `unanswerable` 题的 system prompt 多出专属句（`证据不足时明确说明无法回答，不猜测答案。`），模型可据此 100% 反推哪题金标不可回答，其余题也能反推金标格式类型（integer/list/text/number）。
   - 因此 **v3 的 UNA 83.33%、overall Acc 57.24%、overall F1 48.21% 均属于“含泄漏历史口径”**，不能直接写进毕设作为无泄漏对比成绩。该问题在 commit `43b7b49` 修复并加了“6 种金标类型产出逐字相同 prompt”的回归测试。
2. **`partial` 强制“证据不足，无法确定”开头再罗列取值**
   - 旧指令要求 `partial` 以该前缀开头并随后写出证据中的取值/名单。实测 v3 有 **34 题**（22 UNA + 12 可回答）以该前缀开头并附数字：
     - 在 80 道可回答题上的 15 次官方 `Not answerable` 误拒中，**12 次是被这句强制前缀骗成拒答的**；
     - 官方判对的 30 个 UNA 中，**22 个来自 `partial` 强制前缀**，其中部分后面附了数字/名单被 DeepSeek 抽取器宽判洗白（如 `000906` 给了电话、`000220` 给了 68% 与人数、`000400` 给了 4 个人名）。若扣除 `000906`/`000220` 两处明显水分，v3 更诚实的 UNA 约为 **28/36（77.8%）**，但仍未剥离泄漏影响，只能作敏感性说明。
3. **`runs.jsonl` 的 `context_evidence` 字段不可直接当上下文指标用**
   - v3 的 `runner.py` 把 `result["evidence_ids"]`（正文引用 ID 集合）当成上下文证据写入 `context_evidence`，导致平均仅约 2.68 条（真实视图平均 13.94 条）。后续已修复为写入纯观测字段 `answer_view_evidence_ids`（commit `db97b51`）；分析 v3 时请用 `turns/*.json` 重建（参考 `var/mmlong-official-audit/offline_context_audit.py`）。
   - 实测 115/116 题的 `context_evidence` ID 数**少于** `result["evidence_ids"]`（当时 runner 还会丢弃上下文里找不到的行），所以它既不是引用集合也不是视图集合。
4. **状态门控/引用一致性兜底误杀并非 v3 的问题**
   - 核实 v3 全部 116 个 `turns/*.json`，没有任何一题携带 `status_does_not_match` 或 `must_match` 报错（v3 `error` 字段为空的题占 116/116）。这两个门控误杀是在后续把 prompt 改成“允许干净拒答”后（clean36 实验）才触发暴露，并已在 commit `356cd01` 修复。不要把它写成 v3 的丢分原因。
5. **评分器与标注层面的已知噪声**
   - 抽取器用的是 `deepseek-flash` 而非官方默认 `gpt-4o`：`000511` 模型两次都一字不差答 `Start new search` 却被 flash 抽取器抽成 `Fail to answer`（按钮文字被当成指令）；`000906` 则反向宽抽成 `Not answerable`。
   - 上游标注规则死题：`000734` 金标 `yes` 被标成 `answer_format=Int`，官方 `int("yes")` 异常恒得 0 分；`000397` 存在 `0` 与 `Not answerable` 的口径歧义（MMLongBench-Doc-V2 论文亦专门批评此类 V1 标注问题）。
   - 子集偏差：9 篇文档 116 题，UNA 占 31% 高于官方全集，不能把这 116 题分数直接写成“官方榜单成绩”，引用同行数据时也须标明设定（reader、抽取器、是否修正版 V2）。

## 5 后续版本怎么接（v4 及以后）

v3 留下的有效资产：**bge-m3 检索 + Final Open 看图 + 视觉级联 B（`keep_original`）+ MAGE-Lite 邻页扩展 + 页面交付 `conservative_append`**；被否定的部分：朴素 SLIDERS 计算接管（`off` 保留负面对照）、强制脏拒答与金标类型 prompt（已删）。

后续 v4 干净口径验证应具备的条件（相关代码均已在 `356cd01` 及之前入库）：
- 不带金标泄漏的 prompt 契约（默认对话 prompt 面向人类自然语言；评测用 `--concise-answers` 注入独立 `EVAL_ANSWER_CONTRACT_PROMPT`）；
- 紧凑模型视图（表格行 `表头：值` 可读文本、真实 JSON 预算记账）与允许诚实降级 `partial` 的状态门控；
- 推荐 `--view-filter-mode` 或 `--answer-view-filter-mode conservative_append --answer-view-filter-max-extra 8` 离线已证可把 Context 组保留率拉到 ≥95%（真实预算下 58/61 = 95.08%，且 token 更省），正式对比时如实注明该开关是否与基线一致。
