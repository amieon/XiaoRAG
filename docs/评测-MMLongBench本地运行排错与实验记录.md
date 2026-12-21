# MMLongBench-Doc 本地评测：运行命令、排错记录与当前结论

最后更新：2026-12-19。

本文记录当前 XiaoRAG 在 MMLongBench-Doc 前 30 题上的真实运行方式、已经发生的错误、对应修复和尚未解决的问题。它不是最终准确率报告，也不能用单元测试或前 3 题结果代替全量验收。

## 1. 当前可用基线与边界

当前冻结的 pilot 配置（v9 口径）是：

```text
v16 索引（chapter_tree + asset-inventory，本地 BM25）
→ 确定性 direct-plan 首计划
→ Reviewer 复核
→ 最多一次重规划
→ EvidenceAnswerer 简洁回答（partial 时仍须给出已直接出现的取值）
→ eval-run.v1
→ 离线确定性评分（score_run.py）
→ 自由文本语义裁判（judge_answers.py，deepseek-flash）
```

v9 在 30 题上的结果（详见 §14）：

- `errors=0`，30 题全部产出 `answered`；
- `deterministic_answer_accuracy=0.30`、`answer_score_mean=0.3840`；
- 语义裁判：`semantic_decided=23`、`judge_correct=10`、`judge_incorrect=10`、`semantic_accuracy_on_decided=0.5652`、`semantic_accuracy_on_text_tasks=0.6875`；
- 按题去重后正确并集 **19/30**（确定性正确或裁判正确），为 v7（17）以来最好；
- 页级召回 `page_recall_at_k=0.75`（45/60）、完整页组 `0.7407`（20/27）。

关键边界：

- 不需要 pgvector；本轮 `retrieval_backend=local_bm25`。该记录对应 v9 运行，其后运行器新增了可选的 `local_hybrid` 后端（见 §5）；本节数字仍全部来自 BM25。
- `direct_plan=true` 表示首计划由代码确定性生成，不是完整 Agent 的 LLM 规划效果。
- Reviewer 和 Answerer 仍真实调用 DeepSeek，包含权限、质量、文档范围、证据覆盖和引用门禁。
- 自然语言答案的严格精确匹配率不等于语义正确率。`human_review_required` 需要语义裁判或人工复核；裁判本身有时也会选错口径（见 000002）。
- 当前未通过 11 题中，6 题是图内信息未被 OCR/文本化（§14.3），不是检索或提示词能修的；不要把这 6 题当作“再调提示词就能过”。
- 计数题（000011/000012/000025）的真实计数依赖全文逐段核对，BM25 无法保证；当前策略只要求模型如实说明缺口并给出已直接看到的取值，不追求整数全对。

## 2. 关键文件与提示词位置

| 作用 | 文件与位置 |
|---|---|
| 评测运行 CLI | `scripts/eval/run_xiaorag.py` |
| 本地运行、direct-plan、质量预检、运行状态映射、断点续跑 | `src/evaluation/runner.py` |
| 通用规划提示词与运行时硬上限 | `src/online/planner.py` 的 `PLANNER_SYSTEM_PROMPT`、`QueryPlanner.__init__` |
| Reviewer 提示词 | `src/online/planner.py` 的 `REVIEWER_SYSTEM_PROMPT` |
| 通用回答提示词与引用契约 | `src/online/answering.py` 的 `ANSWER_SYSTEM_PROMPT`、`EvidenceAnswerer` |
| 评测专用简洁答案指令 | `src/evaluation/runner.py` 的 `_answer_output_instruction(task)` |
| 不可信文档输入防护 | `src/online/prompt_guards.py` |
| 答案精确匹配、ANLS、数值、列表、拒答和错误评分 | `src/evaluation/answers.py` |
| 页级召回 | `src/evaluation/evidence.py` |
| 汇总输出 | `src/evaluation/report.py` |
| VLM OOM 自适应降级 | `src/doc_parser/model_backend.py` 的 `recognize_vlm`、`_vlm_pixel_ladder` |
| CPU OCR oneDNN 兼容处理 | `scripts/offline/light_ocr_worker.py` 的 `build_model` |

### 评测简洁答案与 partial 约束

`_answer_output_instruction(task)` 只读取 `answer_spec.type`，不会把金标准答案或 aliases 发给模型。当前行为：

- `text`：要求最短充分短语；
- `integer`：只写整数；
- `number`：只写数值及必要单位；
- `list`：写 JSON 数组；
- `answered`：仍须带真实 `[evidence_id]`；
- `partial`：要求以“证据不足，无法确定”开头并说明缺口，但**随后仍须写出证据里已直接给出的取值或统计**（例如全量清单的计数、页面文本中的 URL／编号／名称）并标注 `evidence_id`，不得只写缺口；比较、最高或排名问题未覆盖全部必要对象时，不得给出确定名次或唯一候选。

`ANSWER_SYSTEM_PROMPT` 第 19 行以及 `REVIEWER_SYSTEM_PROMPT` 中与之配套的约束（补检查询不得替换原问题指标或口径、clarify 仅在关键指代缺失时使用、同页唯一短链接等直接取值可判 ready、`full_scan` 全量枚举记录可直接用于计数/枚举）也都是**提示词约束，不是确定性校验器**，效果必须靠重跑与逐题复核确认。

2026-12-18 新增：`src/online/chat.py` 对 Reviewer 和 Answerer 共享重试，判定条件为 `chat_model_response_content_empty` 或 `finish_reason='length'`；Answerer 失败时把 `evidence_view_chars` 减半、重建 `evidence_view` 后重试一次并记 `answer_retry_count=1`（v8 的 000004 `run_error` 由此消除）。`src/evaluation/answers.py` 新增 `number_within_rounding`，舍入边界样本改由语义裁判判定。

## 3. 数据与任务集

数据目录：

```text
datasets\MMLongBench-Doc\data\samples.json
datasets\MMLongBench-Doc\data\documents\*.pdf
```

导入 30 题：

```powershell
.venv\Scripts\python.exe scripts\eval\import_mmlongbench_doc.py `
  --samples datasets\MMLongBench-Doc\data\samples.json `
  --documents datasets\MMLongBench-Doc\data\documents `
  --output-dir outputs\eval\mmlong-dev-30 `
  --split dev `
  --limit 30
```

导入 3 题冒烟集：

```powershell
.venv\Scripts\python.exe scripts\eval\import_mmlongbench_doc.py `
  --samples datasets\MMLongBench-Doc\data\samples.json `
  --documents datasets\MMLongBench-Doc\data\documents `
  --output-dir outputs\eval\mmlong-dev-3 `
  --split dev `
  --limit 3
```

校验：

```powershell
.venv\Scripts\python.exe scripts\eval\validate_tasks.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --documents-root datasets\MMLongBench-Doc\data\documents
```

原始 PDF 路径不能移动或改名。`document_id` 由规范化绝对源路径派生，PDF SHA-256 只表示内容版本。

## 4. 章节树与本地索引

### 4.1 当前 v16 构建链路

v9 评测使用的索引是 `var\mmlong-dev-30-build-v16\unit-index`，构建链路：

```text
run_parser（GPU 解析，config\parser.json：图表保留 detailed_visual 识别文本）
→ build_chunks_batch（章节树 chapter_tree）
→ export_retrieval_units --producer chapter_tree --asset-inventory
→ merge_retrieval_units（合并为 merged\）
→ build_retrieval_index --export ...\merged
```

导出示例（变量仅为示例，输出目录必须是新的空目录）：

```powershell
$buildRoot = "var\mmlong-dev-30-build-v16"
$retrievalDir = Join-Path $buildRoot "retrieval"
$indexDir = Join-Path $buildRoot "unit-index"
```

```powershell
.venv\Scripts\python.exe scripts\offline\export_retrieval_units.py `
  --input "$buildRoot\chunks\documents\05\chunks.jsonl" `
  --security config\security.json `
  --producer chapter_tree `
  --output "$retrievalDir\documents\05" `
  --asset-inventory `
  --model models\bge-small-zh-v1.5
```

> 模型名在 Windows 上必须写成反斜杠形式 `models\bge-small-zh-v1.5`，与既有导出记录保持一致，否则批次复用／清单校验会对不上。

批量导出的正确结构是：

```text
$retrievalDir\
├── batch-manifest.json
├── documents\
└── merged\
    ├── manifest.json
    ├── embeddings.npy
    └── bm25-index.json
```

因此建立索引时必须使用 **`merged` 子目录**：

```powershell
.venv\Scripts\python.exe scripts\offline\build_retrieval_index.py `
  --export "$retrievalDir\merged" `
  --output "$indexDir"
```

不要把 `--export` 写成 `$retrievalDir`，否则会报 `corpus_manifest_missing`。

### 4.2 历史：`native_fixed`

早期（v2–v10）使用 `native_fixed`，不再运行 Qwen 标题分类：

```text
run_parser
→ build_chunks_batch --structure-strategy native_fixed
→ export_retrieval_units --producer native_fixed
→ build_retrieval_index
```

旧目录（`var\mmlong-dev-30-build-v10-visual` 等）只用于失败分析，不要与新索引混用。

## 5. pgvector 是否必需

本轮本地 BM25 评测不需要 pgvector，也不需要 `PGVECTOR_DSN`。

当前 pgvector／Milvus 只接受纯正文 dense。若索引含 `table-rows.jsonl` 或图题代理，导入可能明确报：

```text
pgvector_table_row_search_not_supported_use_local_dense
```

这是能力边界，不是数据库密码或安装错误。不要手工删除表格行记录来绕过，否则可能破坏向量行对齐并损失表格证据。后续 hybrid 应另建合规的纯正文实验索引，或扩展数据库检索能力，结果与 BM25 基线分开保存。

本地 dense＋BM25 RRF 不需要 pgvector：运行器新增可选的 `--retrieval-backend local_hybrid`，直接读取索引自带的 `embeddings.npy` 与 `embedding-unit-ids.json`，用清单记录的 `embedding_model` 在本地编码查询并与 BM25 做 RRF 融合，因此含 `table-rows.jsonl` 或图题代理的索引也能用，不必另建纯正文索引。该后端目前只有冻结查询的检索回放与 0 token 端到端 smoke 验证，尚无真实模型评测结果；已有 BM25 基线不得改写成 hybrid。

## 6. DeepSeek 环境变量

可以使用：

```powershell
$env:XIAORAG_LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:XIAORAG_LLM_MODEL = "deepseek-chat"
$env:XIAORAG_LLM_API_KEY = "你的 DeepSeek API key"
```

若已有 `DEEPSEEK_*` 变量，可映射而不重复输入密钥：

```powershell
$env:XIAORAG_LLM_BASE_URL = $env:DEEPSEEK_BASE_URL
$env:XIAORAG_LLM_MODEL = $env:DEEPSEEK_MODEL_NAME
$env:XIAORAG_LLM_API_KEY = $env:DEEPSEEK_API_KEY
```

密钥只从环境变量读取，不写入 CLI 参数、脚本、清单或 Git。检查时不要打印密钥：

```powershell
[bool]$env:XIAORAG_LLM_API_KEY
```

## 7. 当前推荐运行命令

### 7.1 三题冒烟

```powershell
.venv\Scripts\python.exe scripts\eval\run_xiaorag.py `
  --tasks outputs\eval\mmlong-dev-3\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-3\manifest.json `
  --index var\mmlong-dev-30-build-v16\unit-index `
  --output-dir outputs\eval\mmlong-dev-3-bm25-direct-replan8192-run `
  --principal group:engineering `
  --accept-quality unknown `
  --direct-plan `
  --base-url https://api.deepseek.com/v1 `
  --model deepseek-flash `
  --max-replan-rounds 1 `
  --max-refill-rounds 2 `
  --max-top-k 20 `
  --max-candidate-k 50 `
  --max-context-budget-chars 20000 `
  --evidence-view-chars 20000 `
  --max-model-tokens 400000 `
  --max-model-calls 12 `
  --max-search-calls 24 `
  --planner-max-tokens 2400 `
  --reviewer-max-tokens 16384 `
  --answer-max-tokens 8192 `
  --concise-answers
```

参数含义（自 v7 冻结，v9 沿用）：

- `--accept-quality unknown`：显式允许未标质量的导出单元进入本次实验，不把它们改标为 `pass`；混合质量状态需重复传 `--accept-quality`。
- `--direct-plan`：首计划不调用规划 LLM，固定为单组 semantic 检索；`top_k` 直接用 `--max-top-k`。
- `--max-top-k 20`／`--max-candidate-k 50`／`--max-context-budget-chars 20000`／`--evidence-view-chars 20000`：三者要一起放大，否则图题补上下文后的小表格块排在 12–18 名会被截掉。
- `--max-model-tokens 400000`／`--max-model-calls 12`／`--max-search-calls 24`：放大上下文和重规划后的累计预算与调用次数；token 预算低于 400k 时，复杂题会在回答前触发 `model_token_budget_exceeded_before_call`。
- `--planner-max-tokens 2400`／`--reviewer-max-tokens 16384`／`--answer-max-tokens 8192`：`deepseek-flash` 开思考时 reasoning 会吃掉输出配额，4096 级别曾返回空 `content`（`chat_model_response_content_empty:finish_reason='length'`），因此分别留 2400/16384/8192；配合 `chat.py` 的空响应重试。
- 索引必须是 `var\mmlong-dev-30-build-v16\unit-index`（chapter_tree + asset-inventory）；旧索引没有资产清单和视觉正文，放预算也没用。
- `--base-url https://api.deepseek.com/v1 --model deepseek-flash`：v7 起实测口径；密钥仍只走 `XIAORAG_LLM_API_KEY`。

### 7.2 三十题 pilot（v9 冻结口径）

三题确认无系统错误后，仅替换任务和输出目录，其他参数保持一致：

```powershell
.venv\Scripts\python.exe scripts\eval\run_xiaorag.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-30\manifest.json `
  --index var\mmlong-dev-30-build-v16\unit-index `
  --output-dir outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-run `
  --principal group:engineering `
  --accept-quality unknown `
  --direct-plan `
  --base-url https://api.deepseek.com/v1 `
  --model deepseek-flash `
  --max-replan-rounds 1 `
  --max-refill-rounds 2 `
  --max-top-k 20 `
  --max-candidate-k 50 `
  --max-context-budget-chars 20000 `
  --evidence-view-chars 20000 `
  --max-model-tokens 400000 `
  --max-model-calls 12 `
  --max-search-calls 24 `
  --planner-max-tokens 2400 `
  --reviewer-max-tokens 16384 `
  --answer-max-tokens 8192 `
  --concise-answers
```

每次修改模型、质量范围、检索预算或提示词后都必须换一个新输出目录，不能续跑旧实验。只有完全相同的冻结配置才能追加 `--resume`。v9 的冻结配置快照见 `outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-run\run-manifest.json`（`index_id` 为 `sha256:bc738660…`）。

运行产物：

```text
runs.jsonl          每题 eval-run.v1
run-manifest.json   冻结配置、任务哈希、索引指纹、完成数与错误数
turns\              原始计划、TaskContext、reviews、回答与错误
```

`runs.jsonl` 会从预测文本中移除 `[ev_...]` 引用标记，原始 turn 保留完整回答。

## 8. 离线评分与人工复核

以三十题 v9 为例（`score_run.py` 只消费 `runs.jsonl`，**不消费 judge 目录**；`--runs` 是必填参数，没有 `--run-dir`／`--judge-dir`，输出目录必须是新的空目录、无需预建）：

```powershell
.venv\Scripts\python.exe scripts\eval\score_run.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-30\manifest.json `
  --runs outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-score `
  --top-k 10
```

三题使用 `mmlong-dev-3` 任务和对应运行目录即可。评分不调用模型，修复评分逻辑后可换一个新评分目录免费重评。

主要指标：

- `errors`：规划、模型调用、预算、协议或证据链运行错误；不是正常答错。
- `deterministic_answer_accuracy`：规范化精确匹配、整数／数值、列表和拒答规则的正确率。
- `answer_score_mean`：包含 ANLS 等诊断值，不是人工语义准确率。
- `human_review_required`：需要人工语义复核的正常回答；执行错误现在直接记为 `run_error`，不再进入该队列。
- `page_recall_at_k`：Top-K 检索命中必要金标准页的比例，是页级召回上界。
- `complete_page_recall_at_k`：同一必要证据组内所有页都命中的任务比例。

建议人工复核 CSV 至少包含：

```text
task_id
question
answer_type
gold
prediction
run_status
error
auto_correct
auto_score
needs_review
retrieved_pages
context_pages
human_correct
human_note
```

`human_correct` 可填 `true／false／uncertain`；`human_note` 建议记录语义等价、对象抽错、证据缺失、格式差异、过度自信等原因。

### 8.1 自由文本语义裁判（需要模型密钥）

`score_run.py` 的 `answer_score_mean` 对自由文本只做精确匹配，正确复述也会落进 `human_review_required`。需要自动看语义正确率时，在评分之外再跑 `judge_answers.py`（同样用 `--runs`，不是 `--run-dir`；`--base-url`／`--model` 建议显式传，输出目录必须是新的空目录）：

```powershell
.venv\Scripts\python.exe scripts\eval\judge_answers.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-30\manifest.json `
  --runs outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-judge `
  --base-url https://api.deepseek.com/v1 `
  --model deepseek-flash `
  --judge-max-tokens 8192
```

`--judge-max-tokens` 默认 4096；若出现 `chat_model_response_content_empty:finish_reason='length'`，提到 8192 并换新目录（或 `--resume`）。

- 与 `run_xiaorag.py` 相同，读取 `XIAORAG_LLM_API_KEY`、`XIAORAG_LLM_BASE_URL`、`XIAORAG_LLM_MODEL`；缺少密钥会在任何模型调用前报错。
- 只对 `text`／`claims` 中确定性精确匹配未判对的运行调用裁判；`integer`／`number`／`list`／`unanswerable` 继续用确定性规则（行状态 `skipped_non_text`）。`run_error` 行不调用裁判。
- 输出 `judge.jsonl`、`judge.csv`、`summary.json`：`semantic_accuracy_on_decided` 以“确定性精确正确 + 裁判正确 + 裁判错误”为分母，`uncertain` 与 `judge_errors` 单列；`semantic_accuracy_on_text_tasks` 把 uncertain/error 按未正确计入，保守展示。
- 裁判按 `task_id + question + answer_spec + prediction + 模型 + 提示词版本` 缓存；中断后加 `--resume` 只重试未完成/上次出错的行。若报 `chat_model_response_content_empty:finish_reason='length'`，把 `--judge-max-tokens` 提到 `8192` 并换新目录或配合 `--resume`（缓存键含 max_tokens，会自动重判）。

## 9. 已发生的错误与修复清单

| 错误／现象 | 实际原因 | 当前处理 |
|---|---|---|
| 找不到 `samples.json` | 本地是 `dataset` 或 HF 与 GitHub 目录结构不同 | 以实际 `data/samples.json`、`documents` 路径为准；最终使用 GitHub 布局 |
| `paddle_dynamic ... paddlepaddle is not installed` | 新 `.venv-ocr` 未完整安装 Paddle | 安装项目固定的 Paddle GPU 与 OCR 依赖 |
| `cudnn_cnn64_9.dll`／`shm.dll` WinError 127 | CUDA Torch 与 Paddle 同进程冲突，以及迟加载顺序 | `.venv-ocr` 强制 CPU Torch；主进程固定 CPU Torch → PaddleX → Paddle，worker 先初始化 CPU Torch |
| VLM 第 20 页单 crop OOM | 8 GB 卡上视觉 attention 峰值不足，不是长文档累计问题 | 增加 `vlm_oom_retries=2`：原始 → 半像素 → 四分之一像素，仅当前 OOM 组降级并记录 `vlm_execution` |
| CPU OCR `ConvertPirAttribute2RuntimeAttribute` | Paddle 3.3.x CPU oneDNN／PIR 兼容问题 | CPU worker 默认 `enable_mkldnn=False`；GPU 路径不变 |
| `classify_headings.py` CUDA 错误 | 误用已放弃的 Qwen 章节树命令 | 改用 `native_fixed`，不再运行标题预测 |
| `manifest.json` 不存在 | 把批量导出根目录误当作合并语料目录 | `build_retrieval_index --export ...\retrieval\merged` |
| 输出目录必须为空 | 旧的不完整导出与新实验混写 | 保留旧目录，换新的空目录，不删除证据现场 |
| pgvector 表格行不支持 | 当前数据库 dense 不接受派生表格行／图题代理 | 本轮使用本地 BM25；不强行删记录入库 |
| 总检索观测数为 0、`no_permission_and_quality_eligible_candidates` | 导出单元默认 `quality_status=unknown`，runner 默认只接受 `pass`；也可能有 principal 不匹配 | 显式 `--accept-quality unknown`；权限按索引安全策略配置；模型调用前增加零候选预检 |
| 配置性零候选被当成 `impossible` | 拒答状态映射过宽 | 零候选改记运行错误，避免不可回答题白拿拒答分 |
| `partial + error` 显示为 `answered` | 运行状态映射错误 | 有 `result.error` 时映射为 `error` |
| 错误兜底文本进入人工复核 | 评分器未优先处理 `status=error` | `run_error` 固定 0 分、非正确、无需人工语义复核 |
| `model_token_budget_exceeded_before_call` | 多轮规划／复核重复输入大量证据，累计预算耗尽 | 保存原始 token 用量；提高累计预算只是缓解，另需减少轮次、重复证据和无效计划 |
| `finish_reason='length'` | planner／reviewer 单次输出被截断 | planner 先用 4096；Reviewer 后从 1600 提高到 4096；累计预算与单次长度分开处理 |
| `comparison_requires_at_least_two_required_symmetric_evidence_groups` | LLM 将简单问题过度规划为 comparison，契约不满足 | 不放宽协议；新增显式 direct-plan 基线分离检索／回答与规划器效果 |
| `query_plan_context_budget_exceeded_runtime_guardrail` | 规划器此前只能在输出后校验，不知道运行时上限 | `QueryPlanner.__init__` 在系统提示中加入 top-k、candidate、Context、refill、组数硬上限 |
| Reviewer 正确提出补检但没有执行 | 设置了 `--max-replan-rounds 0` | direct-plan 下允许一次重规划；000000 随后成功得到 `less well off` |
| 000002 仍确定输出 `18–29` | Reviewer 为 `need_more`，Answerer 却在 partial 下给确定名次 | 归类为 partial 过度自信；已在 `_answer_output_instruction` 加强约束，尚待重新验证 |
| `judge_answers.py`／`score_run.py` 报 `error: the following arguments are required: --runs` | 沿用了旧参数 `--run-dir`／`--judge-dir` | 改用 `--runs <…>\runs.jsonl`；`score_run.py` 不消费 judge 目录；两个脚本的 `--output-dir` 都必须是新的空目录 |
| v8 的 000004 记为 `run_error` | Answerer 返回空 `content` 或 `finish_reason='length'`（deepseek-flash 思考吃光输出配额） | `chat.py` 对 Reviewer/Answerer 共享重试：命中 `chat_model_response_content_empty` 或 `finish_reason='length'` 时，Answerer 把 `evidence_view_chars` 减半、重建 `evidence_view` 重试一次并记 `answer_retry_count=1`；v9 已无 error，000004 答 6 正确 |
| `number` 题在舍入边界被确定性规则误判 | 预测写了“约/大约”或小数位不同 | `answers.py` 新增 `number_within_rounding`，边界样本交语义裁判（v9 的 000007 由裁判判对） |
| 000012 资产清单已全量仍答 `2`（金标 7） | `Annual totals …` 注记与图表的归属关系靠语义，`full_scan` 清单不含该归属 | 记为已知问题，不改评分规则迁就；等待视觉/结构增强 |
| 000020 v8 正确、v9 回退 | Reviewer 补检查询漂移成“地图图题/地理地图”，第二轮未带回 p18 组织架构文本单元，上下文仅用 7923/20000 字符 | 属查询生成随机性；未改提示词针对单题打补丁 |
| 000025 计数题两轮并集只覆盖 13/19 家 | `full_scan` 非视觉分支按 `parent_id` 每节只取一个完整单元且 tier 3，`bm25` 20 条占掉 16,981/20,000 字符；p17 组织架构图中的城市名还被版式模型判成 19 个假 `paragraph_title` 父节点 | 记为结构型计数缺口；若要修需引入“紧凑章节清单”合成证据并调整优先级，涉及 `service.py` 证据契约，尚未实施 |

## 10. 实验结果演化与哪些不能作为最终结果

以下数字用于说明排错过程，不是正式性能结论：

| 运行 | 主要结果 | 如何解释 |
|---|---|---|
| 首次质量门禁运行 | `errors=0`、精确正确 `2/30`、Page Recall `0/60` | 零候选配置无效；2 题只是拒答碰巧得分，不能作为 baseline |
| 接受 `unknown` 后的 v2 | `errors=1`、Page Recall `76.67%`、完整页组 `70.37%` | 检索恢复，答案侧大量预算和生成问题 |
| 初版简洁配置 v3 | `errors=16`、Page Recall `73.33%` | 主要是 token／length／计划契约失败，不能解释为 16 个 text 全错 |
| 小 Context efficient 三题 | `errors=3`、Page Recall `100%` | 三题均在规划阶段失败，回答器未真正作答 |
| direct-plan 禁止重规划 | `errors=0`、Page Recall `100%` | Reviewer 能发现缺证据，但补检被禁止；仅 000001 语义正确 |
| direct-plan＋一次重规划，Reviewer 1600 | `errors=1`、Page Recall `100%` | 000000、000001 语义正确；000002 Reviewer 输出长度不足 |
| Reviewer 4096 | `errors=0`、Page Recall `100%`、完整页组 `100%` | 运行稳定；000002 仍错选 18–29，语义上暂时约 2/3 |
| 三十题 v7（v14 索引，8192/16384 冻结参数首次成型） | `errors=0`、det 0.20、answer_score 0.2804、judge 11 对 13 错（decided 26，acc 0.50）、page recall 0.8333（50/60）、完整页组 0.7407、human_review 24；正确并集 17/30 | 检索侧最强的一版，但“图内文字没进正文”导致视觉题大量靠猜 |
| 三十题 v8（v16 索引：视觉正文 + 资产清单 + 空响应重试 + 提示词收紧） | `errors=1`（000004 `run_error`）、det 0.2667、answer_score 0.3362、judge 9 对 12 错（decided 23，acc 0.4783）、page recall 0.7833（47/60）、完整页组 0.7407、human_review 21；正确并集 17/30 | 并集没涨：000004 error、000028 退化，但视觉题答案从“乱答”转为“如实说缺口”（对 integer 不得分，对 unanswerable 有利） |
| 三十题 v9（修复 000004 重试，judge 舍入边界交裁判） | `errors=0`、det 0.30、answer_score 0.3840、judge 10 对 10 错（decided 23，acc 0.5652，text 题 0.6875）、page recall 0.75（45/60）、完整页组 0.7407、human_review 21；正确并集 **19/30** | 目前最好的一版；新增 000004/000024/000028，回退 000020（查询漂移）；剩余 11 题中 6 题是图内信息 |

保留这些目录用于失败分析，不覆盖、不拼接。最终报告应固定一组配置重新跑完整目标集，而不是从历史目录里挑最好数字。v9 逐题状态见 §14。

## 11. 当前三个典型问题

### 11.1 000000：重规划有效

初次 Reviewer 正确指出没有 `5%` 类别，并生成针对 chart／topline 的补检查询。`max_replan_rounds=0` 时无法执行；改为 `1` 后，Answerer 成功输出：

```text
5% say their children will be less well off financially than they themselves are.
```

这与金标准 `Less well-off` 语义一致，但不是严格字符串相等。

### 11.2 000001：正常证据链

最终引用包含第 19 页，回答 `Latinos interviewed by cellphone`，语义正确。附加人数解释导致严格精确匹配不得分。

### 11.3 000002：从 partial 越权演化为口径选错

早期版本中 Reviewer 因其他子群体基线缺失判 `need_more`，Answerer 却在 partial 下确定输出 18–29；这是 partial 回答约束失败，已补提示词。

v9 中该题已不是 partial：上下文里同时存在两份表——p10 按“将个人财务状况评为 excellent/good 的比例”统计（18–29 增幅 +27pp 最大），p14 按“预计家庭财务状况会改善”统计（`Some college or more` 85→65、+20 最大，18–29 仅 +13）。Reviewer 采用了 p10 的口径并判 ready，Answerer 随之给出 18–29。金标准是 p14 的 `Some college or more`，对应证据 `ev_c11a3b4d516757d794fc3386` 文本可见 `Some college or more | 85 | 65 | +20` 与 `Ages 18-29 | 90 | 77 | +13`。

说明：检索和上下文都已到位，失败点是**口径选择**，不是召回或截断。已在 Reviewer 提示词中加入“不得把原问题指标替换成相近指标”的约束，但 v9 运行仍出现同题选错口径，因此仍属未彻底修复项。

## 12. 尚未完成的工作

1. **让图进上下文**：v9 未通过的 11 题里有 6 题是图内信息（列归属、颜色映射、图形语义）未被 OCR 保留。三条候选路线：
   - 离线强 VLM 结构化转写 + 数值回验（本地 PaddleOCR-VL-1.6 长提示词已证伪：会复读 9500–15000 字符／编造全 0 表；需外部视觉 API 或本地更大的 VLM，如 Qwen2.5-VL-7B 量化）；
   - 查询期视觉代理（需要新证据契约，工程量大）；
   - 纯文本几何重建（用 OCR 行 bbox 重建表格行列、颜色像素采样，不用视觉模型）。
   待决定是否有外部视觉模型 API key。
2. **结构型计数题**：000025 的 `full_scan` 非视觉分支每节只取一个完整单元、优先级 tier 3，而 bm25 20 条占掉 16,981/20,000 字符；p17 城市名被版式模型误判成 19 个假标题父节点。“紧凑章节清单＋提升 full_scan 优先级”需要新增合成证据记录类型（侵入 `_accept`／`record_type` 白名单／`evidence_id` 哈希／`context_views`），方案未获批准，暂不实施；语义型计数（散句实体）接受无解。
3. **000002 口径选择**：检索与上下文正确，模型选错统计口径；提示词约束尚未消除。
4. **000020 查询漂移**：v8 正确、v9 回退，属补检查询生成随机性，未做针对性修复。
5. **三级证据保留审计**：分别计算 BM25 retrieved、TaskContext evidence、Answerer evidence_ids 的金标准页／单元保留率。
6. **保存最终 evidence view**：原始 turn 有 TaskContext 和 reviews，但仍需更方便地区分 Reviewer 之前的预算裁剪与 Answerer 自己选错证据。
7. **人工语义复核**：v9 的 judge 判对/判错各 10 题，尚未逐题人工抽检（至少应覆盖 judge 已判的 23 题）。
8. **完整 Agent 规划评测**：direct-plan 是检索／回答基线，完整 LLM 规划器仍有独立错误率需要报告和改进。
9. **hybrid 对照**：本地 dense＋BM25 RRF 后端（`--retrieval-backend local_hybrid`）已接线并通过检索回放校验，但尚无真实模型评测结果；pgvector dense＋BM25 仍无有效结果。不得把当前 BM25 baseline 写成 hybrid。
10. **扩大样本**：已准备扩样脚本见 §14.4（116 题 / 9 份新文档 / 216 页），30 题结论不能外推到全量 1082 题。

## 13. 复现纪律

- 原始数据只读；所有导入、解析、运行、评分使用新的空目录。
- API key、DSN 不进入命令参数、脚本、清单或 Git。
- 不把 `errors=0` 当作回答正确，也不把 Page Recall 当作 Unit Recall 或回答正确率。
- 不把 direct-plan 结果冒充完整 Agent 效果，不把 BM25 结果冒充 hybrid。
- 不用子串包含或编辑距离阈值直接宣布自然语言答案语义正确。
- 不静默接受未知 ID、缺失块、旧索引、陈旧检查点、越权证据或失败运行。
- 每次改动后保留失败目录和运行清单，真实记录哪些指标改善、哪些退化。

## 14. 前 30 题逐题状态（v9 冻结口径，2026-12-18）

### 14.1 口径与产物

- 索引：`var\mmlong-dev-30-build-v16\unit-index`（chapter_tree＋asset-inventory；`index_id=sha256:bc73866023a31a602ec7703803ff5cc2ac651d04f0520d82a856ffcadeb68ec8`）。
- 任务：`outputs\eval\mmlong-dev-30\tasks.jsonl`、`manifest.json`（任务集哈希 `a20fe2f1…`）。
- 运行命令：§7.2；运行产物 `outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-run`。
- 评分：`outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-score`（`score_run.py`，`--runs ...\runs.jsonl`）。
- 语义裁判：`outputs\eval\mmlong-dev-30-bm25-direct-replan8192-v9-judge`（`judge_answers.py`，`answer-judge-v2`，`deepseek-flash`）。
- 判定口径：**通过＝确定性评分正确，或语义裁判 `verdict=correct`**；30 题均 `run_status=answered`、`errors=0`。

三版核心指标对比：

| 指标 | v7 | v8 | v9 |
|---|---|---|---|
| errors | 0 | 1（000004 `run_error`） | 0 |
| deterministic_answer_accuracy | 0.20 | 0.2667 | **0.30** |
| answer_score_mean | 0.2804 | 0.3362 | **0.3840** |
| judge_correct / judge_incorrect | 11 / 13 | 9 / 12 | **10 / 10** |
| semantic_accuracy_on_decided | 0.50（26） | 0.4783（23） | **0.5652（23）** |
| semantic_accuracy_on_text_tasks | 0.6875 | 0.625 | **0.6875** |
| page_recall_at_k | 0.8333（50/60） | 0.7833（47/60） | 0.75（45/60） |
| complete_page_recall_at_k | 0.7407（20/27） | 0.7407（20/27） | 0.7407（20/27） |
| human_review_required | 24 | 21 | 21 |
| 正确题并集（去重） | 17/30 | 17/30 | **19/30** |

`answer_score_mean` 不是准确率：它把非精确匹配的自由文本记为 0（即使语义正确，如 000000/000001）。真正的语义通过情况看“正确题并集”与 `judge` 判定。

### 14.2 三十题状态表

✓＝该版通过（确定性正确或裁判正确）；✗＝未通过。说明里的“页 x/y”为 v9 页级召回 matched/gold。

| ID | 类型 | 金标准 | v7 | v8 | v9 | v9 说明 |
|---|---|---|---|---|---|---|
| 000000 | text | Less well-off | ✓ | ✓ | ✓ | 裁判正确；中文表述＋5% 语义等价 |
| 000001 | text | Latinos interviewed by cellphone | ✓ | ✓ | ✓ | 裁判正确 |
| 000002 | text | Some college or more | ✓ | ✗ | ✗ | 口径选错：用了 p10 excellent/good 表（18–29 +27pp），金标在 p14（Some college or more +20）；页 1/1 |
| 000003 | integer | 8 | ✓ | ✓ | ✓ | 确定性整数正确 |
| 000004 | integer | 6 | ✗ | ✗ | ✓ | v9 确定性正确；v7 错、v8 `run_error`，空响应重试后修复 |
| 000005 | text | Poor Financial Condition | ✓ | ✓ | ✓ | 裁判正确 |
| 000006 | list | ["White", "10%"] | ✗ | ✗ | ✗ | 图内信息：p11 表列归属丢失（53%→51% 被判 2pp），pred 答 White + 2pp；页 1/1 |
| 000007 | number | 18.29 | ✓ | ✓ | ✓ | 确定性 `number_parse_failed`（答“约18.3%”），裁判正确 |
| 000008 | unanswerable | （应拒答） | ✓ | ✓ | ✓ | 确定性拒答正确（报告不含 2024 数据） |
| 000009 | unanswerable | （应拒答） | ✓ | ✓ | ✓ | 确定性拒答正确 |
| 000010 | text | no leans who are male | ✓ | ✓ | ✓ | 裁判正确 |
| 000011 | integer | 3 | ✗ | ✗ | ✗ | 计数：Reviewer 两轮 `need_more`（要求 asset 逐条属性注记），`replan_budget_exhausted`；答“无法确定…仅见 1 处”；页 2/2 |
| 000012 | integer | 7 | ✗ | ✗ | ✗ | 计数：`full_scan` 覆盖全量资产，但“来源注记→图表”归属靠语义，答 2；页 6/7 |
| 000013 | text | Berlin School of Experimental Psychology | ✓ | ✓ | ✓ | 裁判正确 |
| 000014 | number | 21.0 | ✗ | ✗ | ✗ | 图内信息：p14 图 OCR 乱序，2005/2010 列映射丢失，partial；页 1/1 |
| 000015 | text | 0-375 miles | ✗ | ✗ | ✗ | 图内信息：四区间已识别，但颜色→区间映射缺失，partial；页 1/1 |
| 000016 | text | Elements of objects tend to be perceptually grouped together… | ✓ | ✓ | ✓ | 裁判正确 |
| 000017 | text | Eating out | ✗ | ✗ | ✗ | 图内信息：周末支出图分类与 2005/2010 列对应丢失，partial；页 1/1 |
| 000018 | text | Europe | ✗ | ✗ | ✗ | 图内信息：OCR 仅有课程概览（33 lectures…），无各大洲注册人数，partial；页 1/1 |
| 000019 | list | ["Circle", "Rectangle"] | ✗ | ✗ | ✗ | 图内信息：只有 Closure 文字定义，无示意图形，partial；页 1/1 |
| 000020 | text | The centres of Indian Space Programme | ✗ | ✓ | ✗ | 查询漂移：补检查询变成“地图图题/地理地图”，第二轮未带回 p18 组织架构文本；上下文仅用 7923/20000 字符；页 0/1 |
| 000021 | text | 2015-2016 | ✓ | ✓ | ✓ | 裁判正确（pred `2015-16`） |
| 000022 | list | 8 项遥感应用（Agricultural Drought、Forest Fire…） | ✓ | ✓ | ✓ | 裁判正确 |
| 000023 | text | National Atmospheric Research Laboratory | ✓ | ✓ | ✓ | 确定性精确匹配 |
| 000024 | text | Space Science & Planetary Exploration Satellites. | ✗ | ✗ | ✓ | 裁判正确；v7/v8 错 |
| 000025 | integer | 19 | ✗ | ✗ | ✗ | 计数：两轮并集覆盖 13/19，始终缺 DECU/LEOS/MCF/NRSC/NE-SAC/IIST；bm25 占 16,981/20,000 字符挤掉 full_scan；页 5/10 |
| 000026 | integer | 10 | ✗ | ✓ | ✓ | 确定性整数正确；v7 错 |
| 000027 | text | Basic flat & layered maps | ✓ | ✓ | ✓ | 确定性精确匹配 |
| 000028 | text | https://w.wiki/6gb | ✓ | ✗ | ✓ | 确定性精确匹配；v8 错、v9 回正 |
| 000029 | integer | 9259 | ✓ | ✓ | ✓ | 确定性整数正确 |

汇总：v9 通过 19 题（000000、000001、000003、000004、000005、000007、000008、000009、000010、000013、000016、000021、000022、000023、000024、000026、000027、000028、000029），未通过 11 题。

### 14.3 未通过 11 题归类

| 类别 | 题号 | 数量 | 性质 |
|---|---|---|---|
| 图内信息未被 OCR 保留 | 000006、000014、000015、000017、000018、000019 | 6 | 列归属／颜色映射／图形语义缺失；模型已按 partial 如实说明缺口，调提示词或加预算无效 |
| 计数题 | 000011、000012、000025 | 3 | 000011 Reviewer 对资产清单要求过严；000012 来源注记→图表归属靠语义；000025 `full_scan` 预算与结构缺口；属“计数需逐段通读”的能力边界 |
| 口径选择 | 000002 | 1 | 检索与上下文到位，选了相近指标的另一张表 |
| 补检查询漂移 | 000020 | 1 | 随机性回退，v8 曾通过 |

### 14.4 下一步：扩样 116 题（9 份新文档）

脚本已写好：`var\exp116\run-exp116.ps1`（位于 gitignore 的 `var\`，已有产物自动跳过，可重复执行）：

```powershell
powershell -ExecutionPolicy Bypass -File var\exp116\run-exp116.ps1
```

- 覆盖 9 份新 PDF（`8dfc21…` 18p/12q、`afe620…` 20p/17q、`e79deb…` 17p/18q、`ecommerce…` 28p/12q、`PIP_Seniors…` 27p/12q、`measuring…` 25p/12q、`RAR.pdf` 28p/9q、`germanwings…` 23p/16q、`NYU_graduate.pdf` 30p/8q），合计 **116 题 / 216 页**。
- 机器与口径：解析沿用 `config\parser.json`（GPU，须用 `.venv-ocr` 的 Python，`.venv` 没有 `paddlex`）；切块前先跑 `classify_headings.py --mode native` 生成 `headings.jsonl`（`chapter_tree` 强制要求 `--predictions`）；导出必须**一次批量**传 `--input var\mmlong-exp-116\chunks`（批次内跨文档复用同向量），不要逐篇导出——逐篇导出时相同文本（如 `asset inventory: page 1; type image; caption: none`）在不同进程中会有 float 级差异，合并报 `merge_conflicting_vector_content`。导出参数 `--producer chapter_tree --asset-inventory --model models\bge-small-zh-v1.5`，与 v9 冻结口径一致；解析预计 2.5–4 小时（GPU）。
- 任务集：`outputs\eval\mmlong-exp-116\tasks.jsonl`；索引：`var\mmlong-exp-116\unit-index`（独立目录，不混入 v16）。
- 索引建好后的运行命令（输出目录必须是新的空目录）：

```powershell
.venv\Scripts\python.exe scripts\eval\run_xiaorag.py `
  --tasks outputs\eval\mmlong-exp-116\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-exp-116\manifest.json `
  --index var\mmlong-exp-116\unit-index `
  --output-dir outputs\eval\mmlong-exp-116-v1-run `
  --principal group:engineering `
  --accept-quality unknown `
  --direct-plan `
  --base-url https://api.deepseek.com/v1 `
  --model deepseek-flash `
  --max-replan-rounds 1 `
  --max-refill-rounds 2 `
  --max-top-k 20 `
  --max-candidate-k 50 `
  --max-context-budget-chars 20000 `
  --evidence-view-chars 20000 `
  --max-model-tokens 400000 `
  --max-model-calls 12 `
  --max-search-calls 24 `
  --planner-max-tokens 2400 `
  --reviewer-max-tokens 16384 `
  --answer-max-tokens 8192 `
  --concise-answers
```

评分与裁判（`--runs` 必填，输出目录须为新空目录）：

```powershell
.venv\Scripts\python.exe scripts\eval\score_run.py `
  --tasks outputs\eval\mmlong-exp-116\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-exp-116\manifest.json `
  --runs outputs\eval\mmlong-exp-116-v1-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-exp-116-v1-score `
  --top-k 10

.venv\Scripts\python.exe scripts\eval\judge_answers.py `
  --tasks outputs\eval\mmlong-exp-116\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-exp-116\manifest.json `
  --runs outputs\eval\mmlong-exp-116-v1-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-exp-116-v1-judge `
  --base-url https://api.deepseek.com/v1 `
  --model deepseek-flash `
  --judge-max-tokens 8192
```

扩样目的：确认 30 题上观察到的错误结构（图内信息 6/11、计数 3/11、口径 1/11、查询漂移 1/11）是否在新文档上复现，而不是在 30 题上继续逐题打补丁。

## 15. 扩样 116 题首轮结果（2026-12-19）

### 15.1 口径与产物

- 任务：`outputs\eval\mmlong-exp-116`（116 题 = 80 可回答 + 36 unanswerable；9 份新文档、216 页；任务集哈希 `0937e100…`）。
- 索引：`var\mmlong-exp-116\unit-index`（chapter_tree＋asset-inventory，9 篇、971 单元、369 parent、2121 检索记录、862 asset）。
- 运行参数与 §7.2 v9 完全一致（`direct-plan`、replan 1、top_k 20、context 20000、model 预算 400k、reviewer 16384、answer 8192、deepseek-flash）。
- 产物：`outputs\eval\mmlong-exp-116-v1-run`、`mmlong-exp-116-v1-judge`、`mmlong-exp-116-v1-score`。
- 消耗：约 8.96M tokens（均值 77k/题，30 题 v9 为 59k/题）；`errors=1`（000370）。
- 构建注意：解析须用 `.venv-ocr`；切块前须 `classify_headings.py --mode native`；导出必须一次批量跑（逐篇导出会因浮点差异触发 `merge_conflicting_vector_content`）。

### 15.2 总览与 30 题对照

| 指标 | 30 题 v9 | 116 题 v1 |
|---|---|---|
| 通过（确定性正确或裁判 correct） | 19/30（63.3%） | 59/116（50.9%） |
| 其中可回答题 | 17/28（60.7%） | 36/80（45.0%） |
| 其中 unanswerable | 2/2 | 23/36（63.9%） |
| deterministic_answer_accuracy | 0.30 | 0.3707 |
| answer_score_mean | 0.384 | 0.4062 |
| judge correct / incorrect | 10 / 10 | 16 / 32（decided 53） |
| semantic_accuracy_on_decided | 0.565 | 0.396 |
| page_recall_at_k | 0.75 | 0.776（97/125） |
| complete_page_recall_at_k | 0.741（20/27） | 0.747（59/79） |
| errors | 0 | 1 |

分型通过（116）：integer 15/35、text 7/19、list 9/14、number 5/12、unanswerable 23/36。
证据源通过：Pure-text 15/23、Table 13/24、Figure 8/25、Chart 2/12、Generalized-text(Layout) 2/7。
文档类型通过：Financial report 12/17、Tutorial 8/12、Research report 18/40、Guidebook 6/12、Brochure 4/8、Academic paper 4/9、Administration 7/18。

结论：整体数字下降主要来自样本构成（31% 是 unanswerable，30 题只有 2/30；int 计数题 35 道 vs 7 道；Chart/Figure/Layout 占比更高），**可回答题 45.0% vs 60.7% 才是同类比较**；检索侧持平略好。

### 15.3 失败结构（57 题）

**A. 可回答题失败 44 题**

| 失败形态 | 题数 | 说明 |
|---|---|---|
| partial / 证据不足 | 26 | 26 题全部 0 分；其中 21 题证据源含 Figure/Chart/Layout（图内信息读不到：caption none、颜色映射、图中人数、图表标题、bbox 等）；非视觉来源 5 题：000227/000229（表格缺口）、000507/000517/000519（代码/表格映射缺失） |
| 答错 | 18 | 计数/聚合错 9（000219、000225、000378、000396、000422、000514、000515、000738、000904）；数值/单位错 4（000380 ×100、000416、000527、000373 “Not higher — 155.98 lower” 被判错）；日期格式错 1（000739：证据 OCR 正确“24th of March 2015”，模型写成 2015-05-24）；是非/实体错 2（000734、000446） |
| 运行错误 | 1 | 000370：`chat_answer_references_evidence_outside_current_context`（Reviewer 已算对 Mr. S.V. Shanbhag，回答器引用了不在本轮 context 的 evidence_id）；可把该契约错误加入 Answerer 重试 |

**B. unanswerable 失败 13 题**

| 形态 | 题数 | 题号 |
|---|---|---|
| 实质拒答但未命中 `_UNANSWERABLE_MARKERS` | 2 | 000729（"does not state … cannot be determined"）、000908（"无法根据提供的证据确定…"）→ 评分漏判，非模型错 |
| 前提不符仍按最接近的证据作答 | 9 | 000220/000224/000226（问 2020/2022，报告是 2013）、000384（问 2018，文档是 2016）、000400（HAQ vs MQA）、000906（NTU vs NYU）、000374/000447/000388 属同类或证据未见末页 |
| clarify | 2 | 000395（Florida Department of Science 不存在）、000510（"geographic markers" 指代不明） |

注意：11/13 的 unanswerable 失败是 Reviewer 判了 `ready`（模型常已在回答里点出"不是 2020"，却仍把 2013 的数字答了出来）；2 题是 clarify。即 Reviewer 目前没有**前提核对**环节。

**C. Reviewer 决策与最终通过的关系（关键结构）**

| Reviewer 结果 | 可回答题 | unanswerable |
|---|---|---|
| `ready` → answerer 作答 | 36/53（68%） | 0/11（全部失败：9 前提不符 + 2 标记漏判） |
| `replan_budget_exhausted` → partial | 0/18 | 15/15 通过 |
| `no_new_evidence_progress` → partial | 0/4 | 3/3 通过 |
| `reviewer_impossible` → partial | 0/4 | 5/5 通过 |
| `clarify` | — | 0/2 |

即：可回答题只有 Reviewer 判 `ready` 才可能得分（68%），另外 27 题死在 partial；unanswerable 的分数全部来自 partial/impossible。两者是同一枚硬币，调"多答/少答"会互相抵消，**优先做前提核对（把前提不符的 ready 变成 impossible）与拒答标记补全**，不改变 ready 的作答率。

### 15.4 下一步建议（按性价比）

1. **拒答标记补全**（0 成本）：`_UNANSWERABLE_MARKERS` 增加 `does not state / does not mention / cannot be determined / cannot be confirmed / not provided / 无法根据 / 未提及 / 未提供 / 不能确定`；预计 +2（000729、000908）→ 61/116。`clarify` 在 `should_reject` 题是否算拒答需单独决策（+2）。
2. **Reviewer 前提核对**（提示词）：问题里的年份/机构名/章节名与文档明确写的不一致时判 `impossible`（或要求拒绝），不得用最接近项顶替；Answerer 同款一句。潜在 +7~9 题（59→66~68），需 A/B 防误杀。
3. **图内信息进上下文**：26 个 partial 中 21 个是 Figure/Chart/Layout；Chart 2/12、Figure 8/25、Layout 2/7 仍是最大一堵墙，与 30 题结论一致；这是唯一能成片拿回 Figure/Chart 类题目的方向。
4. **计数/算术题**：integer 15/35；错误多为跨行求和、百分数换人数、单位错（000219/000225/000380/000527）。可在回答器要求"先列算式再给整数"，或让 Reviewer 对计数题要求完整表格行。
5. **000370 类契约错误重试一次**：Answerer 引用越界时按空响应同样路径重试，避免整题降级为 error（1 题）。
6. 日期输出格式（000739）：在 `_answer_output_instruction` 里对日期类问题要求"按证据原文月份转写 YYYY-MM-DD"。

保留老结论：不要针对单题打补丁；每次改动换新目录重跑 116 + 30 两套对照。

### 15.5 图片/视觉相关失败归因（32 题）

口径：57 道失败中，证据源含 `Figure` / `Chart` / `Generalized-text (Layout)` 或标签含 `visual_evidence` / `cross_modal` 的共 32 题；按主因一题记一类（次要原因括注）。32 题之外还有 25 题属纯文本/表格类失败。

| 主因 | 题数 | 占 32 视觉题 | 占 116 题 | 题号与依据 |
|---|---|---|---|---|
| **A1. 图内文字/数值 OCR 漏识或误识** | 8 | 25.0% | 6.9% | 000412（p4 eBay 标题 OCR 成 "Buffalo err... to"，原文 milk giving black young buffalo 20 liter per day；且 p4 未进上下文）、000413（全篇无 330 million，p15 "45% of Indians" 与年份脱钩）、000526（#WednesdayWisdom/Target 推文卡片只出 REUTERS/4 79 3/O，全篇无 Wednesday）、000527（p20 学历 OCR 成 GRADUATE 22% / HS 10%，gold 62 反推 52% 被误识成 22%）、000530（p20 收入分布整块未 OCR，全篇只有 p15 提 75k）、000732（p19 折线图只出 11 个时间刻度，无 200,000 与各点数值）、000736（全篇无 blog 字样，p18 只有 Twitter 段）、000738（p13 第三张 Lufthansa.com 截图 OCR 退化为 8219 字 "Peg" 重复乱码，官网实例数 4 被数成 3） |
| **A2. OCR 有字但结构/归属被压平** | 3 | 9.4% | 2.6% | 000221（p16/p17 表格男值渲染成 `\(65^{b}\)` / `\(53^{b}\)` 数学上标，模型没认出 65-53=12）、000416、000418（p12 图表 `$11 Billion` / `$43 Billion` 总计标签与 2014/2018 年份脱钩：模型把 4.5+6.5=11 当成 2018，实际 gold 3.91=43/11、gold 399 million 对应 2014） |
| **B. 视觉语义/属性（OCR 再准也无解，需 VLM/原图）** | 7 | 21.9% | 6.0% | 数人数/动物 4：000389（封面 12 人）、000390（p1 图无猫=0）、000423（Pioneers+封面 12 人）、000910（p18-19 图 9 人），图块 OCR 均 0~1 字且 caption none；数图片实例 1：000452（两幅可视化共 8 张图）；颜色属性 2：000393（红字 top2，文本表示无颜色）、000730（Lufthansa logo 前 90 分钟 yellow / 后黑白，全篇无 yellow） |
| **C. 检索/上下文覆盖（非 OCR）** | 7 | 21.9% | 6.0% | 000385（p5 图块 OCR 完整含 STRATEGIC PRIORITY AREAS/STRATEGIES/OBJECTIVES，p5 未进上下文）、000391（p12 图块含图题 Leadership, Workforce and Infrastructure，上下文是 p9）、000398（附录 A–E 全部 OCR 正常，p7/p17 未进上下文只看到 B–E）、000378（全文 6 图，上下文只有 p2/3/13 的 5 图）、000446（p8 OCR 有 Mercedes-Benz E-Class Sedan，上下文只有 p21 Aston Martin 图）、000448（p7 图块 OCR 含 bbox1/2/3，上下文只注入了该图 asset inventory 没注入图块正文）、000225（n=1,526 的 p16 未进上下文，p4 仅 71%+11% 的文字） |
| **D. 模型/口径/金标（非 OCR）** | 7 | 21.9% | 6.0% | 000219（p6 完整给出 41/32/27% 与 n=6,010，应 0.68×6010=4087，答 1038）、000229（与 000221 同题 gold=73.0，实为 12.0，金标错误）、000450（gold 0：全篇无 GPT-4o，模型答"无法确定"未答 0）、000511（p17 正文已写 "orange Start new search button"，上下文已含该段，模型只看图 caption）、000515（上下文 5 个视频条目齐全，答 4）、000734（文本"前 60 分钟未变/前 120 分钟改黑白" → gold yes，语义争议）、000735（同页有 "first 4 hours" 与图注 "Hour 3"，gold 3，模型选 4） |

结论：

- **OCR 亲锅只有 11/32 题（A1+A2），占全部 116 题 9.5%、占 57 题失败 19.3%。** 其中纯"没认出字/数"的 8 题（多为截图/信息图小字与图表数值），"出了字但结构归属丢了"的 3 题。
- 剩下 21 题不是 OCR 文本质量能解释的：7 题需要视觉语义/颜色属性（OCR 原则上看不了照片里几个人、logo 什么颜色），7 题是图所在页/图块正文没进上下文，7 题是模型算术、计数、取错依据或金标本身有错。
- 因此"图进上下文"的收益上限要注意：把 OCR 文本加重/换更准的 OCR 只能打 A 类 11 题；B 类 7 题要靠真 VLM 读图或图像检索；C 类 7 题靠检索把整页/图块正文带进上下文（例如 000385/391/398/446/448 的 OCR 文本其实完全正确，只是没被检索到）。
- 待复核页（检视器里下拉框显示的 hash 文档名 + 页内「第 N 页」）；检视器已支持 `?doc=<document_id>&page=<页码>` 直达：

| 文档（检视器显示名） | 重点页（题号） |
|---|---|
| `doc_5fa4ee23d4afce77` | [第 16 页](http://127.0.0.1:8765/?doc=doc_5fa4ee23d4afce77&page=16)（000526）、[第 20 页](http://127.0.0.1:8765/?doc=doc_5fa4ee23d4afce77&page=20)（000527、000530） |
| `doc_95690c5ffcb79ac5` | [第 4 页](http://127.0.0.1:8765/?doc=doc_95690c5ffcb79ac5&page=4)（000412）、[第 8 页](http://127.0.0.1:8765/?doc=doc_95690c5ffcb79ac5&page=8) / [第 15 页](http://127.0.0.1:8765/?doc=doc_95690c5ffcb79ac5&page=15)（000413）、[第 12 页](http://127.0.0.1:8765/?doc=doc_95690c5ffcb79ac5&page=12)（000416、000418） |
| `doc_ee57d05f6595db78` | [第 8 页](http://127.0.0.1:8765/?doc=doc_ee57d05f6595db78&page=8)（000730、000734）、[第 13 页](http://127.0.0.1:8765/?doc=doc_ee57d05f6595db78&page=13)（000738）、[第 14 页](http://127.0.0.1:8765/?doc=doc_ee57d05f6595db78&page=14)（000735）、[第 18 页](http://127.0.0.1:8765/?doc=doc_ee57d05f6595db78&page=18)（000736）、[第 19 页](http://127.0.0.1:8765/?doc=doc_ee57d05f6595db78&page=19)（000732） |
| `doc_3f91c5e4d344b836` | [第 4 页](http://127.0.0.1:8765/?doc=doc_3f91c5e4d344b836&page=4)（000225）、[第 6 页](http://127.0.0.1:8765/?doc=doc_3f91c5e4d344b836&page=6)（000219）、[第 16 页](http://127.0.0.1:8765/?doc=doc_3f91c5e4d344b836&page=16) / [第 17 页](http://127.0.0.1:8765/?doc=doc_3f91c5e4d344b836&page=17)（000221、000229） |
| `doc_750803882bff49b1` | [第 1 页](http://127.0.0.1:8765/?doc=doc_750803882bff49b1&page=1)（000389、000390）、[第 5 页](http://127.0.0.1:8765/?doc=doc_750803882bff49b1&page=5)（000385、000393）、[第 7 页](http://127.0.0.1:8765/?doc=doc_750803882bff49b1&page=7) / [第 17 页](http://127.0.0.1:8765/?doc=doc_750803882bff49b1&page=17)（000398）、[第 12 页](http://127.0.0.1:8765/?doc=doc_750803882bff49b1&page=12)（000391） |
| `doc_91415838fe894044` | [第 7 页](http://127.0.0.1:8765/?doc=doc_91415838fe894044&page=7)（000448）、[第 8 页](http://127.0.0.1:8765/?doc=doc_91415838fe894044&page=8)（000446、000452）、[第 13 页](http://127.0.0.1:8765/?doc=doc_91415838fe894044&page=13)（000452） |
| `doc_ea743ef2d45c8c0a` | [第 2 页](http://127.0.0.1:8765/?doc=doc_ea743ef2d45c8c0a&page=2) / [第 3 页](http://127.0.0.1:8765/?doc=doc_ea743ef2d45c8c0a&page=3) / [第 13 页](http://127.0.0.1:8765/?doc=doc_ea743ef2d45c8c0a&page=13)（000378） |
| `doc_48b543fb85804b8f` | [第 1 页](http://127.0.0.1:8765/?doc=doc_48b543fb85804b8f&page=1) / [第 2 页](http://127.0.0.1:8765/?doc=doc_48b543fb85804b8f&page=2)（000515）、[第 17 页](http://127.0.0.1:8765/?doc=doc_48b543fb85804b8f&page=17)（000511） |
| `doc_eda4f5c3ae63c639` | [第 18 页](http://127.0.0.1:8765/?doc=doc_eda4f5c3ae63c639&page=18) / [第 19 页](http://127.0.0.1:8765/?doc=doc_eda4f5c3ae63c639&page=19)（000910） |

- 注：题目页码与 PDF 物理页存在偏移（`doc_750803882bff49b1` 约 +3：000385 问 page 2→证据第 5 页、000390 问 page 1→第 4 页、000391 问 page 9→第 12 页；`doc_48b543fb85804b8f` 000511 问 page 17→第 18 页/上下文第 17 页），也会干扰模型对"第 X 页"的定位。
