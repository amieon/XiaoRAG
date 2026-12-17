# MMLongBench-Doc 本地评测：运行命令、排错记录与当前结论

最后更新：2026-12-17。

本文记录当前 XiaoRAG 在 MMLongBench-Doc 前 30 题上的真实运行方式、已经发生的错误、对应修复和尚未解决的问题。它不是最终准确率报告，也不能用单元测试或前 3 题结果代替全量验收。

## 1. 当前可用基线与边界

当前推荐的 pilot 配置是：

```text
本地 BM25
→ 确定性 direct-plan 首计划
→ Reviewer 复核
→ 最多一次重规划
→ EvidenceAnswerer 简洁回答
→ eval-run.v1
→ 离线确定性评分＋人工语义复核
```

关键边界：

- 不需要 pgvector；本轮 `retrieval_backend=local_bm25`。
- `direct_plan=true` 表示首计划由代码确定性生成，不是完整 Agent 的 LLM 规划效果。
- Reviewer 和 Answerer 仍真实调用 DeepSeek，包含权限、质量、文档范围、证据覆盖和引用门禁。
- 前 3 题最新稳定配置为 `errors=0`、Page Recall 为 `4/4`、完整页组召回为 `3/3`；语义上前两条正确，第三条仍错选 `18–29`，不能写成 3/3 正确。
- 第三条暴露的 partial 过度自信问题已补充提示词约束，但尚未重新运行验证，不能提前宣称修复。
- 自然语言答案的严格精确匹配率不等于语义正确率。`human_review_required` 需要人工或单独定义的语义复核。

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
- `partial`：要求以“证据不足，无法确定”开头；比较、最高或排名问题未覆盖全部必要对象时，不得给出确定名次或唯一候选。

最后一条是**提示词约束，不是确定性的语义校验器**。是否真正减少 `18–29` 这类错误，必须重新跑模型并人工抽检。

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

## 4. 传统章节树与本地索引

当前使用 `native_fixed`，不再运行 Qwen 标题分类：

```text
run_parser
→ build_chunks_batch --structure-strategy native_fixed
→ export_retrieval_units --producer native_fixed
→ build_retrieval_index
```

切块已完成时，导出检索单元。以下变量仅为示例，输出目录必须是新的空目录：

```powershell
$buildRoot = "var\mmlong-dev-30-build-v10-visual"
$retrievalDir = Join-Path $buildRoot "retrieval"
$indexDir = Join-Path $buildRoot "unit-index"
```

```powershell
.venv\Scripts\python.exe scripts\offline\export_retrieval_units.py `
  --input "$buildRoot\chunks" `
  --security config\security.json `
  --producer native_fixed `
  --output "$retrievalDir" `
  --model models\bge-small-zh-v1.5 `
  --device cpu `
  --batch-size 16
```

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

## 5. pgvector 是否必需

本轮本地 BM25 评测不需要 pgvector，也不需要 `PGVECTOR_DSN`。

当前 pgvector／Milvus 只接受纯正文 dense。若索引含 `table-rows.jsonl` 或图题代理，导入可能明确报：

```text
pgvector_table_row_search_not_supported_use_local_dense
```

这是能力边界，不是数据库密码或安装错误。不要手工删除表格行记录来绕过，否则可能破坏向量行对齐并损失表格证据。后续 hybrid 应另建合规的纯正文实验索引，或扩展数据库检索能力，结果与 BM25 基线分开保存。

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
  --index "$buildRoot\unit-index" `
  --output-dir outputs\eval\mmlong-dev-3-bm25-direct-replan4096-run `
  --principal group:engineering `
  --accept-quality unknown `
  --direct-plan `
  --max-replan-rounds 1 `
  --max-refill-rounds 2 `
  --max-top-k 20 `
  --max-candidate-k 50 `
  --max-context-budget-chars 20000 `
  --evidence-view-chars 20000 `
  --max-model-tokens 160000 `
  --reviewer-max-tokens 8192 `
  --answer-max-tokens 1600 `
  --concise-answers
```

参数含义：

- `--accept-quality unknown`：显式允许未标质量的导出单元进入本次实验，不把它们改标为 `pass`；混合质量状态需重复传 `--accept-quality`。
- `--direct-plan`：首计划不调用规划 LLM，固定为单组 semantic 检索；`top_k` 直接用 `--max-top-k`（不再写死 10）。
- `--max-top-k 20`／`--max-context-budget-chars 20000`／`--evidence-view-chars 20000`：图题补上下文后的小表格块仍排在 12–18 名，三者要一起放大；Reviewer 的 `need_more` 补检固定按运行时上限执行。token 总预算也随之从 60000 提到 160000：20k 上下文下 Reviewer 两轮复核加回答单题已实测消耗 67k（80k 仍会在回答前触发 `model_token_budget_exceeded_before_call`）。
- 索引需用带视觉上下文的切块重建（`context_prefix` 里多了同页相邻的图题／表题／最近标题）；旧索引没有这段文字，放大预算也不会把金标表块拉上来。
- `--max-replan-rounds 1`：允许 Reviewer 在缺证据时生成并执行一次新计划；设为 0 曾导致正确补检请求被截断。
- `--reviewer-max-tokens 8192`：Reviewer 单次输出上限；`1600` 曾在复杂 review 上出现 `finish_reason='length'`，`4096` 在 `deepseek-flash` 开思考时也会被 reasoning 吃光、返回空 `content`（`chat_model_response_content_empty:finish_reason='length'`），所以留到 8192。
- `--answer-max-tokens 1600`：Answerer 单次输出上限。
- `--concise-answers`：启用按答案类型区分的简洁输出。

### 7.2 三十题 pilot

三题确认无系统错误后，仅替换任务和输出目录，其他参数保持一致：

```powershell
.venv\Scripts\python.exe scripts\eval\run_xiaorag.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-30\manifest.json `
  --index "$buildRoot\unit-index" `
  --output-dir outputs\eval\mmlong-dev-30-bm25-direct-replan4096-run `
  --principal group:engineering `
  --accept-quality unknown `
  --direct-plan `
  --max-replan-rounds 1 `
  --max-refill-rounds 2 `
  --max-top-k 20 `
  --max-candidate-k 50 `
  --max-context-budget-chars 20000 `
  --evidence-view-chars 20000 `
  --max-model-tokens 160000 `
  --reviewer-max-tokens 8192 `
  --answer-max-tokens 1600 `
  --concise-answers
```

每次修改模型、质量范围、检索预算或提示词后都必须换一个新输出目录，不能续跑旧实验。只有完全相同的冻结配置才能追加 `--resume`。

运行产物：

```text
runs.jsonl          每题 eval-run.v1
run-manifest.json   冻结配置、任务哈希、索引指纹、完成数与错误数
turns\              原始计划、TaskContext、reviews、回答与错误
```

`runs.jsonl` 会从预测文本中移除 `[ev_...]` 引用标记，原始 turn 保留完整回答。

## 8. 离线评分与人工复核

以三题为例：

```powershell
.venv\Scripts\python.exe scripts\eval\score_run.py `
  --tasks outputs\eval\mmlong-dev-3\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-3\manifest.json `
  --runs outputs\eval\mmlong-dev-3-bm25-direct-replan4096-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-dev-3-bm25-direct-replan4096-score `
  --top-k 10
```

三十题使用对应的 `mmlong-dev-30` 任务和运行目录即可。评分不调用模型，修复评分逻辑后可换一个新评分目录免费重评。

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

`score_run.py` 的 `answer_score_mean` 对自由文本只做精确匹配，正确复述也会落进 `human_review_required`。需要自动看语义正确率时，在评分之外再跑 `judge_answers.py`：

```powershell
.venv\Scripts\python.exe scripts\eval\judge_answers.py `
  --tasks outputs\eval\mmlong-dev-30\tasks.jsonl `
  --task-manifest outputs\eval\mmlong-dev-30\manifest.json `
  --runs outputs\eval\mmlong-dev-30-bm25-direct-replan4096-run\runs.jsonl `
  --output-dir outputs\eval\mmlong-dev-30-bm25-direct-replan4096-judge `
  --judge-max-tokens 4096
```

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

保留这些目录用于失败分析，不覆盖、不拼接。最终报告应固定一组配置重新跑完整目标集，而不是从历史目录里挑最好数字。

## 11. 当前三个典型问题

### 11.1 000000：重规划有效

初次 Reviewer 正确指出没有 `5%` 类别，并生成针对 chart／topline 的补检查询。`max_replan_rounds=0` 时无法执行；改为 `1` 后，Answerer 成功输出：

```text
5% say their children will be less well off financially than they themselves are.
```

这与金标准 `Less well-off` 语义一致，但不是严格字符串相等。

### 11.2 000001：正常证据链

最终引用包含第 19 页，回答 `Latinos interviewed by cellphone`，语义正确。附加人数解释导致严格精确匹配不得分。

### 11.3 000002：Reviewer 正确，Answerer partial 越权

Reviewer 明确说只有 18–29 的增幅，其他子群体基线缺失，因此 `need_more`。Answerer 却输出 18–29，未说明无法确定。这是 partial 回答约束失败，不应归因于 Reviewer。

同时，包含 `some college +20` 的证据曾在 TaskContext 出现，但最终没有成为回答依据，说明还需审计 Context 保留与最终引用，不能只归因于模型能力。

## 12. 尚未完成的工作

1. **图表数据构建**：正确页中的图内数值可能未进入知识正文；提高 Context 不能凭空生成这些值。
2. **三级证据保留审计**：分别计算 BM25 retrieved、TaskContext evidence、Answerer evidence_ids 的金标准页／单元保留率。
3. **保存最终 evidence view**：目前原始 turn 有 TaskContext 和 reviews，但还需要更方便地区分 Reviewer 之前的预算裁剪与 Answerer 自己选错证据。
4. **partial 过度自信验证**：新提示词尚未跑三题回归；需要确认不再把唯一可见候选写成第一名。
5. **自然语言语义复核**：完成 30 题人工复核，分别报告确定性匹配与人工语义正确率。
6. **完整 Agent 规划评测**：direct-plan 是检索／回答基线，完整 LLM 规划器仍有独立错误率需要报告和改进。
7. **hybrid 对照**：尚无 pgvector dense＋BM25 的有效结果，不得把当前 BM25 baseline 写成 hybrid。
8. **扩大样本**：前 3 题稳定性不能外推到 30 题，更不能外推到全量 1082 题。

## 13. 复现纪律

- 原始数据只读；所有导入、解析、运行、评分使用新的空目录。
- API key、DSN 不进入命令参数、脚本、清单或 Git。
- 不把 `errors=0` 当作回答正确，也不把 Page Recall 当作 Unit Recall 或回答正确率。
- 不把 direct-plan 结果冒充完整 Agent 效果，不把 BM25 结果冒充 hybrid。
- 不用子串包含或编辑距离阈值直接宣布自然语言答案语义正确。
- 不静默接受未知 ID、缺失块、旧索引、陈旧检查点、越权证据或失败运行。
- 每次改动后保留失败目录和运行清单，真实记录哪些指标改善、哪些退化。
