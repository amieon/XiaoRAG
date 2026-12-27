# MMLongBench-Doc 实验全记录与交接文档：v4 → 交付切片 → Holdout-100 首轮 A/B

> **用途**：上下文压缩或换新会话后，**先读这一份文档**即可恢复全部关键上下文（实验数据、目录路径、git 状态、开关含义、踩坑记录、文献依据、用户红线、下一步计划）。
> 记录时间：2026-12-27 03:10 之后（2026-12-27 15:30 更新代码状态）。相关细粒度文档（可选读）：
> - **【最新实现】v6.1 修复包（`review_handoff` + 可选 `promotion_verify` + 显式页码优先选页 + 契约补丁）实现与 0 API 验证（pytest 1047 全绿）**：`docs/v61免费修复包实现与0API验证-2026-12-27.md`
> - **v6fix 完整包 exp-116 首轮在线结果逐题复盘（overall_acc 54.49%→56.23%，含 UNA/上浮/reason 断层归因）**：`docs/v6fix-exp116完整包首轮结果逐题复盘与下一步方案-2026-12-27.md`
> - v6fix 完整包（批次 1 + 选项 A）实现、0 API 验证数据与一键跑批命令：`docs/v6fix完整包第二批实现与0API验证-2026-12-27.md`
> - v6fix 第一批纯代码修复实现与 0 API 回放验证（已由用户提交进 `7ce356c`）：`docs/v6fix第一批纯代码修复与0API回放验证-2026-12-27.md`
> - **38 道非满分题全面失因解剖（逐题翻原文+追代码行，0 API 离线核实）**：`docs/Holdout100-失分根因全面解剖-2026-12-27.md`
> - 逐题复盘明细（14 道 A/B 变动题）：`docs/Holdout100-首轮AB结果逐题分析-2026-12-27.md`
> - 方案与文献设计：`docs/Holdout100与v5改进包实验方案-2026-12-27.md`
> - v3 历史记录：`docs/评测-MMLongBench-116题-v3实验记录.md`

---

## 0. 一页速览（TL;DR）

- **v6.1 修复包已实现待跑（2026-12-27 16:50 状态）**：HEAD 为 **`24c70d4`**（选项 A/v6fix 已由用户提交），工作区未 commit 的改动即 v6.1：`--review-handoff`（默认 off，跑批脚本默认 on，审稿 reason 摘要进回答器，0 调用）、`--promotion-verify`（默认 off，仅在上浮候选加 1 次短核验，拒绝时落无数字自然语言 `partial` 而不写 `error` 以避免 `run_error` 0 分）、`candidate_pages` 内显式页码优先选页与窄范围不塞无关页、审稿目标页卡片 `priority_ids` 恢复、契约补丁（Apple Inc. 防主体顶替/缺失≠0/数量裸整数）。全量 pytest **`1047 passed`**，`run_v6fix_exp116.py` 默认 tag 已改为 `v61-free-exp116-v1`（免费包），`--promotion-verify on --tag v61-verify-exp116-v1` 跑含核验版。跑批期间不要改 `src/`。
- **v6fix exp-116 首轮在线已跑完（2026-12-27 16:16 用户跑完并贴回，0 报错）**：v6fix `overall_acc` **54.49% → 56.23%（+1.74 pp）**，严格满分率 `49.14% → 51.72%`（57→60 题），单页 +7.14 pp、跨页 +5.23 pp、Table +4.96 pp；但 **UNA 拒答 69.44% → 61.11%（25/36→22/36，-8.33 pp）**、Chart -4.76 pp。calls 351→307，tokens +7.66%。涨 16 题（+15.14 分）降 14 题（-13.12 分）。四大根因：① `strict_image_citation` 把“引用交付页文本锚点 ID”当“引图证据”，放行了 3 道拿替代年份/指标硬答的 UNA（`000222` 用 2013 的 37 减 14 答 23、`000419` 用 2016 的 584.02M 答 50B 年、`000737` 拿 tweets 5 答 blogs）；17 次上浮中 `000512` 的 +1 分实为抽取器把错误硬答 `Search for Students` 误抽成 `Not answerable` 送的。② **审稿 `reason` 从未传给回答器**（`answering.py` payload 只有 `question/answer_mode/evidence/gaps`）：`000373` 审稿已算对 `155.98` 回答器却答 `262.03`，`000222` 审稿警告无 2022 数据回答器不知情。③ 审稿 `ready` 硬条件误配：`000369` Apple Inc. 拿了别家公司工厂、`000727` 拿 Airbus 当 Boeing 算 19、`000729` 未列出当 0、`000392` 拿印刷页 10 章节标题顶替图题。④ 页范围计数题 `000907`/`000910` 因卡片被挤出审稿视图导致 Final Open 裁剪图 4→0，交付又没按题面 `Pages 25-28`/`18-19` 选页。改进方案详见顶部复盘文档（审稿交接 `review_handoff`、显式页码优先选页、契约补丁均 0 额外调用；可选 `--promotion-verify` 只在 17 次上浮时核验，几毛钱量级）。当前代码与 v6fix 跑完时一致（选项 A 代码是否已被用户 commit 以 `git status`/`git log` 为准）。
- **此前代码状态（2026-12-27 15:30 记录）**：HEAD 为 **`7ce356c`**（用户已提交批次 1 与失因解剖文档）。工作区现有**未 commit 的“选项 A”完整 v6 包改动**：新增 `--page-hint-mode soft_union`（序数页识别 + 前置页直取 + 取消位置页码硬封杀）、`--delivery-page-mode candidate_pages`（实体/跨页表选页 + 预算外溢已接受行恢复 + 封面直取 + 锚点同步入视图 + `printed_page_numbers` 透传）、`--eval-contract-v2`（去强制人数换算、百分点纯数字、短标签零后缀、多并列项数组、补检拆短且不带位置页硬过滤），全部默认 `hard`/`legacy`/`False` 可复现旧行为；付费在线验证**尚未跑**，跑批脚本为 `scripts/eval/run_v6fix_exp116.py`（默认 `--tag v6fix-full-exp116-v1` 只跑 v6fix 一臂复用 v4 基线 `overall_acc=54.49%`）。详见 `docs/v6fix完整包第二批实现与0API验证-2026-12-27.md`。压缩上下文后先跑 `git status --short` 复核。
- **全量单测基线**：当前工作区（含选项 A 新增 11 项测试）实测 **1039 passed, 1 skipped, 6 xfailed, 42 subtests passed**（HEAD `7ce356c` 含批次 1 时为 1028 passed；最早 `ea488a3` 基线为 1011 passed）。跑在线批期间不要改 `src/` 文件（`chat.py` 循环内有动态 import）。
- **v6fix 离线预验证关键数字（0 API，非在线模型得分）**：① 检索：Holdout `000237`/`000238` 在 `hard` 下完全没搜到金标物理页 3，`soft_union` 经 `page_direct` 把页 3 正文送进模型视图；`000240` 在 `hard` 下 0 条人口表行可见，`soft_union` 把地图页 11 和含 `1,862` 的页 17 表格行同时送进视图。② 选页交付回放（对照 Holdout B 非满分 ANS 33 题最终桌上整页）：金标页召回 `34/87 (39.08%) → 40/87 (45.98%)`，金标页全在桌面的题数 `13/33 → 16/33`（`000312` 桌上页从 `[1,4,5,6]` 变 `[31,32,33,38]`，`000480` 封面页 1 上桌，`000994` 页 22 上桌）。③ 官方 `eval_score` 静态验算：纯数字 `35`/`29`/`19` 对 `'35%'`/`'29%'`/`'19%'`(`Float`) 均 1.0，`percentage points` 写法 0 分；`4G connectivity` 对 `'4G'` 0 分、`about 150k` 对 `'150k'` 0 分；`000238` 官方金标字符串带单引号方括号 `"['combshj@unk.edu']"`，干净正确邮箱只得 0.7895 部分分（基准标注噪音，写论文误差分析用）。
- **后续深度失因解剖（2026-12-27 下午补记，0 API）**：38 道非满分题已逐题翻原文、核 `task_contexts` 与最终 `answer_view` 行构成、追源码行号完成全面审计，详见 `docs/Holdout100-失分根因全面解剖-2026-12-27.md`。要点修正与深化：
  1. A/B 实际同时改了 **3 个 frozen 开关**（`condition_fidelity_prompt`、`answer_context_page_delivery` 从 `conservative_append`→`conservative_append_all`、`constraint_gate`），因此单臂净增益不能全部归给某一个开关；但 `000363` 可直接归到“how many people 必须换算人数”规则误伤（审稿已 `ready` 仍被降级拒答，金标本是 `29%`）。
  2. **`000240` 的主因不是“严格 grounding 拒答”，而是页码硬过滤 + 补检分组差异**：两臂第 0 轮都被 `Page 3` 硬过滤在物理页 {3,11}，而 `1890 | 1,862` 人口表在**第 17 页**；A 补检发了 2 个 `new_evidence_groups`（第 2 组无页过滤）拿到 p17 答对，B 补检只有 1 组且保留 `page 3` 触发 `page_hints=[3]`，两轮锁死在同一批 7 条单元。
  3. **更大的共性主病灶（A/B 共享代码）**：`asset_inventory` 在 `_evidence_priority` 里被硬编码为 tier 0 排在正文前，导致视图被 `"asset inventory..."` 卡片塞满（多题回答视图 **100% 是 asset 卡片、0 条正文**）；另有引用校验失败覆盖正确答案（2 题）、`promoted_by_vision` 把 partial 硬答放行（3 道 UNA 失分）、`percentage points` 触发 `Float` 解析 0 分（2 题）及可实证的基准金标噪声（如 `000857` 原文只有 10 个案例金标写 11、`000305` 查表为 3.80 金标写 2.92）。
- **早期两条阶段性观察（保留作历史对照，细因以上面深度解剖为准）**：
  1. **整页原图交付方向有价值、调用次数零增长**（两臂均 310 次，B token +14.1%），但两臂还同时改了条件保真提示词与年份门控，单开关净增量需后续单变量 A/B 确认。
  2. **过拟合旧 116 题的窄提示词规则在新题上反噬**：如“问 how many people 给百分比必须换算成人数”害 `000363` 误拒（丢 1 分，并参与 `000353` 错答）；而窄年份代码门禁 `year_consistency` 在新 100 题上**全程 0 次触发**。

---

## 1. 评分协议与不可逾越的红线

### 1.1 评分口径（所有横向对比必须声明）
- 我们用的官方分：官方评分规则（`datasets/MMLongBench-Doc/eval/eval_score.py` 的 `eval_score`）+ **替代抽取器 `deepseek-flash`**（`base_url=https://api.deepseek.com/v1`）。
- 所有 `official_summary.json` 里都有 `protocol_meta.extractor_is_official_default_gpt4o: false`。**它不是官方默认 GPT-4o 抽取器的分数**，论文或对外报告里必须写明“官方规则分 + deepseek-flash 抽取器”口径。
- **指标口径提醒（官方 `eval_acc_and_f1` 源码口径，`src/evaluation/official_mmlong.py` `_acc`）**：`overall_acc` 以及 `single_page / cross_page / Table / Chart` 里的 `accuracy` **全部是 `sum(score)/n` 的“平均得分”，不是通过率**（`Str`/`List` 的 ANLS 可以拿 0~1 小数部分分，如 `0.5238`）；而且各子集分母是各自的题数（本批单页 41、跨页 37、UNA 22、Table 16、Chart 25，且证据来源标签非互斥）。只有 `strict_full_score_rate` 才是整数满分题数占比（Arm A `58/100=58.00%`，Arm B `62/100=62.00%`）。UNA 因无部分分，`mean_acc == strict_full_rate`（`15/22`、`17/22`）。注意 Table 均分 0.75→0.7202 的背后严格满分题数其实是 `12/16 → 11/16`（少 1 道满分、部分分补回均分）；Chart 是实打实满分 `13/25 → 15/25`。
- 论文对照坐标（judge 口径或官方 GPT-4o 口径）与我们的数字存在抽取器差异（KnowForge 实测换 judge 浮动约 2~3 分），横比时只能作参考坐标，不能说严格同条件超越。
- `runs.jsonl` 的 `status="error"` 在 `src/evaluation/official_mmlong.py` 中直接按 `run_error` 记 **0 分**且不调用抽取器；`answered / partial / impossible` 都会把 `prediction`（去引用文本）交给抽取器抽成数值/短语/列表/`Not answerable`/`Fail to answer` 后算分。

### 1.2 工程与伦理红线（用户硬性要求 + 项目纪律）
- **不替用户花付费 API 的钱**：工具 shell 里没有 `XIAORAG_LLM_API_KEY`。所有在线跑批命令由用户自己在设好 key 的 PowerShell 里执行（离线 `pytest`、本地 GPU 解析、bge-m3 索引、离线评分和只读复盘可以放开做，均 0 API）。
- **绝不执行 `git add` / `git commit` / `git push` 等 git 写操作**：只给 `git add` 文件清单和 commit message 文本，由用户自己敲（或改）。不打印 API key。
- **禁用 Agent 子代理工具**（用户环境明确约束）。
- **Windows PowerShell 执行策略 AllSigned**：用户的机器拒绝运行 `.ps1` 脚本（未签名报错），所有跑批串联一律写纯 Python `subprocess` 脚本。
- **绝不读取金标字段做运行时输入**：`task["answer_spec"]`、`task["source_metadata"]["answer_format"]`、金标页码等严禁进入 planner / reviewer / answerer prompt（评测契约 `_answer_output_instruction` 里有专门注释与单测保证）。
- **不往日常对话 prompt 塞评测腔**：`ANSWER_SYSTEM_PROMPT`（`src/online/answering.py`）保持自然对话风格（用户强调最终目的是和人自然语言交流，测试断言含 `"用用户的语言"`、`"用一两句话清楚说明缺什么"`、`"JSON 字符串数组" not in ANSWER_SYSTEM_PROMPT`、`"基准评测" not in ANSWER_SYSTEM_PROMPT`）。评测专用格式约束只放 `EVAL_ANSWER_CONTRACT_PROMPT` 或评测契约补充段，仅在 `--concise-answers` 时注入。
- **不改 `score_official_mmlong.py` 评分协议**：哪怕遇到抽取器失误（如 exp-116 `000511` 原文 `Start new search` 与金标一字不差却被抽成 `Fail to answer`；`000734` 金标 `'yes'` 却标 `Int` 的标注死题），也只在误差分析中如实披露，不改评分脚本。
- 调用虚拟环境解释器：Git Bash 里用 `./.venv/Scripts/python.exe`（内联 import `src` 包需 `PYTHONPATH=src` 或 `sys.path.insert(0, "src")`）；PDF 解析必须用 `.venv-ocr/Scripts/python.exe`（有 Paddle CUDA，`.venv` 的 torch 是 CPU 版且无 paddle）。

### 1.3 官方 `eval_score` 的格式细节（已本地实测验证）
- `Int`：直接 `int(float(pred))`，`"41%"` 报错得 **0**，`"41"` 得 **1**。
- `Float` / `Str` / `None` / `List`：`get_clean_string` 本来就会剥掉 `%` 并转小写（所以数值不带 `%` 对 Int 加分、对其他所有题型**零负面影响**）。
- `List`：若 `pred` 不以 `[` 开头会被包成单元素列表 `[pred]`，导致 `len(gt) != len(pred)` 直接 **0 分**（这就是 `000695` A 臂 `62% and 30%` 得 0 的原因）；若元素个数相等，取各位置 ANLS 的**最小值**（全称缩成简称会被重罚，如 exp-116 `000368`）。
- 官方抽取器 prompt（`datasets/MMLongBench-Doc/eval/prompt_for_answer_extraction.md`）规则分叉：说“文档未提供 X / does not specify...” → 抽 `Not answerable`（UNA 得分）；说“图片模糊/读不懂/can not read” → 抽 `Fail to answer`（UNA 也记 0）。拒答句里绝不能夹带邻近数值（否则抽取器抓数字而非 `Not answerable`）。

---

## 2. exp-116 开发集系列演进（v2 → v3 → v4 → 交付切片）

### 2.1 数据集与目录说明
- exp-116 任务：`outputs/eval/mmlong-exp-116/tasks.jsonl` 与 `manifest.json`（`split: "dev"`），共 **116 题、36 道 UNA（31%）**，恰好对应 **9 篇 PDF 的全部题目**（这 9 篇已无任何剩余未用题目，`unused=0`），因此**不能再从 exp-116 里抽出“没见过的新题”**。
- 9 篇文件名：`8dfc21ec151fb9d3578fc32d5c4e5df9.pdf`、`NYU_graduate.pdf`、`PIP_Seniors-and-Tech-Use_040314.pdf`、`RAR.pdf`、`afe620b9beac86c1027b96d31d396407.pdf`、`e79deb02a0c0e87511080836c5d4347b.pdf`、`ecommerceopportunityindia-141124010546-conversion-gate01_95.pdf`、`germanwingsdigitalcrisisanalysis-150403064828-conversion-gate01_95.pdf`、`measuringsuccessonfacebooktwitterlinkedin-160317142140_95.pdf`。
- v4 干净索引：`var/mmlong-exp-116-v4-hfix/unit-index`（`bge-m3`、表头重建 + OTSL 修复后离线刷新，`index_complete: true`）。
- v4 解析目录（页图根）：`var/mmlong-exp-116-v2/parsed/documents`（子目录 `e01`~`e09`，内含 `results/document.json` 与 `results/manifest.json`）。

### 2.2 各版本实测指标（同一 `deepseek-flash` 抽取器口径，均从磁盘 `official_summary.json` 核对）

| 版本 | 题数 | 总 Acc | 总 F1 | 满分率 | SIN | MUL | UNA | Table | Chart | 模型侧 token | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **v2 合并版** | 116 | 55.55% | 49.91% | 52.59% | 50.99% | 33.33% | 83.33% | 50.00% | 8.33% | - | 目录 `mmlong-v2-merged-official-ext-flash-v1`；可答 80 题均分 0.4304 |
| **v3（含金标泄漏）** | 116 | 57.24% | 48.21% | 54.31% | 48.64% | 41.67% | 83.33% | 58.33% | 25.00% | **6,169,327**（306 次调用） | 目录 `mmlong-v3-official-ext-flash-v1`；可答均分 0.4550；用户实测约 **10 元** |
| **v4 干净全量** | 116 | **54.49%** | **48.98%** | 49.14% | **52.47%** | 41.99% | **69.44%** | 61.07% | 29.76% | **2,293,627**（351 次调用） | 目录 `mmlong-v4-full116-hfix-v1-*`；可答均分 **0.4775**（32 满分 / 8 部分 / 40 零分）；用户实测约 **4 元** |

> v3 → v4 分数变化解读：v3 的 `UNA 83.33%` 含有金标类型/拒答信息泄漏与强制前缀水分（v3 里 13 题超 10 万 token，是因为回答器视图预算只算 `text` 正文、漏算 `context_prefix`/JSON 键名等，实际序列化字符超标 7.6 倍，106/116 题超预算）。v4 挤掉水分后 UNA 回落到真实的 69.44%，但可回答子集均分提升到三版最高的 0.4775，且 token 省 62.8%、费用从约 10 元降到约 4 元。

### 2.3 v4 到底做了什么 & 与 24 题交付切片的时间线（极易混淆，务必看清）
- **v4 干净全量**（跑批目录 `mmlong-v4-full116-hfix-v1-run`）包含的改动：
  - 去金标泄漏、去强制脏前缀；
  - 紧凑视图与**真实 JSON 序列化字符预算记账**（`context_views.py` `model_evidence_row` 按 `json.dumps(...)` 长度计费，不再虚胖 7.6 倍）；
  - 模型侧 OTSL 清洗（`_clean_otsl_display_text` 把 `<fcel><ecel><nl>` 渲染成 ` | ` 分隔行，表格行渲染成 `表头：值`）+ 离线重建带表头表格索引 `var/mmlong-exp-116-v4-hfix/unit-index`；
  - 合并 MiniMax 对门控/重试等修复（`93437c6`），多轮 `retrieved` 观测累计修复。
- **时间线关键点**：**跑 v4 全量时，`conservative_append` 整页交付仍被 `visual_or_table_question` 关键词门槛拦截，导致 v4 全量里整页交付触发 0 次、补图 0 张！**
  - 随后提交 **`aee6d57`**（表头修复 + OTSL 清洗 + 非 ready 整页交付**去掉关键词门槛**，非 ready 即触发）先跑了 **24 题冻结切片**（冻结清单 `outputs/eval/mmlong-delivery24-frozen-v1`，14 道 v4 为 `partial/clarify` 的 ANS 题 + 10 道 UNA 非 ready 对照）：
    - 14 道 ANS 均分 **0.000 → 0.429**（6 题 0→1.0：`000507` Little Rock、`000515` 5、`000522` 4257、`000526` Target、`000530` 44%、`000736` 18，均通过 `promoted_by_vision` 走通正式 `answered`）；
    - 10 道 UNA 对照均分 **0.900 → 1.000**（`000528` 从硬猜 `62%` 变成诚实拒答）；
    - 24 题整体官方均分 **0.375 → 0.667**（目录 `mmlong-delivery-slice-*`）；整页交付触发 23 题、补 84 张整页图；24 题 token `589,212 → 679,792`（+15.4%），调用 77→76；实测每张补图平均增量约 **916 token**。
  - 所以后面 Holdout-100 的 **Arm A 基线跑在当前已去关键词门槛的代码上**，`conservative_append` 对 non-ready 题已正常补图（Arm A 触发 47 题、补图 142 张），**与 v4 全量时的 0 次触发不同**！Arm A 相比旧 v4 的差别就在于“代码已含去关键词门槛修复 + 换全新题库”。

### 2.4 v4 离线失分诊断（促成 Arm B 的直接依据）
- v4 的 80 道可答题中 **48 道非满分**；用 `task_contexts` 的 `page_numbers` 与 `source_refs` 全页码核对：
  - **44 / 48（91.7%）在最后一轮上下文和最终回答视图 `answer_view_evidence_ids` 里都有金标页证据**；视图筛选把金标证据弄丢的数量是 **0**。
  - 但只有 **2 / 48** 向回答器附上了金标页的整页原图（其余 46 道里 **42 道本地本来就有 `page_image_ref` 页图文件**）。37 道零分 + 5 道部分分（共 42 道）属于“给了页文本但没附该页原图”。
  - 典型错例（exp-116）：`000227`（College graduate 群体比例差 87%-31%=56 个百分点，金标乘基数 537 得 `301` 人，A 答 `56`）、`000225`（问人数只答 `82%`，金标 `1251 = 82%×1526`）、`000219`（`68%` 乘错子样本基数 1,526 得 `1038` 而非 `4087`）、`000370`（唯一名字被套成 `["Mr. S.V. Shanbhag"]` 得 0.81）、`000386`（末尾多句号得 0.98）、`000391`（示意图标题选错）。
  - UNA 的 11 道失分主要是审稿把显式年份/人群/缩写“当笔误”替换（2022→2013 的 `000220/000224/000226`、infants→seniors 的 `000228`、HAQ→MQA 的 `000400`、NTU→纽约电话的 `000906`）。

---

## 3. 跨文档留出集 Holdout-100 构建与资产清单

### 3.1 选集与冻结文件
- 构建脚本：`scripts/offline/prepare_mmlong_holdout.py`（纯 Python 串联，支持 `--dry-run` 与 `--skip-parse`；**已完整跑通**）。
- 抽样算法：`compute_holdout_selection` 固定 `seed=20261227`、20,000 次随机抽样；候选为单篇 `<=60` 页、`>=3` 题的未使用 PDF；硬约束：文档数 10~12、**总题数恰好 100**、总页数 `<=340`、UNA 数 `16~25`（贴近全库 223/1082=20.6% 的自然比例）、文档主类（`doc_type` `/` 前）`>=6`；目标函数最小化 `(-大类数, |UNA-21|, 总页数, sha256)`。
- 排除集合：从 `outputs/eval` 和 `var` 下所有历史 `manifest.json` 与 `tasks.jsonl` 收集到 **23 个 `source_name`**（14 个 MMLongBench 历史 PDF + 9 个课程/测试 PDF）全部排除。脚本最终硬断言：新题与历史文档交集 0、与历史所有任务归一化问题文本交集 0。
- 冻结选集文件：`var/mmlong-holdout100/selection.json`，归档副本 `outputs/eval/mmlong-holdout100-selection.json`（存在即读，绝不因后续新 manifest 重抽）。

### 3.2 选出的 12 篇新 PDF（316 页、100 题）
`2303.05039v2.pdf`（9p/8Q）、`2405.09818v1.pdf`（27p/8Q）、`698bba535087fa9a7f9009e172a7f763.pdf`（20p/9Q）、`91521110100M_4K_UHD_Display_User_Manual_V1.1.pdf`（40p/8Q）、`NUS-Business-School-BBA-Brochure-2024.pdf`（24p/6Q）、`PG_2020.03.09_US-Germany_FINAL.pdf`（21p/7Q）、`PG_2020.05.21_International-Cooperation-COVID_FINAL.pdf`（26p/11Q）、`PP_2020.08.06_COVID-19-Restrictions_FINAL-1.pdf`（26p/8Q）、`bigdatatrends-120723191058-phpapp02_95.pdf`（53p/9Q）、`camry_ebrochure.pdf`（26p/8Q）、`f8d3a162ab9507e021d83dd109118b60.pdf`（17p/10Q）、`q1-2023-bilibili-inc-investor-presentation.pdf`（27p/8Q）。
题型：`Int 27 / None(UNA) 22 / Float 17 / Str 17 / List 17`；`should_reject=True` 正好 22 题。

### 3.3 产物路径与 ID 一致性（复用时直接抄）
- **源 PDF 固定路径**：`var/mmlong-holdout100/source_pdfs/`（12 个原始 PDF 的硬链接，解析与任务导入都用它，`document_key_for_source` = `"doc_" + sha256(os.path.normcase(str(Path.resolve())))[:16]`，因此 `document_id` 完全一致）。
- **解析产物**：`var/mmlong-holdout100/parsed/documents/<pdf文件名>.pdf/results/document.json`（12 篇齐全）。
  - **页图根 `--vision-page-root`**：`var/mmlong-holdout100/parsed/documents`（`online/vision.py` `_page_roots` 读每个子目录 `results/manifest.json` 的 `document_id` 映射目录，已验证 12/12 全部命中）。
- **独立索引 `--index`**：`var/mmlong-holdout100/unit-index`（`bge-m3`、`index_complete: true`、1,771 检索单元、880 表格行、1,480 asset 单元，只含这 12 篇新文档；页码偏移 `page-offsets.json` 已写入）。
- **任务与 manifest**：`outputs/eval/mmlong-holdout100/tasks.jsonl` 与 `manifest.json`（`task_set_sha256 = 77bcd3318bc2bf75fd7d361564b4e7cdded541232ca4fd03a9949cd11935c5e3`，`task_count = 100`）。
- 一致性核验报告：`var/mmlong-holdout100/build-report.json`。

### 3.4 解析踩坑与环境事实（重要）
- **Windows 堆损坏 `0xC0000374`（退出码 `3221226356`）**：首次后台跑 `run_parser.py` 用默认 `cpu_workers=None`（自动 4 线程）在 `preparing` 阶段并发调 PyMuPDF/pdfium 原生 PDF 渲染，7 秒崩溃。改为 `--cpu-workers 1 --gpu-cache-cleanup --gpu-cache-cleanup-scope parent` 后 **12/12 解析成功、0 报错**（与 exp-116-v2 成功运行时 GPU 1 worker + parent 缓存清理一致；文档内页面仍走共享 GPU 页池）。
- `prepare_mmlong_holdout.py` 对未完成旧目录（解析/切块/导出/索引）**不删除**，自动改名 `*.partial-时间戳` 归档后干净重跑（`var/mmlong-holdout100/parsed.partial-20261227-004439` 就是第一次崩溃的残留归档，可留可删）。
- 离线构建耗时实测：总计 **3,577 秒（约 59.6 分钟）**，其中解析+标题分类+切块约 35 分钟，CPU bge-m3 向量导出较慢（约 20 分钟，因 `.venv` 是 CPU 版 torch，`--device cpu`）。
- 本机显卡约 8GB（Paddle 运行时单 worker 占约 6.9GB，自动只准 1 个 GPU worker）。`nvidia-smi` 在 Git Bash 里偶发 NVML 报错，但 `.venv-ocr` 内 CUDA 本身可用。

---

## 4. v5 改进包代码开关（全部已 commit，默认关闭 = 基线逐字节一致）

为方便在**同一份代码**上跑 A/B 且不污染基线，所有改进均由 CLI 显式开启，默认关闭（单测已断言默认参数下 `EvidenceReviewer.system_prompt` 与 `EvidenceAnswerer.system_prompt` 与基线逐字节一致，审稿/交付行为不变）：

| 开关 | 取值与默认 | 代码位置 | 作用 |
|---|---|---|---|
| `--constraint-gate` | `off`（默认）/ `year_consistency` | `src/online/constraint_check.py`（新增）+ `chat.py` 审稿后钩子 | 纯代码 0 LLM：`review.status=="ready"` 且问题显式年份集合与 `answer_evidence_ids` 对应证据年份集合均非空且无交集时，把本地 review 副本改为 `impossible`（符合 `validate_evidence_review`），下游走 `reviewer_impossible → partial` + 页图交付 + `promoted_by_vision` 复核。trace 存在 `result["constraint_gate_events"]`。 |
| `--answer-context-page-delivery` 新枚举 | 新增 `conservative_append_all`（原 `off/conservative/conservative_append` 不变） | `src/online/answer_context_delivery.py`、`chat.py` | `conservative_append` 仍只在 non-ready 触发；`conservative_append_all` 对 `ready` 和 `non-ready` 都用 `_apply_conservative_append` 只增不减补到 `page_cap = max(max_pages, 4) = 4` 页（优先审稿点名证据页 → `open_evidence_ids` 页 → 其余可见证据页），并附带原页图核对表头/行列说明。 |
| `--condition-fidelity-prompt` | 默认 False（`store_true`） | `planner.py`（`CONDITION_FIDELITY_REVIEWER_EXTRA`）、`answering.py`（`CONDITION_FIDELITY_ANSWERER_EXTRA`、`CONDITION_FIDELITY_EVAL_EXTRA`）、`evaluation/runner.py` 透传 | ① 审稿补充规则：显式年份/人群/专名不当“笔误”替换，补检保留原词，只有替代口径判 `impossible`；② 回答通用补充规则：硬条件不替代、**问人数按所属基数换算人数（反噬源！）**、首句给结论、原页图优先于 OCR；③ 评测补充契约（仅 `--concise-answers` 时经 `_answer_output_instruction` 注入）：单值不套 JSON 数组、数值不带 `%`、末尾不加句号、拒答写 `Not answerable` / `The document does not provide ...`。 |

### 参数透传与 frozen 配置
- `scripts/eval/run_xiaorag.py` `_config(args)` 已包含 `constraint_gate`、`condition_fidelity_prompt`、`answer_context_page_delivery`，并进入 `evaluation/runner.py` 的 `canonical_config` 与 `run-manifest.json` 的 `frozen` 字段（`--resume` 时严格比对 `frozen`，配置不一致会拒绝续跑）。
- `AdaptiveChatEngine` 新参数 `constraint_gate="off"`；`EvidenceReviewer` 新参数 `extra_system_rules=""`；`EvidenceAnswerer` 新参数 `system_prompt_extra=""`（预拼接为 `self.system_prompt`）。
- **注意**：`scripts/eval/run_v4_full116.py` **没有**新增这三个开关的 CLI 透传！若要跑 exp-116 开发集开关实验，**直接复用 `scripts/eval/run_holdout100.py`**（它本来就支持 `--tasks`、`--task-manifest`、`--index`、`--vision-page-root`、`--tag`），或者直接用 `scripts/eval/run_xiaorag.py` 拼参数（见第 7 节现成命令）。

---

## 5. Holdout-100 首轮配对 A/B 实测（2026-12-27 02:51 完成）

跑批命令（用户在设好 key 的 PowerShell 执行）：`.\.venv\Scripts\python.exe scripts\eval\run_holdout100.py --arm both`。
两臂共享同一索引、同一任务、同一检索/预算/视觉级联参数；唯一差异：
- **Arm A（baseline）**：`--answer-context-page-delivery conservative_append --constraint-gate off`（不开 `--condition-fidelity-prompt`）。
- **Arm B（improved）**：`--answer-context-page-delivery conservative_append_all --constraint-gate year_consistency --condition-fidelity-prompt`。
- 输出目录：Arm A `outputs/eval/mmlong-holdout100-armA-baseline-{run,score,official-flash,comparison}`；Arm B `outputs/eval/mmlong-holdout100-armB-improved-{run,score,official-flash,comparison}`。配对报告：`mmlong-holdout100-armB-improved-comparison/summary.md`（含 `summary.json`）。

### 5.1 总体指标与统计显著性

| 指标 | Arm A 基线 | Arm B 改进 | 差值（B−A） |
|---|---:|---:|---:|
| 总 Acc | 60.43%（0.604318） | **63.19%**（0.631905） | **+2.76 pp** |
| 总 F1 | 58.25% | **60.38%** | +2.13 pp |
| 严格满分率 | 58.00% | **62.00%** | +4.00 pp |
| 单页 SIN | 65.28% | **69.57%** | +4.29 pp |
| 跨页 MUL | 50.45% | 47.75% | -2.70 pp |
| UNA | 68.18%（15/22） | **77.27%**（17/22） | **+9.09 pp（+2 题、0 误伤）** |
| Table / Chart | 75.00% / 55.90% | 72.02% / **60.00%** | -2.98 pp / **+4.10 pp** |
| 可答 78 题均分 | 0.5825（43 满分） | **0.5922**（45 满分） | +0.0097 |
| 模型调用 `used_calls` | **310** | **310** | **0** |
| 模型 token `used_tokens` | 2,440,841 | 2,784,845 | +344,004（+14.1%） |
| 整页交付触发 / 追加页图 | 47 题 / 142 张 | 96 题 / 320 张 | +49 题 / +178 张 |
| `constraint_gate` 触发 | 0（关） | **0**（开但零命中） | 0 |

- **配对检验（100 题全交集）**：
  - 任意分差变动：**升 9、降 5、不变 86**，双侧精确符号检验 **p = 0.4240**；
  - 分差 > 0.05 margin（KnowForge 口径）：升 8、降 5，p = 0.5811；
  - 满分（score==1）McNemar 不一致对：新拿满分 8、丢满分 4，p = 0.3877；
  - UNA 满分翻转：升 2、降 0，p = 0.5。
- **结论**：方向向好且机制健康（不是拿 UNA 换可答分），但**未达 p < 0.05 统计显著**（100 题上约需净赢 9~10 题才显著）。
- **`run_error` 公平性核实**：A 报错 1 题（`000486`，`chat_answer_requires_nonempty_answer` 空答案）；B 报错 2 题（`000119`、`000861`，均为 `chat_answer_body_and_evidence_id_list_must_match` 正文引用与数组不一致）。这 3 个题在对方臂里也**全部是 0 分**，所以报错数差（1 vs 2）**没有偷走任何分数**。
- 按 `answer_format` 分解：UNA `+9.09 pp`（升 2 降 0）、Str `+4.46 pp`（升 3 降 1）、Int 与 Float 均 `0` 净变化（升降相抵）、List 均分持平（`000695` +1 与 `000769` -1 抵消）。

### 5.2 9 道涨分题（合计 +7.55 分）归因摘要

- **原页图直接贡献（约 +4.55 分）**：
  - `000123`（Float/Chart，0→1）：问 China **or** Japan 百分比，A `53% for China; 6% for Japan` 未求和，B `ready` 补 4 图后答 `59 (53%... plus 6%...)` 合并求和且数值不带 `%`（契约助攻）。
  - `000311`（Str/Table，0→0.524）：问第 28 页表频率最低信号，A 拒答（没全行），B 补页图 `[29, 28]` 从原表读出 `3840 x 2160 (30 Hz)`（金标 `"3840 x 2160" at 30 Hz`，括号替换 `at` 只拿 0.52 部分分）。
  - `000355`（Str/Chart，0→1）：B 补 4 图读到原图标签 `Liberal`（A 写成 `Liberal Democrats`）。
  - `000487`（Int/Figure，0→1）：数第 3、4 页人数，B 补图后数出 `6`（A 答 `7`）。
  - `000832`（Int/纯文本，0→1）：B `ready` 补 `[7,6,15,3]` 四页图，数出 `10` 个 learning outcomes（A 看文本片段答 `7`）。
  - `000990`（Str/Chart，0.976→1）：B `promoted_by_vision` 看原图写半角连字符 `-` 纠正了 OCR 的长破折号 `–`。
- **格式契约收益（+1.0 分）**：`000695`（List）B 写 `["62", "30"]`（不带 `%` 的 JSON 数组）精确命中 `[62, 30]`；A 写 `62% and 30%` 被抽成非数组字符串导致长度不符得 0。
- **宽口径硬条件保真 + 拒答句式对齐收益（UNA +2.0 分）**：
  - `000306`（M250 间距）：审稿判 `impossible` → 补图 → `The document does not provide...` → `Not answerable`（A 硬猜 `3.80 m`）。
  - `000694`（Japanese Americans 子群体 vs Asian 大类）：审稿判 `impossible` → 说明只有 aggregate Asian 无该子群体 → `Not answerable`（A 硬答 `72%`）。
- **重要结论**：`year_consistency` 窄年份代码门禁 0 触发。新文档 UNA 陷阱主要是**国家/人群/品牌/型号替换**而非年份，**宽口径语义硬条件约束比窄代码规则更泛化**。

### 5.3 5 道跌分题（合计 -4.79 分）铁证归因摘要

- `000363`（1.0→0.0，**提示词直接反噬**）：审稿判了 `ready`，但回答器被我们 `CONDITION_FIDELITY_ANSWERER_EXTRA` 第 2 条“问 how many people 给百分比必须换算人数”误导（题面是 `How many more people...`，金标是 `29%` 百分点差），去找子群体 `n` 找不到，把 ready 降级成 partial 并拒答 `The document does not provide the subgroup sample sizes needed...`（`answer_downgraded_from_ready=True`）。**证明基准本身对“人数差”单位不统一，强制换算规则必须从旧题经验里砍掉。**
- `000240`（1.0→0.0，**严格 grounding 误拒**）：问第 3 页地图字号最大城市 1890 人口，两臂拿到的页图**完全相同**，OCR 文本均无 `1862`。A 给出 `1862` 命中金标；B 被“硬条件严格对应、缺项写 Not answerable”约束，明确拒绝给推断值说只有 Hamilton County 总人口。即 KnowForge 所说的“保守拒答与可答误拒按 1:1 交换”。
- `000238`（0.79→0.0，**审稿过抠字面 + 非 ready 补图抓错页**）：问 second cover page 邮箱，邮箱 `combshj@unk.edu` 其实在物理第 3 页 `Prepared by`。B 审稿连续两次 `need_more`（纠结没证据写“second cover page”）耗尽 `max_replan_rounds=1`，非 ready `answer_evidence_ids` 为空，补图回退抓了普通可见页 `[5, 7]`（非第 3 页），模型拒答。A 在 partial 下给出 `combshj@unk.edu` 拿 0.79（金标是 Str 类型但内容字符串带列表括号 `['combshj@unk.edu']`）。
- `000769`（1.0→0.0）与 `000773`（1.0→0.0，**路径漂移/视觉判断差异**）：两臂都附了 4 张页图（总数相同），但 B 审稿 `open_evidence_ids` 选页不同（`000769` B 补页 `[12,1]` 替换了 A 的 `[12,2]`，漏了 Figure 6 信息页只答 `Figure 5`；`000773` 附页组合不同把 loss spike 子图数成 `2` 而金标 `1`）。这两题 A 本身也是 `need_more` 耗尽预算后侥幸答对。注意：`model_client.py` 里 `temperature: 0`，但提示词变化+多轮动态路径在 MoE 推理服务下仍会产生轨迹分歧。

---

## 6. 文献坐标与讨论结论（论文可直接引用）

### 6.1 坐标数字（注意各自口径）
- **原版 MMLongBench-Doc 论文（NeurIPS 2024, arXiv:2407.01523）**：GPT-4o 全页图直读 F1 **44.9%**（Acc 46.3），人类专家 Acc 65.8 / F1 66.0。
- **KnowForge（arXiv:2610.13128，2026-10 预印本，https://arxiv.org/html/2610.13128v1）**：
  - MMLongBench-Doc（自家 Qwen3.6 judge acc，括号内 strict）：1-shot **34.8（32.8）** → 完整管线 M5 **47.0（44.1）**；去掉 Deep Reader（P1）跌到 **37.2（35.0）**（**Deep Reader 值 +9.8 分**，Table 26.6→46.9、Chart 16.8→32.7）。
  - 全工具单智能体跑 8 轮（P0）在 M3DocVQA 上搜索多 34%、74% 题从不读图、分数比双角色分离低 **1.9 F1**（“只搜不读”）。
  - Judge“只加不减”优于“加删混合”（后者掉 **3.1 分**）；证据池分类型配额（typed pool）避免表格/图被文字挤出。
  - 混合检索（BM25+dense）在管线内值 **+2.5 F1**（p=0.007），而 typed graph 图扩展接近中性（-0.5，p=0.56）；搜索+阅读轮数预算在 **4+4** 后进入平台期。
  - MMLongBench-Doc 上用 **DeepSeek-V4-Flash** 自报早期完整版 **49.0**；剩余错误大头是误拒（859 可答题拒了 274 道），作者原话“保守拒答的代价是用可答题交换”。
  - 重型离线成本：抽知识点+关系建索引 M3DocVQA 烧 138M token，主模型自托管 4×4090（所以我们没抄它的离线知识点图谱，混合检索+原图补交性价比高得多）。
  - 其他系统参考：MDocAgent 35、M3DocRAG 式 38.4、MM-Doc-R1（RL Qwen3-8B）49.7 / F1 46.1、MAGE-RAG（arXiv:2606.15906）Acc **53.26** / F1 **51.19**、2026 前沿 VLM 原生读约 57~62；DocAtlas+GPT-5.4 自报 71.4（环境/harness/RL 路线，模型口径完全不同，不可直接横比）。
- **GRAB-RAG（AACL-IJCNLP 2026 主会长文，DOI `10.18653/2026.aacl-long.153`，arXiv `https://arxiv.org/abs/2608.22228`）**：
  - 它是**拒答诊断基准/负结果研究**，不是新 RAG 系统，也不是推提示词技巧的“plus 版”（作者明确说 P3/P4 是 diagnostic baselines, not deployable mitigations）。
  - 核心发现：模型能识别“缺证据（Q0，拒答率>99%）”，识别不了“误导性假证据（QC，显式提示拒答 P1 下仍硬答 HwSA 13.6%~74.3%，宏平均 **41.6%**，其中约 60% 复读植入假实体）”；CoT（P2）只降到 37.8% 且推高误拒。
  - P3（两遍：给资料答一遍 + **不给资料用参数记忆闭卷答一遍**再比 token F1≥0.8）把 QC 硬答压到 13.3%，但可答题误拒 `FAC@Q100` 飙到 **49.8%**（闭卷准确率实测池化仅 **12.0%**；且模型自报 confidence 常虚高，A/B 字符串表面差异被判冲突）。P4（NLI 验证闭卷假设）QC 14.0%、误拒 31%，模型脑内信念与假证据一致时失效。
  - 适用边界：只测 3.8B~8B 小模型（Phi-4-mini/Llama-3.1-8B/Qwen2.5-7B）与 NQ/HotpotQA 短维基文本；QC 是规则换实体构造（NQ 仅 40%、HotpotQA 仅 66% 样本可干净生成）。不能直接把 74.3% 说成前沿大模型的硬答率。

### 6.2 关于 Bitter Lesson 的共识（与用户讨论后的结论）
- 会被淘汰的是：手工防偷懒角色配额、死板的提示词契约、按旧题错因硬凑的转换规则。
- 撞不死的是：① **上下文/token/延迟的物理与金钱边界**（大规模知识库必须有离线索引与寻址，检索 O(log n) 对比全塞上下文）；② **原始视觉像素证据的送达接口**（模型越强越该直接看原图，OCR/切块/知识单元定位为索引、权限、引用溯源与跨页寻址的骨架）；③ **外部代码级确定性校验与状态管理**（LLM 跨 API 调用无上下文记忆，外部 Harness/代码就是它的记忆与规则执行器）。
- 写毕设叙事建议：把贡献定位在“知识平台层的可审计证据组织 + 文本/原图双通道证据交付 + 可插拔确定性约束”，提示词只作为当前模型适配层；主动在讨论章引用 KnowForge/GRAB-RAG 的局限回应 Bitter Lesson。

---

## 7. 下一步行动清单与现成命令（压缩后接着干这个）

### 7.1 方法论纪律（当前最重要的一条）
- **Holdout-100 已经看过了 14 道变动题的答案与错因，它对我们不再是无污染的盲测集！** 不要照着这 5 道跌分题改完提示词后再跑同一个 Holdout-100 刷分（那就是把测试集当开发集）。
- 推荐流程：
  1. **先在开发集 exp-116（旧 116 题）上验证精简后的 v5.1**（那里可以反复调、做过拟合收敛），和 v4 做同题对照。
  2. **方案完全冻结后**，用剩余未用过的 PDF（`datasets/MMLongBench-Doc/data/documents` 下还有约 110 篇没碰过的 PDF）**0 API 离线**再抽一个新盲测集 **Holdout-100B**（换 `--work-dir var/mmlong-holdout100b`、换种子如 `20261228`、换 `--task-output-dir outputs/eval/mmlong-holdout100b`），把 **Holdout-100 + Holdout-100B（合计 200 题）** 或 100B 作为最终一次性泛化盲测报告（样本量翻倍做配对检验也更容易显著，但 100 已看过的部分作辅助参考、100B 作主盲测最干净）。
  - 注意：要建 100B 时，**历史排除列表必须自动包含 Holdout-100 的 12 篇**（`prepare_mmlong_holdout.py` 的 `collect_historical_doc_ids` 会扫描 `var/mmlong-holdout100/parsed/.../manifest.json` 的 `source_name` 自动收集，已支持；但要给种子参数加 CLI 支持或显式传入，目前 `SEED` 是常量 `20261227`，做 100B 时记得加 `--seed` 和 `--target-dir` 参数避免覆盖现有 `var/mmlong-holdout100/` 和 `outputs/eval/mmlong-holdout100-selection.json`！当前脚本 `DEFAULT_SELECTION_COPY` 是写死的 `outputs/eval/mmlong-holdout100-selection.json`，跑 100B 前必须先参数化它）。

### 7.2 精简版 v5.1 的具体取舍（只收敛已验证结论，不新加花哨规则）
- **保留（原样）**：
  - `conservative_append_all`（ready 也补图到 4 页，只增不减）——已证明是最大泛化收益来源。
  - 评测契约里的**格式部分**（数值不带 `%`、多条目才用 JSON 数组、单值不套数组、数值放句首）。
  - 拒答句式对齐（`Not answerable` / `The document does not provide ...`，不说看不清、不夹邻近数字）。
- **必须删/改（反噬项）**：
  - **删掉 `CONDITION_FIDELITY_ANSWERER_EXTRA` 第 2 条强制人数换算**（或彻底反转为“缺基数时给百分比/百分点数值，严禁因缺样本量 `n` 而拒答或降级 partial”）。优先直接删除，回归模型对问题单位的自然判断。
- **建议收窄/软化（防误拒但保 UNA）**：
  - 审稿 `CONDITION_FIDELITY_REVIEWER_EXTRA`：保留“不把不同人群/型号/年份的数值当作同一对象硬答”（保住 `000306`、`000694`），但补一句边界：**当目标实体就在候选页/图里、只是题面用了通称（如封面页、地图上的城市）时，应按页码或位置对应理解，不要因措辞未逐字标注而反复 `need_more`；最后一轮检索预算用完前不得空转无补检价值的查询。**
  - 回答 `CONDITION_FIDELITY_ANSWERER_EXTRA`：区分“只有明确其他对象的数据”（拒答）与“目标页图上有可读取的值”（优先从原页图读出给值，不轻率 `Not answerable`）。
- **年份代码门禁 `year_consistency`**：在新 100 题 0 触发，可不作为主贡献（默认继续关着即可，代码和单测保留无害）。
- **工程小修（可顺手做，0 LLM、防 `run_error`）**：
  - `src/online/answering.py` 的 `validate_chat_answer` 目前严格卡 `cited_ids == set(ids)`，不一致会触发一次 LLM 重试，再失败就变成 `run_error` 记 0（本轮 `000119`、`000861` 就是这么丢的，v4 也有类似）。可在 `EvidenceAnswerer.answer` 捕获该特定校验异常或在校验器前做**确定性同步**：若正文里 `[ev_...]` 全部属于 `allowed_evidence_ids`，直接以正文实际引用集合为准修正 `evidence_ids`（或反之，优先保留合法引用），省一次重试并避免 `run_error`；空 `answer` 两次失败时也可兜底为非空 `partial` 说明而非抛错进 `run_error`。改完务必补单测并跑全量 `pytest`。

### 7.3 在 exp-116 开发集上跑精简版对照的现成命令（0 改代码也能跑）
`run_holdout100.py` 支持覆盖 `--tasks`、`--task-manifest`、`--index`、`--vision-page-root`、`--tag`，可以直接拿来跑旧 116 题开发集（自动复用基线/改进参数组合和官方评分）：
- 跑开发集基线（注意：这是**当前已含 non-ready 去关键词门槛代码**的基线，不是旧 v4 全量，因为旧 v4 全量跑批时关键词门槛还没去掉！约 4~5 元）：
  ```powershell
  .\.venv\Scripts\python.exe scripts\eval\run_holdout100.py --arm baseline --tag exp116-gatefree-baseline --tasks outputs/eval/mmlong-exp-116/tasks.jsonl --task-manifest outputs/eval/mmlong-exp-116/manifest.json --index var/mmlong-exp-116-v4-hfix/unit-index --vision-page-root var/mmlong-exp-116-v2/parsed/documents
  ```
  （上面 `--tag exp116-gatefree-baseline` 是自定义 tag，因此 `--arm improved` 默认配对找的是 Holdout A 的目录，不会自动配对到它——若要自动配对对比，建议给 `run_holdout100.py` 增加显式 `--compare-baseline-official-dir` 与 `--compare-baseline-run-dir` 参数，几行代码即可，或精简 v5.1 后直接调 `run_xiaorag.py` + `score_official_mmlong.py`。）
- 改完精简 v5.1 后跑全量 pytest 验证（上次基线 **1011 passed**），并把 commit message / `git add` 清单写给用户自己敲。

### 7.4 给用户汇报时的口径
- 讲中文、全角标点，直给有数据支撑，不夸大不显著结果；
- 网络文献引用若用 `kimi-cite://web`，确保 URL 与 `text` 原文在当轮工具返回里真实存在（KnowForge 与 GRAB-RAG 的 URL 见第 6 节）。
