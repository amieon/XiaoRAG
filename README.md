# 企业文档知识构建平台

当前代码覆盖两条连续主链和一条回流闭环：

```text
文件/压缩包/目录 → 预处理与区域识别 → DocumentIR
DocumentIR → 知识单元构建（语义树、知识单元、证据定位） → 混合检索 / 版本与增量管理 / 结构化压缩
任务缺口与冲突 → 问题单 → 审核决策 → 局部重跑 → 回归门禁 → 新 revision
```

项目只保留这一条生产路径，不包含旧 API、私有补丁或历史报告脚本。**知识单元构建**已真实实现，可在没有模型、GPU 和网络的环境中独立运行。后续功能统一使用"混合检索、质量评测、版本与增量管理、结构化压缩、检索问答服务"等功能名称，不再使用内部编号代替正式命名。

## 代码结构

```text
src/document_identity.py  # 路径定逻辑文档；原件 SHA-256 只定内容版本
src/chapter_tree/
  reading_order.py        # 保留上游区域顺序并生成审计元数据，不做坐标重排
  context.py              # 构造前后 crop 原文窗口
  heading_classifier.py   # heading/body 数据链、输入构造与 Transformer 推理（v1 训练辅助在 tests/heading_training_v1.py）
  native_classifier.py    # 完全信任 DOCX 原生标题证据的无模型模式
  zero_shot_classifier.py # OpenAI 兼容零样本标题判别，原生标题优先且无需微调
  local_hf_classifier.py  # Transformers 直读 models/ 下 HF 原始或量化模型目录
  heading_hierarchy.py    # none／streaming／streaming-context／global 父子关系恢复
  heading_diff.py         # 两份 headings JSONL 的块对齐、路径剥离与分类／层级差异
  tree_diff.py            # 章节树的 document_id 归一化与 JSON 字段级差异
  tree.py                 # 原生／上游标题与显式编号构建确定性章节树
  heading_levels.py       # 标题层级规则：编号、并列家族、正文样标题过滤
  groups.py               # 章节树转两层父子分块可消费的 flat groups
src/doc_chunking/
  cdc.py                  # 有界滚动哈希、内容定义候选点与自然边界吸附
  relations.py            # 保守生成跨页表格 proposed 候选，不自动接受或合并
  cross_page_paragraphs.py # 跨页段落续接候选：确定性多信号打分与 high／medium／none 分档
  engine.py               # 章节树 groups → parent/child，CDC 映射原块及列表条款约束
  visual_context.py       # 纯图/表块补同页相邻图题、表题或最近标题，写入 context_prefix
  validation.py           # 父子关系、正文切片、来源与字符区间硬校验
  config.json             # 前处理、格式通道、CDC 尺寸与跨页自动接受策略
src/knowledge_extraction/
  models.py               # 通用 Fact／Relation／Qualifier／Evidence，不含领域字段
  units.py                # structural-chunk／knowledge-unit 的只读提取输入适配
  evidence.py             # body_text 逐字匹配、歧义拒绝与 source_refs 字符映射
  structural.py           # 父子、相邻、显式跨页／题注及唯一编号引用关系
  base.py                 # AssertionExtractor 接口与非敏感缓存指纹
  rules.py                # 保守的显式键值行规则提取器
  llm.py                  # DeepSeek、Qwen 在线及其他 OpenAI 兼容服务
  local_qwen.py           # Transformers 直读本地 Qwen，禁止联网加载
  pipeline.py             # 候选 Evidence 硬门禁、按需上下文申请、queue 推进与文档派生快照
  reextract.py            # 单元级事实重抽：只重抽受影响单元，其余沿用上一次快照
src/hybrid_retrieval/
  adapter.py              # 统一检索单元、parent 库、资产视图与显式图题绑定
  assets.py               # 真实资产 SHA-256 固化、安全复制、清单与篡改复核
  table_rows.py           # 由表格结构确定性派生的行级检索记录 retrieval-table-row.v1
  tokenizer.py            # 中文单字＋相邻二元词，英文／数字／版本号完整保留
  bm25.py                 # 可序列化的纯 Python Okapi BM25 索引与查询
  embedding.py            # sentence-transformers 编码与精确稠密 Top-K
  index.py                # 两路索引建库、清单校验、行记录一致性校验与命中字段装配
  hybrid.py               # 独立 dense／BM25 会话、加权 RRF 与 pgvector 混合会话
  reranking.py            # RRF 候选的 Cross-Encoder 成对打分与最终重排
  merge.py                # 多文档／双 producer 导出合并与全局父子关系校验
  pgvector_store.py       # 可选 pgvector dense 导入与精确余弦 Top-K
  milvus_store.py         # 可选 Milvus FLAT+COSINE collection 与 dense 查询
src/online/
  planning.py             # query-plan.v1、必要证据组、依赖、章节范围与两轮补检上限
  service.py              # 检索前门禁、组级来源路由、章节范围、父块扩展与 task-context.v1
  conflicts.py            # 证据冲突检测：结构化事实字段与显式键值行，保留全部值不静默选择
  query_cleaning.py       # 查询规范化、提示注入模式过滤与候选线索提取
  prompt_guards.py        # 规划／复核／回答三处共享的不可信输入声明
  snapshot.py             # 本地索引及真实资产启动复核、不可变 index_id
  agent_tool.py           # ecall 风格只读工具 ABI；身份和预算由运行时绑定
  model_client.py         # 标准库 OpenAI 兼容客户端、严格 JSON 与实时模型预算
  planner.py              # 规划 LLM、evidence-review.v1 与运行时计划门禁
  context_views.py        # 多轮证据轮转视图；不向回答器复制权限和检索日志
  answering.py            # chat-answer.v1 与正文／数组双重 evidence_id 引用校验
  conversation.py         # 有界最近轮次、滚动摘要和追加式 JSONL 会话
  chat.py                 # 外层有限重规划、无进展停止和单轮对话编排
src/feedback/
  records.py              # issues.jsonl／updates.jsonl 追加式记录、分类定位与状态推导
  executor.py             # 按审核决策执行局部重跑；非局部动作只产出命令不假装执行
  gate.py                 # 回归门禁：测试全绿＋issue 消除＋指标不劣化，默认失败关闭
src/versions/
  objects.py              # 六类版本对象、组件内容指纹与版本集合比较
  collectors.py           # 从现有产物与配置收集 source／parse／knowledge／index／rule／task
src/versioning/
  store.py                # 路径定文档、线性完整快照、内容寻址向量与增量复用
  diff.py                 # 最近两个 revision 的只读正文、父块与向量引用差异
src/doc_parser/
  docx_native_ir.py         # DOCX 原生段落直读、块到段落下标映射与 Heading 样式回写
  docx_tables.py          # DOCX 原生表格结构：直接读 OOXML gridSpan／vMerge 与显式 tblHeader
  native_tables.py        # XLSX／PPTX 原生表格结构：openpyxl 合并范围与 python-pptx 跨度
  table_structure.py      # 表格文本规范化：HTML／OTSL／管道表 → table-structure.v1，不伪造结构
  preparation.py          # 格式识别、原生抽取、Office/PDF/图片页包与原生进程错误
  mupdf_worker.py         # Office 渲染 PDF 的独立 MuPDF 文本框提取与逐页进度
  docx_numbering.py       # OOXML 自动编号列表、层级与序号提取
  archive_security.py     # 压缩包安全边界、惰性 BFS 展开与来源链
  pipeline.py             # 区域对象、识别编排、crop 上下文、DocumentIR 与 Markdown 导出
  routing.py              # native/light/VLM 分流与审计记录
  visual_gate.py          # 可解释的图像和版面风险特征
  model_backend.py        # 公开 PaddleOCR/PaddleX 模型接口与单页运行时
  runtime_pool.py         # 显存准入、页级并行、顺序回收
  orchestration.py        # 文件/文件夹入口、CPU 并行、失败隔离，只产出 DocumentIR
  reprocess.py            # 页级重解析：只替换指定页，其余页与文档级字段保持不变
  document_ir.py          # 核心 IR 数据模型与校验
  text_diff.py            # DocumentIR 稳定块文本对齐、字符编辑与抽取正文 unified diff
  docx_text_diff.py       # 固定 DOCX 原件的 OOXML 故事区可见文本独立比较
scripts/
  offline/                       # 离线构建通路：解析→标题→切块→导出→建库→入库→抽取
    run_parser.py                  # 解析生产 CLI，不直接生成知识单元
    light_ocr_worker.py            # 常驻轻量 OCR 子进程
    classify_headings.py           # 离线预测 heading/body，不改写原始 IR
    build_chapter_tree.py          # DocumentIR 独立构建章节树和结构 groups
    build_chunks.py                # 双策略统一生成 groups、CDC 与 structural-chunk.v1
    build_chunks_batch.py          # 批量生成章节树与 CDC 父子块，单文档失败不阻断其他文档
    export_retrieval_units.py      # 导出全部检索记录（单元、图题代理、表格行）并预计算向量与 BM25
    merge_retrieval_units.py       # 多文档检索语料合并为一份建库语料
    export_fact_retrieval_units.py # 把抽取结果适配为 facts 对照实验的检索记录，不重跑提取模型
    build_retrieval_index.py       # 把导出语料装配成稠密矩阵＋BM25＋清单，不编码不加载模型
    store_dense_vector.py          # --backend pgvector|milvus 统一向量入库
    store_dense_pgvector.py        # 复用 embeddings.npy 导入 pgvector，不重新编码
    extract_knowledge.py           # 通用 Fact／Relation／Evidence 与结构关系独立提取入口
  online/                        # 在线问答与任务上下文
    query_task_context.py          # 证据组覆盖、来源路由、有限补检与 TaskContext 直接 Python 入口
    chat_document.py               # 规划／复核／回答 LLM、多轮 loop、会话恢复、反馈模式与 trace
  headings/                      # 标题模型训练与数据集
    train_heading_encoder.py       # 推荐入口：标注／consensus 标签微调小编码器，含正文指纹校验与图题／脚注排除
    build_docx_heading_dataset.py  # 无 OCR 的 DOCX 标题补充、章节树和新样式 DOCX 数据集
  versions/                      # 版本发布与版本对象
    publish_document_version.py    # 发布单文档线性版本并复用不变 child 的向量
    write_versions.py              # 从现有产物收集六类版本对象，可选与另一版本集合比较
  feedback/                      # 结果回流与回归门禁
    review_issues.py               # 列出待审核问题单，写入审核决策 updates.jsonl
    apply_updates.py               # 按已接受决策执行局部重跑并写执行记录
    regression_gate.py             # 回归门禁 CLI：测试、issue 消除与指标劣化三道检查
  orchestration/                 # 多阶段编排
    run_document_build.py          # 串行运行前四阶段，可选发布全部单文档版本
  debug/                         # 调试、抽检与基准，不属于正式通路
    inspect_document.py            # 逐页红框查看各层产物，缺层只标缺失不报错
    diff_recent_versions.py        # 输出最近两个 revision 的文本或 JSON 差异
    diff_heading_predictions.py    # 按 block_id 比较两次标题／层级预测，忽略路径噪声
    diff_chapter_trees.py          # 归一化 document_id 后比较两版章节树的真实字段差异
    diff_document_texts.py         # 两版 DocumentIR 抽取正文、稳定块文本和字符级编辑比较
    diff_docx_texts.py             # 绕开 DocumentIR，直接比较两份固定 DOCX 的 OOXML 可见文本
    inspect_cross_page_paragraphs.py # 列出跨页段落边界判定、信号与分档，不改写输入
    reflow_native_ir.py            # 备用独立入口：原生文本无损分段与旧 IR 迁移
    benchmark_parser.py            # 预热、重复计时、源码快照与实验清单
    query_retrieval_index.py       # 独立执行 dense 或 BM25 Top-K 查询
    query_dense_vector.py          # --backend pgvector|milvus 统一 dense 查询
    query_dense_pgvector.py        # 独立查询 pgvector dense Top-K
    query_pgvector_top10.py        # 交互式输入字符串，复用本地模型查询 pgvector Top-10
    query_pgvector_hybrid.py       # 一个交互入口：dense／BM25／RRF／RRF＋重排
    ocr_vs_model.py                # OCR raw_label 与各标题来源逐块对比，输出 recall／prec 与分歧样例
    annotate_disagreements.py      # 人工复核分歧块，append-only 落盘并记录正文指纹
    heading_source_stats.py        # 统计章节树里各标题来源的块数与空 section 分布
    block_coverage_check.py        # 核对标题预测对解析块的覆盖率与缺失块
  eval/                          # 统一评测任务、外部数据适配与离线评分
    import_mmlongbench_doc.py     # MMLongBench-Doc → eval-task.v1，固定文档／任务哈希
    validate_tasks.py             # 严格校验任务、PDF 内容哈希与来源路径身份
    run_xiaorag.py                # 本地检索（默认 BM25，可选本地 dense＋BM25 RRF）／在线回答，逐题生成 eval-run.v1
    score_run.py                  # 离线答案／Page Recall 评分，输出逐题与分桶汇总
    # 协议、指标口径、运行记录示例与当前边界见 docs/评测-统一任务与页级证据.md
    # MMLong 实跑命令、排错历史、提示词位置与当前遗留问题见 docs/评测-MMLongBench本地运行排错与实验记录.md
config/
  parser.json             # 路由、识别和并行参数
  knowledge_extraction.json # 通用提取器选择、按需上下文与 queue 预算，默认规则模式
  security.json           # 导出与检索的密级和授权主体，必须显式提供
tests/                        # 无模型单元与 CLI 端到端测试
```

## 当前身份模型与破坏性切换

当前版本已一次性废弃“原件 SHA-256 派生 document_id”的旧产物，不做读取兼容或自动迁移：

```text
规范化原始绝对路径 → identity_scheme=source-path-sha256-v1 → 稳定 document_id
document_id＋页号／块序号 → page_id／block_id
原件 SHA-256 → content_hash／source_sha256 → 内容版本与 unchanged／revision 判断
真实模型输入＋模型／生成／层级配置 → Qwen 续跑指纹
DocumentIR＋该文档预测＋切块／层级配置＋源资产当前字节哈希 → 切块续跑指纹
```

因此，同一路径的小改不再引发全局 ID 换血；但位置 ID 不是跨版本语义块身份，OCR 增删、重排或重新分块后，对应位置的块仍可能变化。`section_id` 暂时仍按当版节点创建顺序生成，不冒充跨版稳定章节身份。

**本次切换必须使用全新的解析、预测、切块、检索导出、索引、数据库 schema 和版本库目录。** 旧 JSONL、旧 chunks、旧检索导出及旧版本库不能混入新主线；缺少新身份字段或指纹的检查点会失败关闭。程序不会自动删除用户旧文件，也不会改写原始文档。若中途中断，只能对同一轮新产物使用 `--resume`；输入或配置发生变化时换新输出目录重跑。

## 安装与无模型预处理

推荐在项目所在磁盘重建两个独立虚拟环境，不复制旧 venv：普通 `.venv` 负责标题、嵌入、检索、抽取和版本；`.venv-ocr` 只负责 Paddle 解析。二者由 `run_document_build.py --ocr-python` 连接，子进程顺序执行，不在同一进程混装 CUDA Torch 与 Paddle。

Windows 普通环境：

```bat
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-local-heading.txt
.venv\Scripts\python.exe -m pip install -r requirements-retrieval.txt
```

本地标题模型需要 GPU 时，应按 PyTorch 官方匹配命令为 `.venv` 安装 CUDA 版 Torch，并用 `python -c "import torch; print(torch.cuda.is_available())"` 检查；AWQ 模型另按模型卡安装兼容的 AutoAWQ。若 C 盘空间紧张，安装前把 `PIP_CACHE_DIR` 指到 D 盘，模型继续放在项目 `models/` 下。

Windows OCR 环境（项目已冒烟的 CUDA 12.9 组合）：

```bat
py -m venv .venv-ocr
.venv-ocr\Scripts\python.exe -m pip install --upgrade pip
.venv-ocr\Scripts\python.exe -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
.venv-ocr\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-ocr\Scripts\python.exe -m pip install -r requirements-paddleocr.txt
```

Linux 使用 `.venv/bin/python` 和 `.venv-ocr/bin/python`；后续 `scripts/<类别>/*.py` 及参数不变。无模型预处理使用普通环境即可：

```bat
.venv\Scripts\python.exe scripts\offline\run_parser.py --input "待处理目录" --output "var\prepared" --prepare-only --cpu-workers 4
```

`--prepare-only` 不加载任何模型。它仍会生成页图、原生对象、页包和 DocumentIR。纯文本、JSON、DOCX、PPTX、XLSX 等可保留原生正文；只有视觉页骨架时还没有可构建的正文块。

TXT/CSV/Markdown 等纯文本按 BOM、UTF-8、GB18030 顺序严格解码，并在 `native/objects.json` 的 `encoding` 记录实际编码；未知编码仍明确失败，不使用替换字符制造乱码。旧 Office（`.doc/.ppt/.pps/.xls`）不是由 Python 库直接读取二进制正文，而是通过 LibreOffice 转 PDF，再抽取文字层并保留页图；`.pps` 是老 PowerPoint 放映格式。LibreOffice 控制台输出按原始字节捕获，再按本地编码、UTF-8、GB18030 解码，避免中文 Windows 的转换日志导致 `UnicodeDecodeError`。

Office 转 PDF 后，PDFium 负责页图，MuPDF 只负责文字框；后者在每个文档的独立子进程中运行，并通过单独的事件文件逐页报告进度。`cannot create appearance stream for Screen annotations` 等原生诊断会保留到 `native/mupdf-worker.log`，摘要写入 `native/mupdf-worker.json`，可继续时不会伪报解析失败。若 MuPDF 直接终止进程，父进程会转为 `NativeProcessError`，错误包含原始源文件、最后开始页、退出码及 Windows 十六进制码；目录批处理将该文档记为 failed 并写 `job-error.json`，随后继续其他文件。此隔离不等于已经证明 Screen 警告就是原崩溃根因，也不覆盖直接 PDF 的 PDFium 渲染或后续 Paddle/OCR 原生终止。

轻量 OCR worker 的 stdin／stdout JSON Lines 协议固定为 UTF-8，父进程以二进制管道读取。Paddle 或原生库绕过 Python 日志重定向、直接写入 stdout 的 GBK／GB18030 中文日志会作为诊断信息解码并跳过，不再触发 `UnicodeDecodeError`；含中文 OCR 正文的响应仍必须是严格 UTF-8 JSON，非法协议立即报错而不是等到超时。编码回退和替换字符只用于外部命令诊断日志，不用于知识正文。

## 完整识别并生成 DocumentIR

在独立 `.venv-ocr` 中安装与本机 CUDA 匹配的 PaddlePaddle，再安装固定版本适配器依赖；不要装回普通 `.venv`。Windows/CUDA 12.9 的已验证示例为：

```bat
.venv-ocr\Scripts\python.exe -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
.venv-ocr\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-ocr\Scripts\python.exe -m pip install -r requirements-paddleocr.txt
.venv-ocr\Scripts\python.exe scripts\offline\run_parser.py --input "待处理目录" --output "var\parsed" --config config\parser.json
```

布局模型与 VLM 默认使用 `paddle_dynamic`，轻量 OCR 使用 `paddle_static`。Torch 仅供图像预处理，不要为了 Transformers 推理改装 CUDA 版 Torch；混合加载 Paddle 与 CUDA Torch 曾在 Windows 上引发 cuDNN DLL 冲突。Windows 下同进程固定先导入 CPU Torch，再导入 PaddleX／Paddle，OCR 子进程也在 PaddleOCR 前初始化 CPU Torch，避免 ModelScope 等依赖迟加载 Torch 时触发 `shm.dll`／cuDNN 冲突。原生 Paddle/SentencePiece 加载器对中文绝对路径存在兼容性问题，默认模型路径使用项目根目录下的 ASCII 相对路径，因此完整识别命令应从项目根目录执行。**项目根目录本身也应只含 ASCII 字符**：即使配置写 `models\\...`，底层仍可能通过中文当前目录生成绝对路径。项目已在中文目录时，可用 `mklink /J C:\\doc-platform "原项目路径"` 建立目录联接，再从 `C:\\doc-platform` 启动，无需复制模型或修改原文件。

轻量 OCR 使用 CPU 时，worker 默认传 `enable_mkldnn=False`，规避 Paddle 3.3.x 的 oneDNN／PIR `ArrayAttribute<DoubleAttribute>` 转换错误；GPU 路径不添加该参数。新版本若已验证兼容，可用 `PADDLEOCR_ENABLE_MKLDNN=1` 显式重新启用 CPU oneDNN。

VLM 默认只对明确 GPU OOM 的当前识别组执行最多两次像素上限减半重试（`vlm_oom_retries=2`），正常组始终使用原配置；`routes.jsonl` 的 `vlm_execution` 记录请求值、实际值和逐次尝试，重试耗尽仍失败关闭。详见 `docs/并行与实验说明.md`。

轻量 OCR 启动会依次打印 `[light-ocr] initializing`、`model initialized ...; sending READY` 和父进程收到的 `[OCR worker] READY`。`Creating model` 后的 `paddle.to_tensor` 是警告而非异常；首次静态图初始化可能需要等待。超过 `PADDLEOCR_WORKER_READY_TIMEOUT`（默认 600 秒）时，worker 会转储 Python 栈并退出，便于区分慢初始化和真实死锁。

PaddleOCR 上游 issue #17693 报告了相同依赖组合下 VL-1.6 本地 GPU 自回归解码的分配器无限等待。项目在导入 Paddle 前默认设置 `FLAGS_allocator_strategy=naive_best_fit`，worker 同步继承；用户可在启动进程前显式覆盖。该规避仍需在本机对真实 VLM 推理验证，不能由无模型单元测试代替。

`READY` 之后还会输出文档 `preparing/prepared/submitted/recognized`、运行时 `loading/loaded`，以及每页的 `layout started/finished`、`light OCR started/finished`、`VLM started/finished`。因此长任务可定位到具体文档、页和模型调用，不再以最后一条第三方 warning 猜测状态。排查悬挂时使用新的输出目录，并以 `--cpu-workers 1 --gpu-workers 1 --max-pages-per-document 1` 做单页最小复现；轻量 OCR 的启动／推理超时不等同于版面或 VLM 调用的超时。

默认模型目录：

```text
models/PP-DocLayoutV3_safetensors
models/PaddleOCR-VL-1.6
models/PP-OCRv6_small_det
models/PP-OCRv6_small_rec
```

设备与模型名通过 `.env.example` 中列出的环境变量配置。密钥和凭证不得放进配置或 Git。

## 上游阅读顺序与 crop 上下文

视觉页直接使用上游版面模型返回的区域顺序：`region.index` 同时成为 `Block.reading_order`，不再运行 XY-Cut，也不根据 bbox 二次排序。页级 `metadata.reading_order` 记录 `model_provided / layout_region_order` 和有序块 ID，便于审计。

全部 crop 识别完成后，每个 `routes.jsonl` 记录及对应 IR 块的 `metadata.context` 都会保存同页的 `previous`、`next` 上下文。每项包含邻块 `block_id`、区域序号、原始布局标签、识别原文、字符区间、完整长度和截断标志；页首的前文、页尾的后文为 `null`，不跨页拼接。当前块文本仍使用原有 `result/text`，不在上下文里重复保存。

默认每侧最多保留 300 个 Unicode 字符，前一块取末尾、后一块取开头，可通过 `config/parser.json` 的 `crop_context_chars` 调整。截断只影响内嵌上下文窗口，不修改 IR 正文；下游可凭 `block_id` 回查完整邻块。

## 表格结构规范化与原生表格

表格块不再只是"一段 HTML 文本流"。`table_structure.py` 把识别文本确定性地规范化为 `table-structure.v1`，`pipeline.py` 在表格块上挂 `metadata["table_structure"]`；无法解析时标 `table_structure_error=unparsed_table_text`，保留原文、不猜结构。三种来源按顺序尝试：

- HTML `<table>`：识别 `thead/th`、`rowspan`、`colspan`；
- OTSL 标记流：`<fcel>`／`<ecel>`／`<lcel>`／`<ucel>`／`<xcel>`／`<nl>`；
- Markdown 管道表。

结构对象保存 `row_count`、`column_count`、`header_row_count`、`header_row_indexes`、`cell_count` 和逐单元格的 `row_index/col_index/row_span/col_span/text/is_header`，以及解析告警（超行数、超列数、合并缺起点、合并起点冲突）。单元格坐标是**表格内逻辑行列**，页面定位仍由块级 `source_refs` 提供；上限为 2000 行、200 列、单格 2000 字符。`validate_table_structure` 对字段缺失或越界一律失败关闭。

原生电子文档的表格结构是精确的，因此直接读库给出的合并信息，不经过 OCR，也不从文本反推：

| 来源 | 横向／纵向合并 | 表头判定 |
|---|---|---|
| DOCX | OOXML `w:gridSpan`／`w:vMerge`（`restart` 为起点，缺省或 `continue` 为续接） | 只认显式 `w:tblHeader`，没有则 `header_detection=none` |
| XLSX | openpyxl `merged_cells` 换算跨度 | 只能给候选，显式标 `first_row_heuristic` |
| PPTX | python-pptx `is_merge_origin`／`span_width`／`span_height` | 只认 `table.first_row`，否则 `none` |

行列索引会重映射成稠密逻辑索引，Excel 里跳过的空行不会让结构错位。原生通道的表格保持独立块并携带精确结构，不再拼进段落文本；`native/objects.json` 的 `table_structures` 与 `tables` 按下标对齐。

### 行级检索记录

表格本身仍是原子知识单元。`table_rows.py` 由表格结构确定性派生 `retrieval-table-row.v1`，与图题代理（`retrieval-asset-search.v1`）同一思路，**两者都在导出层生成**：

- 行文本只由表格自己的单元格按"表头：值"拼出，没有表头时退回"第 N 列"，不生成描述、不做改写；
- `body_text` 保持为空，`derivation=derived_table_row_not_original_body`，回答器不得把它当逐字原文；
- 行分组 chunk 只覆盖部分行时按 `table_row_scope` 过滤，并必须能通过结构的 `source_row_numbers` 映射回原始行号；映射不到就整块跳过，宁可少派生，也不让同一逻辑行被多个分组重复声明成独立证据；
- 表头行本身不派生行记录；`unit_id` 形如 `<unit_id>:table:<block_id>:row<row_index>`，重复即失败。

导出层对正文、图题代理与行记录统一做内容寻址向量化并构建 BM25，索引层只装配，`manifest.json` 记录 `table_row_count` 与 `table_row_policy=derived_from_table_structure_rows_only`。事实索引不接受行记录。加载索引时校验三件事，任一不符失败关闭：`table_row_count > 0` 但 `table-rows.jsonl` 缺失、行数与清单不符、文件里混入非 `retrieval-table-row.v1` 的记录。当前 pgvector／Milvus 仍只接受纯正文 dense，含行记录或图题代理的索引会在连接或建库前明确拒绝并提示使用本地 dense。

## 标题／正文二分类

标题／正文判定支持三种显式模式；分类器只输出判定，章节树由独立构建步骤恢复：

- `native`（默认）：完全信任 DOCX 的显式 Heading／Title 样式和 OOXML 大纲级别，有原生标题证据则为 `heading`，否则为 `body`。不加载模型，`confidence/scores` 为 `null`，不伪造概率。
- `zero-shot`：调用 OpenAI 兼容的通用指令模型，无需训练或微调；已有原生标题不发送给模型，模型只补充缺失证据。每次请求包含当前块、前后块和上游标签，模型只接收 `b0/b1/...` 临时代号，程序校验完整覆盖后映射回真实块 ID，避免抄写长哈希出错。缺块、重复、未知 ID 或非法层级均明确失败。
- `transformer`：加载微调后的预训练 Transformer。模型输入为“当前块＋前一块＋后一块”，当前块置首以避免被右侧截断；没有训练产物时会明确失败，不会用随机初始化分类头生成结果。

DOCX 预处理会把原生标题证据保存到 `native/objects.json` 的 `structure`，再与 LibreOffice 渲染后的原生文本块对齐。只有规范化全文相同且匹配唯一时才传递证据；重复标题文本会标记 `ambiguous_exact_text`，不会任选一个。该证据随后进入 crop 的 `metadata.native_structures`。因此 native 模式是“信任已明确对齐的原生结构”，不是根据短文本或字体猜标题；未对齐的块按正文处理。

PDF 原生文本块与版面 crop 的匹配仍要求 `native_min_coverage=0.9`，另以 `native_bbox_tolerance=4.0` 像素处理两个引擎之间的取整和文本基线边界差异。容差只参与覆盖率计算，不扩大实际 crop，也不接受大面积欠覆盖；设为 0 可恢复严格几何包含。命中的原生块继续记录在 `native_block_ids`，避免首行因数像素突出版面框而静默消失、后续行却正常进入 IR。

DOCX 自动编号列表另从 OOXML `numPr/numbering.xml` 提取，保存到 `lists` 和 crop 的 `metadata.list_structures`，包括文档内 `num_id`、层级、序号、编号格式和渲染前缀。自动编号段落不会被编号标题规则提升为章节；`num_id` 只用于当前文档，不作为跨版本稳定身份。标题样式与列表编号同时存在时，标题角色优先。

训练标签只有一种格式，由 `scripts/debug/annotate_disagreements.py` 产出（append-only）：

- 人工标注：`{document_id, block_id, decision: heading|body|uncertain, text_sha256, reviewer, confirmed_at, evidence{...}}`，同一块取最后一条。训练前按 `text_sha256` 复核正文，对不上或旧记录没有指纹的块整块排除并打印条数，不退回 consensus——重新解析后 `block_id` 稳定但正文已变，旧结论不能静默套上去。

仓库当前的训练入口是下面这条（`--dry-run` 只构造数据集并打印统计）：

```bat
.venv\Scripts\python.exe scripts\headings\train_heading_encoder.py --parsed "var\parsed2" --predictions "DeepSeek=var\probe-deepseek.jsonl" --annotations "var\heading-annotations.jsonl" --features text+raw_label --split document --base-model "models\rbt3" --output "var\heading-model-exp01" --epochs 1 --batch-size 16 --max-length 128 --device cpu
```

标签优先级 = 人工标注 > consensus；`--consensus-voters models+ocr`（默认）除模型预测外还会把 OCR 拉进投票，再通过 `--predictions` 塞进 0.6B 时正样本会被压到 100 出头，真要训先决定投票方（`--consensus-voters models` 或 `--label-policy source:DeepSeek`）。图题／表题／视觉脚注（`caption`、`figure_title`、`figure_caption`、`image_title`、`image_caption`、`table_title`、`table_caption`、`vision_footnote`，统一定义在 `src/heading_labels.py`）即使被标成 heading 也整块排除并打印条数、写进 `training_summary.json` 的 `excluded_caption_headings`，避免把"图5 ……"或页脚公司名学成章节标题；标签是 body 的这类块保留作负例。评估泛化必须用 `--split document`；`--features` 不是 `text` 时推理端必须复用训练脚本的 `build_input_text`——`TransformerHeadingClassifier` 加载时会读 `training_summary.json` 的 `features`，非 `text` 直接报错（旧 summary 没有该字段按 `text` 处理），不会静默把错配的输入喂进模型。

训练与验证怎么隔离由 `--split` 决定：`document` 按文档切，`random`（默认）会把同篇相邻块同时放进训练和验证，指标偏乐观；单文档数据无论哪种切法都没有验证集，不能据此报告泛化精度。训练环境需要 PyTorch、Transformers 和 safetensors，建议与 PaddleOCR 推理环境分开，按本机 CUDA 版本安装 PyTorch。`training_summary.json` 保存超参数、文档划分、类别权重及每轮标题类 F1／混淆矩阵。

离线预测生成独立 JSONL，不覆盖 IR。无需训练的原生模式：

```bat
.venv\Scripts\python.exe scripts\offline\classify_headings.py --input var\parsed --mode native --output var\heading-native.jsonl
```

需要已微调模型的模式：

```bat
.venv\Scripts\python.exe scripts\offline\classify_headings.py --input var\parsed --mode transformer --model var\heading-model-exp01 --output var\heading-predictions-exp01.jsonl
```

无需微调的通用模型模式（PowerShell；地址按实际部署修改）：

```powershell
$env:HEADING_MODEL_BASE_URL = 'http://127.0.0.1:8000/v1'
$env:HEADING_MODEL_NAME = '你的模型名'
$env:HEADING_MODEL_API_KEY = '你的密钥'
.venv\Scripts\python.exe scripts\offline\classify_headings.py --input var\parsed --mode zero-shot --output var\heading-zero-shot-exp01.jsonl
```

API 密钥只能放当前终端或权限受限的本地 `.env`，不得写入命令行参数、脚本、清单或 Git。零样本结果中的 `confidence/scores` 仍为 `null`，不将模型自报数值当作校准概率。

默认每次请求设置 `max_tokens=4096`。思考模型若只返回 `reasoning_content` 而 `content` 为空，可提高 `--max-tokens 8192`，并在 Qwen 兼容服务上使用 `--disable-thinking`。对于忽略关闭思考开关的服务，程序会尝试读取 `reasoning_content`，但其中必须是合法预测 JSON，并继续通过块覆盖、短 ID 和层级校验；普通推理文字不会被接受。服务不支持 JSON 模式时使用 `--without-response-format`；若服务拒绝思考扩展字段，则去掉 `--disable-thinking`，不要混用失败实验的输出目录。

小模型可能把上游 `raw_label` 抄进预测标签。程序会把语义明确的 `text/paragraph/body_text/正文` 归一化为 `body`，把 `title/doc_title/paragraph_title/section_heading/标题` 归一化为 `heading`，并在该行保留 `raw_model_label` 供审计；标题仍须满足 `heading_level=1..6`。正文若多填了无意义的层级，程序归一为 `null` 并保留 `raw_model_heading_level`，不做无谓重试。其他未知标签、缺块、重复块、未知 ID 或非法 JSON 会触发当前批次的有界纠正重试，默认最多 2 次。若多块批次持续失败，程序会自动二分拆批，最终退到单块重试，不会遗漏块或接受不完整结果；只有单块仍非法才失败关闭。

对于“单块 JSON 非法，但模型擅自增加 body 等字段并复述原文”的已观测形态，程序可在严格条件下只提取白名单字段：必须只有一个正确 `block_id`、一个 `label`，`heading_level` 不得有歧义；多余正文字段直接丢弃，预测行记录 `format_recovery=whitelist_fields_from_invalid_json`。未知／重复 ID、缺字段或任何歧义都不能从非法 JSON 恢复。对于合法 JSON 中同一 ID 的重复预测，只有规范化后的判断完全一致才折叠，并记录 `duplicate_consensus=identical_predictions_collapsed`；label 或标题层级冲突仍失败关闭。模型虚构额外块 ID 时，只有所有真实请求块均已完整、合法回答，才丢弃额外项并记录 `discarded_extra_block_ids`；真实块缺失仍失败，未知 ID 不会进入预测结果。纠正提示只提供真实候选 ID 和文字规则，不包含可能被小模型照抄的占位输出值；重试和最终异常会附带截断的模型原始响应，便于区分 JSON 语法错误、缺块和字段错误。

上游 `raw_label` 可以辅助预标注，但若直接把它当全部真值，模型最多学习复现上游判断；要纠正标题误判，仍需人工复核和独立测试文档。

### 直接使用 models/ 下的 HF 量化模型

`--local-model` 由 Transformers 直接加载 Hugging Face 本地模型目录，不需要 Ollama、vLLM、API 地址或密钥。目录必须包含 `config.json` 和相应 Tokenizer／权重；加载固定使用 `local_files_only=True`，不会静默联网换模型。原始与 AWQ／GPTQ 等量化模型均走这一入口，具体量化运行时由模型配置和依赖决定，代码不绑定模型名或参数量。

以 AWQ 模型为例，在项目根目录下载：

```powershell
py -m pip install -U huggingface_hub
hf download Qwen/Qwen2.5-3B-Instruct-AWQ --local-dir "models\Qwen2.5-3B-Instruct-AWQ"
```

复用与 OCR 一致的 PyTorch CUDA 环境，并安装本地推理依赖：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-local-heading.txt
.venv\Scripts\python.exe -m pip install autoawq
```

AutoAWQ 与 PyTorch／Transformers 存在版本耦合，安装器若试图大幅降级现有环境，应先停止并另建隔离环境，不要破坏已经可用的 OCR 环境。AWQ 的 Transformers 官方加载方式也是 `AutoModelForCausalLM.from_pretrained(..., device_map="auto")`，量化方法记录在模型 `config.json` 中。

随后直接运行，不需要设置 `HEADING_MODEL_BASE_URL` 或 `HEADING_MODEL_NAME`：

```powershell
.venv\Scripts\python.exe scripts\headings\build_docx_heading_dataset.py --input "datasets\raw-docx" --output "datasets\hf-awq-global-exp01" --local-model "models\Qwen2.5-3B-Instruct-AWQ" --hierarchy-mode global --batch-size 8
```

独立标题分类也支持同一目录：

```powershell
.venv\Scripts\python.exe scripts\offline\classify_headings.py --input var\parsed --mode zero-shot --local-model "models\Qwen2.5-3B-Instruct-AWQ" --output var\heading-hf-local-exp01.jsonl
```

本地 Transformers 模式不把 `response_format` 伪装成服务端 JSON grammar 约束，而是对单块分类和 `streaming/streaming-context` 层级恢复使用 token 前缀候选约束：分类只允许一个 `body` 结果或六个 `heading`＋1～6 级结果；层级只允许输出当前 `active_path` 中某个完整 `parent_id` JSON。多块输入在程序侧拆成单块，模型不能创造块 ID、额外字段、非法父节点或畸形 JSON。`global` 因输出是完整变长序列，仍走自由生成＋严格校验。约束只保证结构和引用合法，不保证标题／父子关系的语义判断正确，仍需抽查。

`device_map="auto"` 可能选择 CPU，因此加载后会打印 `[local-hf] READY ... actual_device=...`；CPU 会另发慢速警告。每次生成均打印序号、实际设备、输入 token 上限、完成 token 数、耗时和 `constrained_candidates` 候选数。显式 `--device cuda:0` 时若 `torch.cuda.is_available()` 为 false 会立即失败，不会静默退回 CPU；CUDA PyTorch 建议放在独立标题环境，避免破坏已验证的 PaddleOCR 环境。输入达到 1024 token 时，每次生成并解码完成后都会先解除临时 GPU 张量引用，再调用 CUDA `empty_cache()`；每份文档层级预测结束后还会做一次文档边界清理。日志打印释放前后的 allocated／reserved MiB。清理只针对当前进程未使用的缓存，模型与 tokenizer 保持加载，已完成的文档检查点不受影响；长原生文档不再等数百个块全部结束后才清理。该措施用于避免文档内及文档间缓存继续积累，不承诺消除 Windows WDDM 的共享显存换页。伪模型单元测试只验证本地加载调用、候选集合与 token 前缀约束，真实模型语义质量必须在本机另做对照实验。

### OCR 结果：同一 Qwen 完成标题识别与层级恢复

对已有 `page_result.json` 批次增加 `--hierarchy-mode` 后，第一阶段由 Qwen 补充标题／正文判断，第二阶段仍使用同一模型实例，为缺少原生／明确编号锚点的标题选择 `parent_id`，程序统一计算最终层级。视觉页继续读取 `page_result.json`；TXT／JSON 等没有视觉页的 `native_only` 文档直接读取其 DocumentIR 原生文本块，不伪造 OCR 中间产物，也不会与视觉页重复加载。原生块超过 6000 Unicode 字符时使用 `newline_pack_v2`：优先保留完整换行，将连续行装入一个块，只有单行自身超限才硬切；所有块仍以连续字符区间无损覆盖原文，保留原块 ID、派生块 ID、阅读顺序和 `native_char_start/end`，不把数十万 token 的整份 JSON 一次性送入模型。该分段属于 parser 的原生文本生成阶段，与 OCR 页块生成同属 DocumentIR 构建，不要求额外命令。`classify_headings.py` 每次启动还会在读取续跑检查点前自动迁移旧版超长 IR：备份原 IR，并只移除受影响文档的陈旧预测；`scripts/debug/reflow_native_ir.py` 仅是调用同一共享函数的备用独立入口，正常流程无需运行。PP-DocLayoutV3 的 `raw_label` 和前后文仍作为输入证据保留；该步骤不重新 OCR，也不覆盖原始输入文件。

```powershell
.venv\Scripts\python.exe scripts\offline\classify_headings.py --input "var\parsed-exp05" --mode zero-shot --local-model "models\Qwen3-0.6B" --hierarchy-mode streaming --disable-thinking --batch-size 8 --output "var\heading-qwen-streaming-exp01.jsonl"
```

`streaming` 使用根到上一标题的活动路径；也可选择 `streaming-context` 或 `global`。层级请求中的当前标题、活动路径、前后文、最近关闭标题及 global 标题序列均只发送最多 512 Unicode 字符的预览，超长时追加省略号，避免误识别的长文本把几千 token 反复带入每次父节点选择。预览不修改原始 `HeadingExample.text`、DocumentIR、块 ID、预测 JSONL 或最终章节树；标题／正文分类仍读取原文。程序按 `document_id` 逐文档分类和建树，批量输入不会共享标题栈。输出 JSONL 中 `hierarchy_parent_id` 是真实父块 ID，`hierarchy_source` 区分编号锚点、程序根节点和模型决策。

层级提示词不再用不存在的 `h003` 作输出示例，避免小模型照抄。流式请求只向模型提供当前标题文本，不提供当前 `hXXX` 编号；该编号仅留在程序内部用于映射和诊断，避免模型把自己选成父节点。模型能看到的父节点 ID 仅来自 `active_path`。若模型仍返回非法父节点或非法 JSON，程序会把当前标题、真实 `block_id` 和合法候选 ID 回喂，默认最多纠正重试 2 次；纠正提示不包含当前标题编号、虚构或占位 `parent_id`。只有返回活动路径中的已有 ID 才接受，持续非法仍失败关闭，并在异常中列出诊断信息，不会静默改挂 root。重试日志会输出到终端。

层级预测按文档落盘：每份文档完整分类和恢复层级后立即写入目标 JSONL 并 flush，终端打印 `checkpoint saved`。每行同时保存 `input_fingerprint` 与 `run_fingerprint`：前者绑定该文档全部真实模型输入但排除实验目录路径，后者绑定模型、端点摘要和层级／生成参数。任务中断后，对同一输入、模型、参数和输出文件增加 `--resume`，只有块集合完整且两个指纹都相同的文档才跳过；内容、模型配置变化或检查点行不完整都会明确失败，不会复用陈旧预测。旧版没有指纹的预测文件不能续跑。非续跑模式仍拒绝覆盖已有输出。

批量预测文件可直接传给任一单文档切块命令；下游只读取当前 `document_id` 的预测，旧版缺少 `document_id` 的预测仍执行严格未知块校验：

```powershell
.venv\Scripts\python.exe scripts\offline\build_chunks.py --input "var\parsed-exp05\documents\100.png\results\document.json" --predictions "var\heading-qwen-streaming-exp01.jsonl" --mode hybrid --output "var\chunks-100-qwen-exp01"
```

## 无 OCR 的 DOCX 标题数据集生成

当原始 DOCX 没有 Heading 样式时，可以直接读取 OOXML 段落和表格，不运行 OCR／版面模型。通用模型只判断缺少原生证据的段落；已有 Heading 样式保持优先。标题识别与层级恢复是两个阶段：前者回答“是不是标题”，后者让模型选择 `parent_id`，程序统一计算 `heading_level=parent.level+1`，不再把局部批次猜测的绝对层级当成可靠全局结构。随后按原生段落下标回写 `Heading 1..6`，不会按重复文本猜段落，也不会覆盖原文件。

```powershell
$env:HEADING_MODEL_BASE_URL = 'http://127.0.0.1:8000/v1'
$env:HEADING_MODEL_NAME = '你的模型名'
$env:HEADING_MODEL_API_KEY = '你的密钥'
.venv\Scripts\python.exe scripts\headings\build_docx_heading_dataset.py --input "datasets\raw-docx" --output "datasets\styled-exp01" --batch-size 8 --hierarchy-mode streaming
```

`--hierarchy-mode` 支持四种可对照实验的模式，模型名、服务地址和规模始终由参数或环境变量决定，代码不绑定 7B 或任何固定模型：

- `none`：不恢复父子关系，所有标题（包括原生 Heading 和明确编号标题）都平铺为一级，不调用层级模型，作为 baseline。
- `streaming`：逐个处理无锚点标题，只发送当前标题和“根到上一标题”的活动路径；模型只能选择 `root` 或路径内节点，天然拒绝未来引用和环。
- `streaming-context`：在活动路径之外增加当前标题前后文和最近最多三个已关闭标题，便于比较上下文是否值得额外输入。
- `global`：一次发送完整有序标题短清单，模型只为无锚点标题选择任意前序标题作为父节点；程序严格检查缺块、重复、未知 ID 和未来父节点。

原生 Heading／大纲级别与明确编号规则始终优先，不为这些标题调用第二次模型。每个标题的首个根节点由程序确定，不伪记为一次模型决策。各模式应分别使用新的输出目录，例如 `styled-none-exp01`、`styled-streaming-exp01`、`styled-context-exp01`、`styled-global-exp01`，不得混合两次实验产物。

这里的“原生结构”是 Heading／Title 样式及 OOXML `outlineLvl`，不是页面上可见的自动目录文本。可见目录可能过期或手工改错，而且重复进入正文会污染知识库，因此不作为最高优先级结构来源。

另提供完全无模型的纯原生 baseline：

```bat
.venv\Scripts\python.exe scripts\headings\build_docx_heading_dataset.py --input "datasets\raw-docx" --output "datasets\native-only-exp01" --native-only
```

`--native-only` 不需要模型地址、模型名或密钥，只把显式原生标题纳入章节树并保留其原生层级；普通段落即使写成“第一章／1.1”也不会被提升为标题。它与 `none` 的区别是：`native-only` 检验“原生结构本身能恢复多少”，`none` 检验“所有标题完全平铺时会怎样”。纯原生结果在 manifest 中记录 `heading_mode=native`、`hierarchy_mode=native`、`model=null`。

每次实验使用新的空输出目录。每个文档生成：

```text
documents/<原文档名>/
  document.json              # 逐段／逐表 DocumentIR，保留 native_id 和段落下标
  heading-predictions.jsonl  # 标题判定、真实父块 ID、最终层级与各自来源
  chapter-tree.json          # 可直接查看的章节树、标题路径和判定来源
  chapter-groups.json        # 后续 parent/child 切块输入
  styled.docx                # 带 Heading 样式的新文件，可在 Word 导航窗格查看
```

`heading-predictions.jsonl` 中，`hierarchy_parent_id` 是真实父块 ID，`hierarchy_source` 区分 `native`、`explicit_numbering`、`document_root`、各模型模式和 `baseline_no_tree`。`dataset-manifest.json` 汇总 `hierarchy_mode`、实际层级模型决策数、树最大深度、章节数、原生／模型标题数、警告数和新 DOCX 路径。这里没有自动插入可见目录，避免目录文本与正文重复进入知识库；如果需要 Word 目录，可在 `styled.docx` 中通过“引用 → 目录”生成。真实模型质量仍需在独立人工复核集上评估，单元测试中的假响应只验证数据流、格式校验和回写正确性。

继续生成两层父子块时，必须把同一份预测显式传给切块器：

```bat
.venv\Scripts\python.exe scripts\offline\build_chunks.py --input "datasets\styled-exp01\documents\demo\document.json" --predictions "datasets\styled-exp01\documents\demo\heading-predictions.jsonl" --mode hybrid --output "var\chunks-exp01"
```

重放 `none` 实验时，独立建树和切块都额外传入 `--flat-headings`，保证下游不会从原生样式重新恢复旧层级：

```bat
.venv\Scripts\python.exe scripts\offline\build_chapter_tree.py --input "datasets\styled-none-exp01\documents\demo\document.json" --predictions "datasets\styled-none-exp01\documents\demo\heading-predictions.jsonl" --mode hybrid --flat-headings --output "var\tree-none-exp01"
.venv\Scripts\python.exe scripts\offline\build_chunks.py --input "datasets\styled-none-exp01\documents\demo\document.json" --predictions "datasets\styled-none-exp01\documents\demo\heading-predictions.jsonl" --mode hybrid --flat-headings --output "var\chunks-none-exp01"
```

## 确定性章节树与结构 groups

章节树按 `page_no/reading_order` 的物理顺序构建，不用坐标二次排序，也不把树遍历顺序当成正文顺序。标题证据优先级为原生 DOCX 结构、可选 Transformer 预测、上游布局标题；普通段落中的显式“第一章／1.1”编号可保守补充层级。列表、表格、公式和带句末标点的编号正文不会被编号规则提升为标题。完全没有标题时保留根节点下平铺，层级跳跃只记录警告，不伪造缺失章节。

**层级推导默认走确定性规则（`ChapterTreeConfig.deterministic_heading_levels=True`）**，不再直接采用零样本模型逐块猜的 `heading_level`（实测 7B 会把十个并列的“线路一…线路十”猜成 `1,1,2,1,2,3,4,4`）：

- 原生大纲／块元数据的明确层级优先保留；
- 显式编号按文档内出现的类型归并为连续层级：`第X编/章/节`、`一、`、`（一）`、`I.`、`A.`、`1.`／`1.1`／`1.1.1`；同一文档原生大纲只覆盖部分标题时，用带明确层级的编号标题标定该编号类型的基准级别；
- 无编号但共享同一模板前缀的并列标题（“线路一：…”“线路十：…”，“Exercise 1:…”“Exercise 2:…”）识别为同级兄弟（`basis=sibling_family`），不因模型或逐块猜测互相嵌套；
- 其余无编号标题回退到一级、平铺为并列章节，不伪造嵌套；`block_decisions[].level_basis` 记录 `document_title / explicit / numbering / sibling_family / default`。

`drop_body_like_headings=True` 还会在建树时拒绝明显像正文或题注的非原生标题候选并记 `body_like_heading_rejected` 警告：`第X条 …`、以 `。；.;` 结尾、长度超过 120 字、长句含句号，以及 `图1`／`Listing 1` 这类题注前缀；普通段落编号提升也拒绝句中含 `。；！？，,` 的块，避免 OCR 切断的正文句被当成编号标题。

```bat
.venv\Scripts\python.exe scripts\offline\build_chapter_tree.py --input "var\parsed\results\document.json" --output "var\chapter-tree-exp01" --mode native
.venv\Scripts\python.exe scripts\offline\build_chapter_tree.py --input "var\parsed\results\document.json" --output "var\chapter-tree-exp02" --mode hybrid --predictions "var\heading-predictions-exp01.jsonl"
```

`--mode native` 只信任原生标题；`upstream` 使用上游标签和显式编号；`hybrid` 合并三类证据。`hybrid` 下预测为 heading 的图题／表题／视觉脚注（`raw_label` 属于 `CAPTION_RAW_LABELS`）不会提升为章节节点，并记录 `caption_heading_prediction_rejected` 警告——与训练侧排除口径共用 `src/heading_labels.py`，`zero-shot` 的预测也不会再把"图5 ……"或页脚公司名带进章节树。输出目录必须为空，且不修改 `document.json`。每份输出包含：

- `chapter-tree.json`：`chapter-tree.v1`，保存任意深度节点、标题路径、块归属、判定来源、层级跳跃警告和覆盖自检。
- `chapter-groups.json`：`chapter-groups.v1`，保存扁平结构 groups。空祖先标题并入首个有正文的后代，尾部纯标题保留为显式 heading-only group；每个输入块恰好覆盖一次。后续 CDC 只生成 parent/child 两层，不增加孙块。

## 统一结构策略与两层父子块

正式知识构建只有 `DocumentIR → chapter-groups.v1 → structural-chunk.v1` 一条主链。`chapter_tree` 是完整章节树策略，可消费原生结构、上游标签、显式编号和标题预测；`native_fixed` 是仅使用可信 DOCX 原生标题的固定基线，不消费预测、不做编号提升。两种策略只在 groups 之前的结构判定不同，之后共用 CDC、原子边界、检索导出、知识抽取和版本管理。旧的标题栈、同页合并、长度切分生产器已删除，不再是备选正式入口。

普通文档不再对整篇执行 `clause/section/item/paragraph` 四选一：章节树决定 group 和完整 parent。连续普通正文不再按 800 字贪心错位，而是整体运行 `cdc-natural-text-v1`：32 个 Unicode 字符的有界滚动哈希产生内容定义候选点，再向前后 64 字符内的自然边界吸附。默认最小／目标／最大长度为 400／800／1600 Unicode 字符；候选点不保证恰好间隔 800 字，1600 是没有合适边界时的普通正文硬上限。

自然边界依次为空行、句末标点、单个换行、逗号／顿号／冒号；英文句点只有伴随空白或文本结尾时才作为句末，`v2.1`、`3.14` 不会被当成句号。达到最大长度仍无候选点时，从目标到上限之间选择最后一个最强自然边界，完全没有才硬切并记录 `cdc_hard_character_boundary`。CDC 每版独立重算，不读取旧切点，也不保存滚动哈希历史。

DOCX 自动列表项及显式续段、表格、公式和代码保持原子单元；明确的“第一条／第二条”仍是 child 的优先边界和 `clause_path`，不额外伪造章节或 parent。章节标题跟随其下第一个条款，不单独形成标题 child。CDC 区间会映射回一个或多个原 IR 块，保留 `logical_text_span` 和证据字符区间；标点和原始正文均不丢弃。

```bat
.venv\Scripts\python.exe scripts\offline\build_chunks.py --input "var\parsed\results\document.json" --output "var\chunks-exp01" --structure-strategy chapter_tree --mode hybrid --predictions "var\heading-predictions.jsonl"
.venv\Scripts\python.exe scripts\offline\build_chunks.py --input "var\parsed\results\document.json" --output "var\chunks-native-fixed-exp01" --structure-strategy native_fixed
```

批量切块直接使用跨平台 Python 入口，不依赖 PowerShell／bash 循环；它复用一份全量预测，递归发现任意目录下的合法 DocumentIR `document.json`，不按目录名称或是否伴随 `page_result.json` 排除来源。仅排除本次输出根目录，避免读取自己正在生成的产物。逐文档保存结果，失败记录后继续，已完整通过的文档可跳过：

```bat
python scripts/offline/build_chunks_batch.py --input var/full-exp01 --predictions var/full-exp01/heading-qwen-streaming-gpu04.jsonl --output-root var/full-exp01/chunks-qwen-gpu05 --mode hybrid
```

根目录的 `batch-manifest.json` 保存输入、结构策略、预测 SHA256、每份文档状态和错误。`chapter_tree` 批量模式要求全量预测；`native_fixed` 批量模式不传 `--predictions`，误传会直接拒绝。`self_check.json` 另存 `checkpoint_fingerprint`，绑定当前 DocumentIR、该文档预测、结构策略、切块／层级配置及源资产当前字节哈希；只有完整性通过且指纹一致才跳过，指纹变化会拒绝陈旧产物并要求新输出目录。同一路径图片被替换也会使检查点失效。若文档已有不完整的失败目录，程序不会自动删除或复用；换一个新 `--output-root` 即可。`chapter_tree` 仍有正文块而预测缺失或覆盖不完整时失败关闭，并报告缺失数量和块 ID，不静默退回无 Qwen 的建树。真正的空 IR，或所有块均被明确排除的文档，没有可预测正文，可以合法输出零 parent／child 并通过完整性校验。新增检查文件后，DocumentIR 数量可以大于旧预测覆盖数；先用同一 `classify_headings.py --resume` 补齐新增文档，再续跑批量切块。

输出 `chunks.jsonl`（全部 parent 在前、child 在后）、`chapter-tree.json`、`chapter-groups.json`、`preprocessing.json`、`decision.json`、`self_check.json` 和 `asset-manifest.json`。有真实资产时还会写入 `assets/<SHA-256 前两位>/<完整 SHA-256>.<安全扩展名>`；相同内容去重，原始 `asset_refs[].path` 保留作溯源，新增 `asset_refs[].file` 记录受管路径、SHA-256、字节数和 MIME。绝对路径、路径穿越、逃逸 symlink、缺失文件及哈希不一致均失败关闭，原始 DocumentIR 和源资产不改写。对带 `source_path`／`content_hash` 的正式 DocumentIR，还会输出 `source.json` 和 `source/original.<扩展名>`：原件在切块时固定，清单记录规范化原始路径、SHA-256、快照相对路径和字节数；当前原件与 DocumentIR 哈希不一致时失败，不生成可发布构建包。每个 group 必定有一个 parent 和至少一个 child；短组父子正文相同是正常行为。Qwen 预测先按完整 IR 校验，真正不存在的块 ID 仍然失败；页眉、页脚、目录等已排除块上的合法预测不会送入章节树，数量记录在 `decision.json` 的 `prediction_input_count` 和 `prediction_excluded_count`。空字符串 IR 块不参与 CDC 文本渲染，以免产生仅含分隔符的伪正文；其原始来源通过 `source_only_empty_block_ids` 挂到同组 child，不增加检索文字。每个 chunk 继续携带 `content_kinds`、`asset_refs`、`quality_status`、完整 `block_metadata` 和 `page_contexts`，公式、表格、题注、资产及页面路由信息不在切块时拍平丢弃；未提供质量信息保持 `unknown`。校验器会独立检查正文切片、父子成员、来源定位、字符区间、模态／资产／质量／页面信息和 JSON Pointer；`child_source_coverage` 失败时会报告 parent、缺失块和多余块。PPT／Excel 继续走显式格式通道，但也包装为同一 `chapter-groups.v1`。

共享前处理还会保守生产跨页表格 `proposed` 候选：只检查过滤显式页眉页脚后的相邻物理页首尾正文表格，要求列数已知且一致，并具有明确续表标记或逐单元格完全相同的可信重复表头。候选及证据写入 `preprocessing.json`；不同表头、列数不明或冲突、中间隔有标题／正文、横向拼表均不生成候选。

### 跨页段落续接候选与自动接受策略

`cross_page_paragraphs.py` 对相邻物理页的段落边界做确定性多信号打分，只产出 `proposed`，与表格候选同构：候选带 `accepted=False`／`status=proposed`／`merge_requires=explicit_acceptance`。

强信号包括括号引号跨页未闭合、编号续接（前页出现第 N-1 条／项、后页以第 N 条／项开头）、前页以未完成虚词结尾、后页以承接词开头；中信号包括前页以逗号顿号冒号结尾、页边界几何（前页块贴近页底且后页块贴近页顶）与缩进对齐。句末标点、右侧以新编号开头等结构性证据直接阻断提案。

分档规则：

- `high`：至少两条强信号，建议合并，仍需显式接受；
- `medium`：一条强信号或至少两条中信号，"可能连续"，必须人工复核；
- `none`：其余情况保持独立，不产生关系。

单条强信号不给 `high`，是因为"以'的'结尾"这类规则在完整句里也会出现。

是否接受由 `src/doc_chunking/config.json` 的 `preprocess.cross_page_auto_accept` 决定，默认 `{"table": true, "paragraph": "no"}`：

| 键 | 取值 | 含义 |
|---|---|---|
| `table` | `true`／`false` | 跨页表格候选是否自动接受，默认接受 |
| `paragraph` | `no`／`high`／`medium` | 跨页段落候选接受到哪一档，默认不合并；`medium` 同时接受 high 与 medium |

接受只是把关系标成 `accepted`，真正合并仍由 `preprocess_document` 的门禁执行，依赖、页码连续性、类型一致性与端点存在性等检查一条都不会少；未接受的候选一律以 `relation_not_explicitly_accepted` 拒绝合并。逐条决策写入 `preprocessing.json` 的 `cross_page_policy` 与 `cross_page_decisions`，`decision.json` 另记 `proposed_cross_page_table_count`、`proposed_cross_page_paragraph_count`、`cross_page_auto_accepted_count` 和 `cross_page_pending_count`。

独立查看某个 DocumentIR 的段落边界判定（含未提案的 `none` 边界与原因），不改写输入：

```bat
.venv\Scripts\python.exe scripts\debug\inspect_cross_page_paragraphs.py --input "var\parsed\results\document.json" --json
.venv\Scripts\python.exe scripts\debug\inspect_cross_page_paragraphs.py --input "var\parsed\results\document.json" --all
```

## M2 统一知识单元导出

`native_fixed` 和 `chapter_tree` 已在切块前共享同一契约，并继续共用同一个检索适配器，不让向量化、版本管理或结构化压缩分别理解两套字段。适配器只消费单文档 `chunks.jsonl`，非空 child 导出为 `retrieval-unit.v1`，有文本 child 的 parent 导出为独立的 `retrieval-parent.v1`；`embedding_text` 原等于 child 的 `text`，不去标题、不去重、不改写。含资产的 child 另导出 `retrieval-asset.v1`，包括没有文字的图片。只有显式 `caption_of/target_id/caption_ids` 能把图题绑定为图片的 `search_text` 文本代理；同 child 和跨 child 均支持，歧义、缺目标或仅位置相邻都不绑定。该代理不覆盖图片原始空 `body_text`，无图题图片不生成空字符串向量。`producer` 只作溯源，`content_hash` 供版本与增量管理使用，顺序 chunk ID 不作为跨版本稳定身份。

权限策略必须显式提供，例如 `security.json`：

```json
{
  "classification": "internal",
  "allowed_principals": ["group:engineering"]
}
```

执行导出：

```bat
.venv\Scripts\python.exe scripts\offline\export_retrieval_units.py --input "var\chunks-exp01\chunks.jsonl" --security "config\security.json" --producer chapter_tree --output "var\retrieval-units-exp01" --model "models\bge-small-zh-v1.5" --device cpu --batch-size 16
```

原生固定基线使用同一命令，仅把 `--producer` 改为 `native_fixed`，且输入 chunks 的实际策略必须与其一致。**导出层一次性产出全部可检索记录及其编码**：除 `retrieval-units.jsonl`、`retrieval-parents.jsonl`、`retrieval-assets.jsonl` 外，还写出派生的 `retrieval-asset-search.jsonl`（图题检索代理）、`retrieval-table-rows.jsonl`（表格行级记录）、`bm25-index.json` 和 `vectors/vec_*.npy`。图题代理与表格行都是检索单元的确定性派生，在导出层生成后不再由索引层重算。提供 `--model` 时对**全部**检索记录（正文单元＋图题代理＋表格行）做内容寻址向量化，每条记录的 `vector_ref` 指向对应向量。清单除完整 `chunking` 配置外，还包含 `source_path`、`source_sha256`、`source_snapshot`、资产数量及 `asset_manifest`、模型、维度、`vectorization_performed`、实际编码与复用的去重正文数。导出会再次复核资产真实字节；没有任何可检索文本的纯资产文档即使提供模型也不会调用空文本编码，`vectorization_performed=False` 是合法状态。默认只加载本地或已缓存模型，确需下载时显式添加 `--allow-model-download`。

省略 `--model` 仍可导出纯文本语料，但这种目录**不能建索引也不能用于版本发布**——索引层不加载模型，会明确报 `index_requires_precomputed_vectors_from_export`。导出器从切块目录复制固定原件并再次校验哈希，不读取一份另行指定的当前源文件。适配器先按原始 chunks 校验父子成员、重复 ID 和来源定位，再过滤空白 child：其 ID 写入 `self_check.excluded_empty_child_ids`，只剩空白 child 的 parent 同步排除并记录，不产生悬空 parent 或伪造正文；原始 `chunks.jsonl` 不变。权限／密级缺失时失败关闭，不默认公开。

### 复用已有向量，避免重复编码

`--reuse-vectors` 可重复，指向**已有的导出目录或版本库根**。命中的正文直接复制现成 `.npy`，不再进入编码批次：

```bat
.venv\Scripts\python.exe scripts\offline\export_retrieval_units.py --input "var\chunks-exp01\chunks.jsonl" --security "config\security.json" --producer chapter_tree --output "var\retrieval-units-exp01-v2" --model "models\bge-small-zh-v1.5" --reuse-vectors "var\retrieval-units-exp01" --device cpu
```

`vector_id` 由 `模型 + 正文哈希` 算出，所以只有同模型、同正文的向量才会命中；换模型必然全部重新编码。复用来源里的向量会逐个校验形状、dtype 和有限数值，任一非法即失败关闭，不静默回退到重新编码。复用的向量只做格式校验，**无法证明它确实由该正文算出**——这与版本发布的既有边界一致。清单用 `encoded_unique_text_count` / `reused_unique_text_count` / `reuse_source_count` 记录本次实际编码与复用的数量。批量模式会自动把本批次已导出的文档目录并入复用来源，跨文档相同正文只编码一次。不传该参数时行为完全不变。一键构建 `run_document_build.py` 也接受同名可重复的 `--reuse-vectors DIR`，**只转发给 `vector_export` 阶段**（`parse`／`headings`／`chunks` 不接收），并在启动任何阶段前校验目录存在且不等于本次 `retrieval/` 输出。

`--input` 也可以直接传批量切块根目录，不需要逐文档命令或 PowerShell／bash 循环：

```bat
python scripts/offline/export_retrieval_units.py --input "var/full-exp01/chunks-qwen-gpu05" --security "config\security.json" --producer chapter_tree --output "var/full-exp01/retrieval-qwen-gpu06" --model "models/bge-small-zh-v1.5" --device cpu --batch-size 16
```

批量模式只消费同目录 `self_check.json` 中 `integrity.status=passed` 且非空的 `chunks.jsonl`；失败、未通过校验和空分块文件在 `batch-manifest.json` 中明确记录为 skipped，不混入语料。上游 `batch-manifest.json` 中没有 chunks 的切块失败文档也会记为 `upstream_chunk_failed`；通过完整性校验但既没有非空文本 child 又没有资产的文档记为 `no_nonempty_retrieval_units`，不会送入合并器；纯图片等资产文档则正常导出。整个批次只创建一个嵌入器并复用；单文档导出保存在 `documents/`，自动合并后的建库输入位于 `merged/`。每导出完一篇文档，它的目录就并入本批次的复用来源，因此**跨文档的相同正文只编码一次**。向量化合并会保留各记录的 `vector_ref`，同一 `vector_id` 只复制一份；普通文本输入混合向量化状态、模型或维度，以及同 ID 不同向量字节都会失败，零文本的纯资产输入可与已向量化文本输入合并。其他选中文档若导出失败则整个任务失败关闭，不把静默缺文档的合并结果标记为完整。

### 合并多文档建库语料

每份文档分别导出后，用合并器生成一份多文档语料，不需要手工拼接 JSONL：

```bat
.venv\Scripts\python.exe scripts\offline\merge_retrieval_units.py --inputs "var\retrieval-units-docA" "var\retrieval-units-docB" "var\retrieval-units-docA-senior" --output "var\retrieval-merged-exp01"
```

输入顺序就是合并后的记录顺序，所有记录原样保留。每份输入清单必须显式标记 `identity_scheme=source-path-sha256-v1`，旧导出直接拒绝。同一文档可以同时包含 `chapter_tree` 和 `native_fixed` 两套结果；同一 `producer+document_id` 重复输入会被拒绝，避免误把两个版本混入同一索引。合并器还检查输入清单与数量、记录 schema、document/producer 一致性、unit／parent／asset／图题代理／表格行的全局 ID 冲突、悬空 parent、跨文档错误父子引用和无 child 的 parent。全部校验通过后才开始写出，输出目录必须为空。

输出包含 `retrieval-units.jsonl`、`retrieval-parents.jsonl`、`retrieval-assets.jsonl`、派生记录 `retrieval-asset-search.jsonl` / `retrieval-table-rows.jsonl`、`bm25-index.json`、`vectors/` 和 `manifest.json`，并复制、复核全部受管资产文件；任何输入只有资产路径却缺少真实文件或 `file` 元数据都会失败。**BM25 在合并后的语料上重建**，因为 IDF 是语料级统计，拼接各输入的索引会得到错误的权重。清单记录每个输入的文档、producer、源 chunks 哈希和文本／资产数量，以及总文档数、producer 分布、实际唯一资产文件数和 `merge_complete=True`，可以直接作为下一步建库输入：

```bat
.venv\Scripts\python.exe scripts\offline\build_retrieval_index.py --export "var\retrieval-merged-exp01" --output "var\retrieval-index-exp01"
```

## 稠密向量与 BM25 建库查询

本地两路召回共同消费 `retrieval-unit.v1`、有显式图题的 `retrieval-asset-search.v1` 和表格行 `retrieval-table-row.v1`；独立查询命令不做 RRF、权限过滤或 Agent 调用，RRF 由后述混合会话提供。**建索引只做装配**：派生检索视图、内容寻址向量和 BM25 都已由导出层完成，`build_retrieval_index.py` 只接受 `--export` 与 `--output`，按 `vector_ref` 直接 `np.load` 现成 `.npy` 装配矩阵、校验 BM25 行序与记录顺序一致、复制受管资产并写清单——不派生、不编码、不加载模型，因此也没有 `--model` 参数。输入目录必须已带预计算向量与 `bm25-index.json`，否则明确报 `index_requires_precomputed_vectors_from_export` / `index_requires_precomputed_bm25_from_export`。先单独安装检索依赖；真实稠密检索需要 `sentence-transformers` 和可访问的嵌入模型，模型或依赖缺失会明确失败，不会用随机向量兜底。模型加载默认 `local_files_only=True`：本地路径和已缓存模型 ID 均可使用，不会联网检查或下载；只有向量化导出命令显式添加 `--allow-model-download` 才允许下载，建索引、查询与版本发布始终离线。例如已有 `models/bge-small-zh-v1.5` 时在导出阶段把 `--model` 指向该目录：

```bat
.venv\Scripts\python.exe -m pip install -r requirements-retrieval.txt
.venv\Scripts\python.exe scripts\offline\build_retrieval_index.py --export "var\retrieval-units-exp01" --output "var\retrieval-index-exp01"
```

输出目录必须为空。只有既无正文又无有图题资产时才拒绝建库。建库一次生成：

```text
embeddings.npy            # float32 向量矩阵，行序与搜索记录 ID 文件一致
embedding-unit-ids.json   # 向量行到正文／图题代理／表格行记录的显式映射
units.jsonl               # 正文命中后返回正文、来源与权限字段
parents.jsonl             # 独立 parent 库，不向量化
assets.jsonl              # 资产视图，保留原始空 body_text 和真实文件引用
asset-search.jsonl        # 仅显式图题产生的检索文本代理及题注来源
table-rows.jsonl          # 表格行级检索记录，含渲染文本与完整行列结构
assets/                   # 内容寻址真实资产副本，索引目录可自包含迁移
bm25-index.json           # 显式 postings、文档长度和 k1/b 参数
manifest.json             # 模型、维度、正文／资产／搜索记录数量和完成标志
```

生产编码使用模型归一化向量，点积等价于余弦相似度，再做精确 Top-K；当前不是近似向量数据库。BM25 使用 Okapi 公式，默认 `k1=1.5、b=0.75`，中文生成单字和相邻二元词，英文、数字、连接词与版本号保留完整 token。`v2.1` 这类版本号会作为一个 token，不拆成 `v` 和 `2.1`。`manifest.json` 的 `unit_count` 仍只统计正文，`search_record_count` 统计正文＋图题代理＋表格行；普通 BGE 类文本向量不读取图片像素，多模态图片向量不是本轮能力。

```bat
.venv\Scripts\python.exe scripts\debug\query_retrieval_index.py --index "var\retrieval-index-exp01" --query "增量更新如何生效" --mode dense --top-k 5 --device cpu
.venv\Scripts\python.exe scripts\debug\query_retrieval_index.py --index "var\retrieval-index-exp01" --query "增量更新如何生效" --mode bm25 --top-k 5
```

dense 查询从建库清单读取同一个嵌入模型；BM25 查询不加载嵌入模型。返回命中包含 `unit_id/score/rank`、文本、`parent_id`、标题路径、来源和权限字段，parent 正文不自动拼入结果。图题命中的 `record_type=asset`，另返回 `asset_unit_id`、原始 `asset_refs`（含受管文件）、原图空 `body_text`、图题及其来源块、页码和质量状态，可直接定位原图。算法测试使用小型显式假向量验证矩阵、排序和数据流，不代表真实模型效果；真实模型的加载、精度和批量性能仍需使用实际模型与文档另行验证。

### 可选：只把 dense 存入 pgvector

方案中的 pgvector／Milvus 是向量层的备选实现，不要求把所有 JSON 搬进向量库。这里选择 pgvector：DocumentIR、chunks、parent、原始页图和 BM25 索引继续留在文件系统；PostgreSQL schema 只复制 dense 向量及命中返回所需的 ID、正文、来源和权限元数据。JSONL 仍是可重建的权威交换产物，数据库是派生索引。**当前 pgvector／Milvus 只接受纯正文 dense 索引；含图题资产代理时会在连接或建库前明确失败并提示使用本地 dense，不会静默丢图或把代理向量误映射成正文。**

先在 PostgreSQL 中安装并启用 pgvector：

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

再安装 Python 驱动，在当前终端设置 DSN。不要把真实 DSN 写进脚本、README、清单或 Git；如果使用本地 `.env`，权限必须为仅当前用户可读写（Linux 为 600），且脚本不会自动加载该文件：

```bat
.venv\Scripts\python.exe -m pip install -r requirements-pgvector.txt
set PGVECTOR_DSN=postgresql://用户名:密码@主机:5432/数据库名
.venv\Scripts\python.exe scripts\offline\store_dense_pgvector.py --index "var\retrieval-index-exp01" --schema retrieval_exp01
```

导入直接读取已有 `embeddings.npy` 和 `units.jsonl`，不会重新运行嵌入模型。每个实验使用一个新的 schema，已存在则失败，不覆盖旧索引；建 schema、建表和批量写入在同一事务中完成。当前表保存 `unit_id/document_id/parent_id`、向量、child 正文、标题路径、来源、页码和权限字段，不保存 parent 全文或 BM25 postings。

```bat
.venv\Scripts\python.exe scripts\debug\query_dense_pgvector.py --schema retrieval_exp01 --query "增量更新如何生效" --top-k 5 --device cpu
```

查询使用 pgvector 的 `<=>` 余弦距离排序，返回 `score=1-distance`，当前为精确扫描，没有创建 HNSW／IVFFlat 近似索引。数据库测试使用伪连接验证 SQL 数据流、字段恢复、模型一致性和 DSN 不泄漏；真实 PostgreSQL 服务、扩展安装和端到端性能尚需在本机联调。

需要在同一终端连续输入多个查询时，使用交互式入口；当前终端必须先设置 `PGVECTOR_DSN`：

```bat
.venv\Scripts\python.exe scripts\debug\query_pgvector_top10.py --schema retrieval_exp01 --device cuda
```

程序启动时从数据库清单读取建库模型，并只加载一次本地模型。之后每次输入一个字符串即返回默认 Top-10，包含分数、child 正文、parent ID、标题路径、页码与来源；空输入忽略，`q`、`quit`、`exit` 或 EOF 退出。可用 `--top-k` 改数量。连接串只从环境变量读取，不打印到终端；查询模型默认离线，不访问 Hugging Face。

### 一个交互入口：四种 Top-K 检索模式

`query_pgvector_hybrid.py` 使用 `--mode` 选择真实检索路径，四种模式共用同一个输入循环和结果输出；默认 `--top-k 10`，空输入忽略，`q`、`quit`、`exit` 或 EOF 退出。

| 模式 | 实际执行路径 | 必需参数与组件 |
| --- | --- | --- |
| `dense` | 仅 pgvector 精确余弦 Top-K | `--schema`、`PGVECTOR_DSN`、嵌入模型；不需要 `--index` 或 BM25 |
| `bm25` | 仅本地 BM25 Top-K | `--index`；不需要 schema、DSN、GPU 或嵌入模型 |
| `rrf` | pgvector dense＋本地 BM25，再加权 RRF | `--index`、`--schema`、`PGVECTOR_DSN`、嵌入模型 |
| `rrf-rerank` | RRF 候选后再做 Cross-Encoder 重排 | RRF 的全部组件，再加 `--rerank-model` |

只搜向量化：

```bat
.venv\Scripts\python.exe scripts\debug\query_pgvector_hybrid.py --mode dense --schema retrieval_exp01 --device cuda
```

只搜 BM25；即使当前终端没有 `PGVECTOR_DSN` 也可以运行：

```bat
.venv\Scripts\python.exe scripts\debug\query_pgvector_hybrid.py --mode bm25 --index "var\retrieval-index-exp01"
```

BM25 只返回有关键词命中的单元，因此结果可能少于 Top-10；dense 是从全库取最近邻，即使都不相关也通常仍会凑满 Top-K。单路模式只显示本路 `score`，不会伪造另一路排名或 RRF 字段。

#### dense＋BM25：加权 RRF 混合检索

`--mode rrf` 同时查询 pgvector dense 和同版本本地 BM25，再使用 RRF（Reciprocal Rank Fusion）按**排名**融合，不直接相加余弦分数和 BM25 分数：

```text
RRF(unit) = dense_weight / (rrf_k + dense_rank)
          + bm25_weight / (rrf_k + bm25_rank)
```

排名从 1 开始；某一路未召回时，该路贡献为 0。双路命中会获得两份贡献，RRF 分数只用于当次排序，不是相关概率。结果保留两路原始排名、原始分数、各自贡献和 BM25 命中词，便于审计。

```bat
.venv\Scripts\python.exe scripts\debug\query_pgvector_hybrid.py --mode rrf --index "var\retrieval-index-exp01" --schema retrieval_exp01 --device cuda
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--top-k` | 10 | 融合后最终返回数量 |
| `--candidate-k` | 50 | dense 和 BM25 各自召回的候选数，必须不小于最终 Top-K |
| `--rrf-k` | 60 | 平滑常数；越大，相邻名次的贡献差异越平缓 |
| `--dense-weight` | 1.0 | 语义召回的排名贡献权重 |
| `--bm25-weight` | 1.0 | 关键词召回的排名贡献权重 |

`candidate-k=50` 表示两路各取 50，不是最终一定返回 100。精确术语、编号查询可适当提高 BM25 权重；口语改写、跨措辞查询可提高 dense 权重，但应通过固定查询集调参，不凭单次结果选择。BM25 自身仍使用建库时的 `k1=1.5、b=0.75`，与 RRF 的 `rrf_k=60` 是不同参数。

会话启动时校验 pgvector 与本地索引的模型、维度和单元数量，防止混入不同版本；模型、BM25 postings 和 units 均只加载一次。RRF 本身不等于相关性门禁，也不自动执行权限过滤；全库无答案时仍可能返回近似候选。

#### RRF 后的 Cross-Encoder 重排

显式使用 `--mode rrf-rerank --rerank-model ...` 时，同一个交互入口执行两阶段排序：

```text
dense／BM25 各 Top-50
→ 加权 RRF
→ RRF Top-30
→ Cross-Encoder 逐对读取 query＋标题上下文＋child 正文
→ 最终 Top-10
```

```bat
.venv\Scripts\python.exe scripts\debug\query_pgvector_hybrid.py --mode rrf-rerank --index "var\retrieval-index-exp01" --schema retrieval_exp01 --rerank-model "models\bge-reranker-v2-m3" --rerank-k 30 --rerank-batch-size 8 --rerank-max-length 512 --device cuda
```

这里的模型目录只是示例，必须换成本机真实存在的 Cross-Encoder 目录。默认 `local_files_only=True`，本地不存在时直接失败，不会擅自联网；只有显式添加 `--allow-reranker-download` 才允许使用模型 ID 下载。为兼容旧命令，省略 `--mode` 时，无重排模型默认使用 `rrf`，提供 `--rerank-model` 则自动使用 `rrf-rerank`；如果显式选择其他模式却传重排模型，会直接报参数错误。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--rerank-model` | `rrf-rerank` 必需 | 本地或已缓存的 Cross-Encoder；其他模式不应提供 |
| `--rerank-k` | 30 | RRF 后送入重排器的候选数，必须不小于最终 `--top-k` |
| `--rerank-batch-size` | 8 | 每次联合编码的 query—document 对数量；显存不足时调小 |
| `--rerank-max-length` | 512 | 每个输入对的最大 token 数；过长文本会截断，不是 512 个汉字 |

输出中的 `rerank_score` 是 `CrossEncoder.predict()` 返回的模型分数，`rrf_rank` 保留重排前名次。单标签模型默认可能经 Sigmoid 映射到 0～1，具体取决于模型与库配置；无论分数形式如何，都不能未经验证就把它解释为“相关概率”或直接作为无答案门禁。在线延迟主要随候选数、`max_length`、批大小、模型规模和精度变化；当前实现尚未完成真实重排模型的质量、P50／P95 延迟和显存实测。

### 必要证据组与 TaskContext

`query_pgvector_hybrid.py` 继续负责单问题 dense＋本地 BM25、RRF 和可选重排；新的 `src/online/` 在其外增加证据层，不另写一套融合或重排算法。用户任务先规范化为 `query-plan.v1`，执行后输出紧凑、可追溯的 `task-context.v1`：

```text
用户任务 → QueryPlan／必要证据组
→ 文档范围＋质量＋调用方权限的检索前候选约束
→ 现有 pgvector dense＋本地 BM25 → RRF → 可选重排
→ 来源与本地目录一致性门禁 → 覆盖／缺口判断 → 最多两轮补检
→ 组间轮转分配 Context 预算 → TaskContext
```

单个语义问题可直接运行；`--principal` 是可信运行时传入的调用方身份，可重复。省略所有身份时默认拒绝，返回 `forbidden`，不会先做全库检索再隐藏结果：

```bat
.venv\Scripts\python.exe scripts\online\query_task_context.py --index "var\retrieval-index-exp01" --schema retrieval_exp01 --query "增量更新如何生效" --principal group:engineering --output "var\task-context-exp01.json"
```

默认只接受 `quality_status=pass` 的证据。真实索引若显式需要待复核或未知质量内容，必须逐项 opt-in，例如 `--accept-quality pass --accept-quality review --accept-quality unknown`；`fail` 永远不可加入。权限在排序前执行：pgvector 在 SQL Top-K 前用授权 unit ID 集合过滤，BM25 在授权子语料内重新计算 IDF、平均文档长度和 Top-K，本地 dense 也只在授权向量行中排序。后端若仍返回授权范围外 ID，服务直接失败关闭。命中正文、来源、质量等事实以同一本地索引目录为准；数据库与目录的同 ID 内容不一致时同样失败，不用一侧字段覆盖另一侧。

比较、精确字段、表格和多跳任务必须显式提供证据组。例如将下面内容保存为 `var\compare-plan.json`：

```json
{
  "schema_version": "query-plan.v1",
  "query": "比较 A 系统与 B 系统的更新机制",
  "task_type": "comparison",
  "document_ids": [],
  "evidence_groups": [
    {"group_id": "a", "query": "A 系统的更新机制", "required": true},
    {"group_id": "b", "query": "B 系统的更新机制", "required": true}
  ],
  "limits": {
    "top_k": 10,
    "candidate_k": 50,
    "rrf_k": 60,
    "dense_weight": 1.0,
    "bm25_weight": 1.0,
    "max_refill_rounds": 2,
    "context_budget_chars": 12000
  }
}
```

```bat
.venv\Scripts\python.exe scripts\online\query_task_context.py --index "var\retrieval-index-exp01" --schema retrieval_exp01 --plan "var\compare-plan.json" --principal group:engineering --output "var\compare-context.json" --fail-on-insufficient
```

计划支持 `generic`、`simple_fact`、`semantic`、`exact_field`、`table`、`comparison` 和 `multi_hop`。固定的是 JSON 协议和运行时门禁，不是世界问题的固定分类；无法可靠归类但证据需求明确的任务使用 `generic`，并显式给出证据组。比较任务至少要有两个 required 对称组；多跳组通过 `depends_on` 声明前置证据组，未知依赖、自依赖和环均拒绝，前置组未覆盖时不跨跳查询。每组可设置 `document_ids`、`min_evidence_count`、`min_document_count`、最多四条 `refill_queries`、组级 `evidence_source`（`knowledge_units`／`facts`／`auto`）和 `title_paths` 章节范围。组级文档范围不得逃出计划级范围，组级章节路径必须是计划级路径的前缀。

第 0 轮执行各组原查询；第 1 轮对未覆盖 required 组扩大同一查询的候选数；第 2 轮只执行计划显式给出的 `refill_queries`。最多两轮，已覆盖组停止补检，optional 组不触发补检。覆盖只统计通过门禁的证据数量和独立文档数量，不把 dense、BM25、RRF 或重排分数当成答案正确概率。

TaskContext 的 `status` 为 `sufficient`、`partial`、`insufficient` 或 `forbidden`。检索覆盖与最终上下文覆盖分别记录：若必要证据因 `context_budget_chars` 被裁掉，会产生 `context_budget` 缺口，状态不会仍是 `sufficient`；`--fail-on-insufficient` 会先完整保存或打印结果，再以退出码 3 结束。每条保留证据带稳定 `evidence_id`、不可变 `index_id` 所在的上下文身份、unit／document／parent、原文、来源块、页码、质量状态和检索轨迹，不返回完整 security 策略。启动时还会复核清单、核心索引字节和真实资产，任何受管资产缺失或哈希不一致均失败关闭。

证据充足也只表示满足本计划的覆盖约束，不等于事实已经由模型证明正确。资产图题门禁已进入证据服务契约；但本命令复用 pgvector hybrid，因此仍遵守"pgvector 不接受图题代理索引"的现有限制，并未偷偷增加图片向量能力。

### 任务类型来源路由

`--evidence-source routed` 在多个单一来源索引之上做**组级来源路由**：每个证据组按任务类型或组内显式 `evidence_source` 选择 `knowledge_units` 或 `facts`，允许在"没找到"类缺口上回退一次。权限、质量、依赖与预算缺口不触发回退；跨源命中同一原文时只计一次独立证据。

| task_type | 首选源 | 允许回退 | 依据 |
|---|---|---|---|
| `simple_fact` | facts | → knowledge_units | 事实索引→关键词定位→原文核验 |
| `exact_field` | facts | → knowledge_units | 字段模式→全文匹配→格式校验→版本过滤 |
| `semantic` | knowledge_units | 不回退 | 章节定位→语义召回→候选重排 |
| `table` | knowledge_units | 不回退 | 停止条件要表头、单位和单元格位置确认，facts 给不了行列位置 |
| `comparison` | knowledge_units | 不回退 | 对象／字段／版本对齐，两个对象走不同源就无法比较 |
| `multi_hop` | 继承前置组的源 | 继承前置 | 前置证据→中间结果→后续查询，不跨跳猜测 |
| `generic` | knowledge_units | 不回退 | 无线索时不猜 |

`table` 任务即使显式指定 `facts` 也会被硬约束改回 `knowledge_units`；首选源不可用时退回可用源并把原因记入 `reason`。路由按组的拓扑顺序决定，多跳组要等前置组的来源确定后才能继承。

`--routing-mode` 提供四种策略用于消融：`routed`（默认按上表）、`always_units`、`always_facts`、`random`（按 `routing-seed` 与 `group_id` 的哈希固定取值）。`--no-fallback` 关闭跨源回退。routed 模式下 `--index` 始终是知识单元索引，事实索引用 `--facts-index` 与 `--facts-schema` 指定。

### 章节范围定位与父块扩展

语义类任务可以先按章节定位缩小候选，再在章节内召回：计划级和组级 `title_paths` 是标题层级序列，匹配时按前缀命中（含全部子章节）。定位失败或覆盖不足时回退全局——范围把候选全部排除时退回无范围检索，只在同一来源内重试，并记 `scope_fallback_used` 与 `scope_fallback_reason=chapter_scope_not_covered`；由此产生的缺口原因是 `chapter_scope_excluded_all_candidates`，与"确实没有候选"区分开。

命中的 chunk 明显被切断时按 `parent_expansion` 逐级回退：先退同父相邻 child，再退 parent 全文。`off` 关闭，`fallback`（默认）只在上下文未覆盖时扩展，`always` 无条件扩展；`parent_expansion_neighbors` 控制向两侧各取几个相邻 child。原子单元（表格、列表项、条款、资产、派生视图）本来就不会被切断，不扩展。扩展材料标记 `derivation=expanded_parent_context` 与 `expansion_kind`，没有检索排名，统一排在原始证据之后，同样受权限、质量与 Context 预算约束。

`title_paths` 通过 `--plan` 的 JSON 提供；`chapter_scope`（默认开）、`chapter_scope_fallback`（默认开）、`parent_expansion`（默认 `fallback`）与 `parent_expansion_neighbors`（默认 1）目前只通过 `EvidenceTaskService` 的 `routing` 参数配置，两个 CLI 入口尚未暴露对应开关，因此默认行为是"按计划范围检索、未覆盖时回退全局、上下文未覆盖时扩展父块"。

### 证据冲突检测

`conflicts.py` 只报告可核验的显式冲突，不从自由文本推断语义矛盾，也不替调用方静默选择其中一个值：

- **结构化事实字段**：同一 `subject` + `predicate` 出现两个以上不同值时生成 `fact_value_conflict`，`confidence=deterministic`；
- **显式键值行**：整行必须是"键：值"形式（键不含标点且长度受限），同一键在不同证据单元出现不同值时生成 `explicit_key_value_conflict`，`confidence=candidate`；同一单元内重复出现的键更可能是枚举列表，不当作冲突。

每条冲突记录 `conflict_id`、主体、谓词、`distinct_value_count` 和逐值的 `normalized`／`occurrence_count`／`evidence_ids`／`document_ids`／`page_numbers`／`quality_status`，`resolution=not_resolved_retain_all_values`，`review=requires_version_or_effective_time_check`。比较前做 NFKC、大小写折叠、空白与句末标点归一。

TaskContext 顶层输出 `conflicts`、`conflict_detection`、`conflict_policy=retain_all_values_no_silent_selection` 和 `conflict_limitations`；存在冲突时回答策略变为 `answer_with_conflict_notice_do_not_silently_choose`。检测范围与局限同时写进结果，避免把"没检出冲突"读成"没有矛盾"。

### 查询清洗与提示注入防护

`query_cleaning.py` 对用户问题做确定性规范化（空白、全角空格、零宽与控制字符、重复标点），并按显式模式过滤针对助手自身的祈使式指令：忽略既有指令、索取系统提示词、角色覆盖、关闭安全规则、提升权限。空问题、超过 4000 字符的问题和命中注入模式的问题一律以 `QueryRejectedError` 拒绝，拒绝码可匹配。问题与 `refill_queries` 在进入计划前都会清洗，`refill_queries` 还要求去重。

提取的对象、时间、版本、范围与字段线索只是候选提示，`note=candidate_hints_only_not_facts_and_not_authorization`，不会被写成事实，也不改变权限范围。

这个模块**不是安全边界**：同音或拼音替换、拆字、繁简、换行拆分、编码转述、多轮分段，以及把指令埋进文档正文的间接注入都不会命中；已知绕过样例在 `tests/test_prompt_injection_defense.py` 中以 xfail 固化，改动模式时必须同步更新。真正的约束在架构层——身份与权限由运行时绑定、计划由运行时门禁裁决、候选在排序前按权限与质量收敛、回答只能引用本轮保留的 `evidence_id`。模型输入侧的统一口径见 `prompt_guards.UNTRUSTED_INPUT_NOTICE`，规划、复核、回答三个提示词共享同一段不可信输入声明。

### 自适应证据复核与多轮对话

`chat_document.py` 在 TaskContext 之上接入规划、证据复核和回答三个受限模型职责，并提供直接 Python 多轮入口。它不是让模型自由调用工具的通用 Agent，而是固定三层循环：

```text
对话 loop：接收多轮用户输入，读取有限历史，保存紧凑轮次
  └─ 外层证据 loop：初次规划 → 检索 → 复核 → 最多两次重规划
       └─ 内层补检 loop：原查询 → 扩大 candidate_k → 显式 refill_queries，最多两轮
  └─ 回答：只读取本轮各次 TaskContext 的保留证据，校验引用后输出
```

实际检索次数由覆盖情况动态决定，硬预算由运行时固定。每次执行新计划前，`retrieval_call_upper_bound()` 计算该计划最坏检索调用数，与本轮已经发生的 `session.search()` 次数合并预检；不会等跨轮超支后才补记预算。每个用户问题还有独立的模型调用、估算／上报 token、证据组、Top-K、candidate_k、Context 字符和回答证据字符上限。模型纠错和滚动摘要也消耗同一个模型预算。`--evidence-view-chars` 统计正文／图题与 `context_prefix`；发给复核和回答模型的每条证据另只保留最多 4 个紧凑来源定位引用，不重复发送完整 `page_metadata`、原始 `source` 或页图引用，完整 `source_refs` 仍保存在 TaskContext 供审计。

复核模型只输出 `evidence-review.v1`，不能自行执行搜索：

- `ready`：证据可回答；若运行时没有任何保留证据，会拒绝该判断，不允许凭空回答。
- `need_more`：必须给出独立 `query` 和 `new_evidence_groups`，运行时校验后才生成下一份 QueryPlan；新组只能依赖新计划内部组，不能引用旧计划 ID。
- `clarify`：返回必须澄清的问题，不生成确定性答案。
- `impossible`：停止继续检索；已有证据时只能按 partial 模式说明缺口，无证据时返回 insufficient。

完整计划重复、所有查询及文档范围都已出现，或者复核要求 `need_more` 但本轮没有新增 evidence_id，都会停止，避免同义改写振荡。最多两次外层重规划与每组最多两轮内层补检是不同预算。搜索次数不可预知不等于可以无限搜索；预算内仍解决不了时必须保留缺口。

启动交互对话：

```powershell
$env:PGVECTOR_DSN = '你的 PostgreSQL DSN'
$env:XIAORAG_LLM_API_KEY = '你的模型密钥'
.venv\Scripts\python.exe scripts\online\chat_document.py --index "var\retrieval-index-exp01" --schema retrieval_exp01 --base-url "http://127.0.0.1:8000/v1" --model "你的模型名" --principal group:engineering --session-dir "var\chat-sessions" --trace
```

Linux 改用 `.venv/bin/python`，其他参数相同。`--base-url` 和 `--model` 也可分别由 `XIAORAG_LLM_BASE_URL`、`XIAORAG_LLM_MODEL` 提供；API key 和 DSN 只从环境变量读取，不提供命令行密钥参数。无认证的本地开发服务必须显式添加 `--allow-no-api-key`；服务不支持 JSON mode 时使用 `--without-response-format`，兼容 Qwen 服务可显式使用 `--disable-thinking`。

输入 `q`、`quit` 或 `exit` 退出，输入 `/new` 新建会话。启动时加 `--session-id 已有会话ID` 恢复；`--trace` 只打印状态、停止原因、实际检索次数、模型预算、任务与证据 ID，不打印完整证据或凭证。单轮模型或检索失败不会销毁会话，也不会退出后续输入循环。

回答模型输出 `chat-answer.v1`，`status` 只能是 `answered` 或 `partial`。`evidence_ids` 必须非空、无重复且全部属于本轮保留证据；正文中每个实际出现的 `[evidence_id]` 与数组必须完全对应。正文漏引用、数组漏报、伪造 ID、跨轮旧 ID 或 answered／partial 与运行时模式不一致都拒绝。回答生成失败时不会把检索文本直接改写成确定结论。

会话采用追加式 JSONL：默认保留最近 6 轮，历史视图最多 7000 Unicode 字符；更早轮次由同一模型压缩为最多 1800 字符的滚动摘要。摘要只帮助理解实体和指代，`summary_is_not_evidence=true`，不能作为文档事实来源；摘要失败保留全部原始轮次并在后续重试。会话只保存紧凑问答、独立查询、计划、任务和证据 ID，不保存完整证据正文、原始 principals、API key 或 DSN。

会话头绑定不可变 `index_id` 和排序 principals 的 SHA-256 范围哈希。恢复时身份范围或索引不同即失败关闭；每一轮仍重新检索并检查权限，不直接复用旧 TaskContext。`--document-id` 是运行时允许范围，模型不能通过计划、复核输出或工具参数传入 principals、DSN、索引路径或扩大该范围。

当前伪传输测试只证明上述控制流、预算、持久化和引用门禁，不代表真实模型的规划或回答精度。真实 OpenAI 兼容服务与 PostgreSQL 的端到端语义质量、延迟和稳定性仍需在本机另行验证。

#### 接入 ecall 等 Agent 的只读工具 ABI

`online.DOCUMENT_CONTEXT_TOOL_SCHEMA` 是 OpenAI 兼容 function schema，`execute_document_context_tool()` 是执行入口。借鉴 ecall 的边界，模型是不可信调用方：它只能提交 query、任务类型、证据组和有限预算，不能通过 arguments 传 principals、DSN 或索引路径。`principals`、已经打开的 `EvidenceTaskService` 和预算上限都由运行时另行绑定；超上限直接拒绝，不静默放大或缩小：

```python
from online import DOCUMENT_CONTEXT_TOOL_SCHEMA, execute_document_context_tool

# 把 DOCUMENT_CONTEXT_TOOL_SCHEMA 注册到 Agent 的工具列表。
# 收到模型 tool_call 后，由可信宿主执行；request_principals 不读取模型参数。
context_json = execute_document_context_tool(
    tool_call.arguments,
    service=evidence_service,
    principals=request_principals,
    max_top_k=20,
    max_candidate_k=200,
    max_context_budget_chars=30000,
)
```

这里只提供文档证据工具及执行 ABI，不搬入 ecall 的编程工具集，也不新增通用 Agent 主循环、前端或用户／组织权限系统。宿主仍应自行完成模型调用、工具调度和审计。

### 可选：Milvus 后端与统一参数

pgvector 和 Milvus 可以共存，通过统一的 `--backend` 选择；两者都只是 dense 派生存储，不改变 JSONL、BM25 或 parent 库：

```bat
.venv\Scripts\python.exe -m pip install -r requirements-milvus.txt
set MILVUS_URI=http://localhost:19530
set MILVUS_TOKEN=你的token
.venv\Scripts\python.exe scripts\offline\store_dense_vector.py --index "var\retrieval-index-exp01" --backend milvus --name retrieval_exp01
.venv\Scripts\python.exe scripts\debug\query_dense_vector.py --backend milvus --name retrieval_exp01 --query "增量更新如何生效" --top-k 5
```

无认证的本地开发服务可不设置 `MILVUS_TOKEN`。token 只从环境变量读取，URI、token 不写入返回清单。每个实验使用新 collection，已存在则失败；如果本次创建后写入失败，只清理本次新建的半成品 collection，不删除旧数据。

Milvus collection 使用显式 schema：`unit_id` 是主键，`embedding` 是固定维度向量，`embedding_model` 用于查询模型一致性检查，其余字段只包括 child 正文、parent ID、标题路径、来源、页码和权限元数据。向量索引为 `FLAT+COSINE`，因此当前是精确检索，不是 HNSW 近似召回；`score` 直接是 Milvus 返回的 COSINE 相似度，越大越相似。

Linux／macOS 也可安装本地文件库组件，Windows 原生不支持时应使用上面的服务端 URI：

```bat
.venv\Scripts\python.exe -m pip install -r requirements-milvus-lite.txt
set MILVUS_URI=var\milvus\retrieval.db
```

随后使用相同的 `store_dense_vector.py --backend milvus` 和 `query_dense_vector.py --backend milvus`。本地 `.db` 属于模型／实验产物，应放在 `var/` 等被 Git 忽略的目录。已用真实 Milvus Lite 文件库完成两条显式向量的建库、模型元数据读取和 Top-K 查询冒烟；这只验证数据库数据流，不代表真实嵌入模型效果，也不代表 Milvus 服务端部署与大规模性能已验收。

统一参数也适用于 pgvector：

```bat
.venv\Scripts\python.exe scripts\offline\store_dense_vector.py --index "var\retrieval-index-exp01" --backend pgvector --name retrieval_exp01
.venv\Scripts\python.exe scripts\debug\query_dense_vector.py --backend pgvector --name retrieval_exp01 --query "增量更新如何生效" --top-k 5
```

## 一条命令运行前四阶段，并比较最近两个版本

`run_document_build.py` 是直接 Python 编排器，不使用 PowerShell／bash 拼批处理。它用当前解释器依次运行 `run_parser.py`、`classify_headings.py`、`build_chunks_batch.py` 和 `export_retrieval_units.py`，任一阶段非零退出就停止，不把半成品送入下一阶段。每次必须给一个新的空 `--output`，四阶段产物分别位于 `parsed/`、`headings.jsonl`、`chunks/` 和 `retrieval/`，最后写入 `pipeline-result.json`。可选 `--reuse-vectors DIR`（可重复）只传给 `vector_export`，命中内容寻址向量的正文直接复用、不重新编码；缺失的复用目录在启动编排前即报错。

本地 Qwen＋本地嵌入模型的完整示例：

```bat
.venv\Scripts\python.exe scripts\orchestration\run_document_build.py --input "var\incoming" --output "var\build-exp01" --security "config\security.json" --heading-mode zero-shot --local-model "models\Qwen3-0.6B" --hierarchy-mode streaming --disable-thinking --embedding-model "models\bge-small-zh-v1.5" --heading-device cuda --embedding-device cuda --batch-size 16 --store "var\knowledge-version-store"
```

`--store` 可省略；省略时只运行前四阶段。提供时，程序会把 `retrieval/documents/` 下每份单文档导出分别发布，不把多文档 merged 误当成单文档版本；发布阶段仍然不加载模型。修改原件后保持原始路径不变，换用 `var\build-exp02` 再运行一次即可产生下一 revision；原件未变则对应文档返回 `unchanged`。远程 zero-shot 可改用 `--heading-model` 和 `--base-url`，API key 仍只从原环境变量读取，不进入命令或结果清单。

Windows 若已确认 CUDA Torch 与 Paddle 的 cuDNN DLL 冲突，不要手工覆盖 DLL，也不必把主环境的 GPU Torch 换成 CPU 版。保留 `.venv` 给 Qwen／嵌入模型，另建只跑 OCR 的环境：

```bat
py -3.12 -m venv .venv-ocr
.venv-ocr\Scripts\python.exe -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
.venv-ocr\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-ocr\Scripts\python.exe -m pip install -r requirements-paddleocr.txt
```

随后仍然只运行原来的 `run_document_build.py` 一条命令，额外追加：

```bat
--ocr-python ".venv-ocr\Scripts\python.exe"
```

只有 parse 及其轻量 OCR worker 使用 `.venv-ocr`；标题预测、切块、向量化和发布仍由当前 `.venv` 完成。两环境通过 DocumentIR 文件交接，不在同一进程加载两套 GPU DLL；`.venv-ocr/` 已被 Git 忽略。

已有至少两个 revision 后，直接比较版本库里的最近两个版本：

```bat
.venv\Scripts\python.exe scripts\debug\diff_recent_versions.py --store "var\knowledge-version-store"
```

默认输出所有已有至少两个版本的文档；只有一个版本的文档暂时跳过。可用 `--document "原始绝对路径"` 或 document_key 只查一份。文本结果列出原件、模型、child 新增／删除／移动／未变、parent 变化和向量引用变化。完整 JSON 可打印到终端，或另存到版本库之外：

```bat
.venv\Scripts\python.exe scripts\debug\diff_recent_versions.py --store "var\knowledge-version-store" --json --output "var\recent-diff.json"
```

跨版比较不使用每版都会重排的 `unit_id`，而按 `content_hash` 匹配；重复正文先匹配完全相同的 `parent_key + unit_key`，再报告移动。换文本会诚实地列为一删一增，不在没有稳定 child 身份时强行猜测为 `modified`。`--output` 必须位于只读版本库之外且不能覆盖已有文件；比较前后版本库不变。

若两次完整构建的 `headings.jsonl` 原始 diff 很大，不要直接用整行文本差异推断 Qwen 不稳定：每行的 `source_page_result` 都可能因实验目录不同而变化。使用结构化比较器：

```bat
.venv\Scripts\python.exe scripts\debug\diff_heading_predictions.py --old "var\build-exp01\headings.jsonl" --new "var\build-exp02\headings.jsonl"
```

程序按 `block_id` 对齐，默认只剥离 `source_page_result`，分别统计标题分类、最终层级、上游／身份、模型响应审计和其他字段变化，并列出仅新增／仅旧版块及行顺序变化。文本默认最多展开 30 个变化块，可用 `--limit` 调整；完整报告可输出到终端或另存为新文件：

```bat
.venv\Scripts\python.exe scripts\debug\diff_heading_predictions.py --old "var\build-exp01\headings.jsonl" --new "var\build-exp02\headings.jsonl" --json --output "var\heading-diff.json"
```

`prediction_changed_block_count=0` 且存在共同块时，表示共同块的模型预测字段一致，即使原始文件路径不同；非零时可直接查看 `label`、`heading_level`、`hierarchy_parent_id` 等字段的新旧值。带层级字段时 `heading_level` 归入层级差异，否则归入标题分类。当前解析器和 DOCX 专线都以规范化原始绝对路径生成稳定 `document_id`，因此同一路径的 `MYSQL → MYSQL2` 小改不会再换血文档、页、块及 parent 引用；块数量、页序或重新分块发生真实变化时，仍只会增删对应位置块。若大量块仅新增／仅旧版，说明块身份或上游 IR 没有对齐，不能把无法配对的块算成模型预测变化。零共同块时文本和 JSON 会明确报告 `no_common_blocks／无法判断`，不会声称预测一致，也不会按行号猜测对应关系。`--include-source-paths` 可恢复路径字段的普通比较；`--output` 不覆盖已有文件，两个输入始终只读。要严格隔离 Qwen，仍应让两次 `classify_headings.py` 消费同一个已固定的 `parsed` 目录，而不是重新解析 DOCX。

两版 `chapter-tree.json` 的 raw diff 也会被同一文档 ID 换血放大，因为节点、父子引用、块决策和警告会反复引用它。使用章节树比较器：

```bat
.venv\Scripts\python.exe scripts\debug\diff_chapter_trees.py --old "var\build-sql-exp01\chunks\documents\sql.docx\chapter-tree.json" --new "var\build-sql-exp02\chunks\documents\sql.docx\chapter-tree.json"
```

它只在两份内存副本中把各自的 `document_id` 子串归一为同一个占位符，再递归比较剩余 JSON；不改写章节树，不按标题相似度或行号猜对应关系，也不抹掉 section 序号、标题、层级、title_path、stats 等真实变化。`normalized_equal=true` 表示除该 ID 外完全一致；否则逐条给出 JSON Pointer、旧值和新值。它回答的是“去掉已知 ID 噪声后还有哪些字段不同”，不会把所有非 ID 差异自动判为语义错误。可用 `--limit` 控制文本展开数量，或用 `--json --output "var\chapter-tree-diff.json"` 保存不覆盖的完整报告。

标题和章节树不变后，可继续比较两版 **DocumentIR 已抽取的块正文**。不要直接 diff 整份 DocumentIR JSON；`diff_document_texts.py` 只读取 `Block.text`，按稳定 `block_id` 统计改文本、新增、删除和阅读顺序变化，并按页号／`reading_order` 拼接抽取正文生成 unified diff：

```bat
.venv\Scripts\python.exe scripts\debug\diff_document_texts.py --old "var\build-sql-exp03\parsed\documents\sql.docx\results\document.json" --new "var\build-sql-exp04\parsed\documents\sql.docx\results\document.json"
```

若某个共同块确实发生 `MYSQL → MYSQL2`，工具会报告改文本块 1，以及该块 `insert 旧[5,5] "" → 新[5,6] "2"`，终端后半部分显示 `-MYSQL`／`+MYSQL2`。`character_edits` 的区间是各块原文的 Unicode 字符区间；拼接时块间加入一个换行，不混入 bbox、模型响应、配置等 JSON 元数据。两版必须是同一稳定 `document_id`，不按行号猜测不同逻辑文档的对应关系。

**`full_text_equal=true` 只表示当前 DocumentIR 块正文相同，不表示原始 DOCX 相同。** 若原件 `content_hash` 不同，报告会同时明确显示这一点；文本框、页眉页脚、格式、图片或容器元数据等不在该比较器的证明范围内。

保存人读 `.diff` 报告：

```bat
.venv\Scripts\python.exe scripts\debug\diff_document_texts.py --old "var\build-sql-exp03\parsed\documents\sql.docx\results\document.json" --new "var\build-sql-exp04\parsed\documents\sql.docx\results\document.json" --output "var\sql-full-text.diff"
```

保存包含所有变化块、增删块、字符编辑和 unified diff 的 JSON：

```bat
.venv\Scripts\python.exe scripts\debug\diff_document_texts.py --old "var\build-sql-exp03\parsed\documents\sql.docx\results\document.json" --new "var\build-sql-exp04\parsed\documents\sql.docx\results\document.json" --json --output "var\sql-full-text.json"
```

`--context` 控制 unified diff 上下文行数，`--limit` 控制摘要最多展开的变化／增删块数。`--output` 不覆盖已有文件，两个输入始终只读。该工具要求 DocumentIR 显式携带 `identity_scheme=source-path-sha256-v1`，不消费旧身份产物。

若要直接判断两轮构建所固定的**原始 DOCX 可见文本**是否变化，使用独立的 OOXML 比较器，绕开 DocumentIR：

```bat
.venv\Scripts\python.exe scripts\debug\diff_docx_texts.py --old "var\build-sql-exp03\chunks\documents\sql.docx\source\original.docx" --new "var\build-sql-exp04\chunks\documents\sql.docx\source\original.docx"
```

它直接读取 `word/document.xml`、页眉、页脚、脚注、尾注和批注中的 `w:t`、制表符与换行；主文档和辅助故事区内的嵌套文本框段落也会单独提取。变化按 OOXML 故事区显示 unified diff，因此可区分“原件可见文本确实变化，但 IR 漏抽”与“所覆盖可见文本相同，只有其他内容不同”。

保存完整 JSON 报告：

```bat
.venv\Scripts\python.exe scripts\debug\diff_docx_texts.py --old "var\build-sql-exp03\chunks\documents\sql.docx\source\original.docx" --new "var\build-sql-exp04\chunks\documents\sql.docx\source\original.docx" --json --output "var\sql-docx-visible-text.json"
```

若该工具报告可见文本相同但原件 SHA-256 不同，只能得出“差异位于本比较器未覆盖的内容、格式或容器元数据”，不能进一步武断归为纯格式变化。图表、嵌入对象和图片内容等不属于这里的可见文本比较范围。两个 DOCX 输入始终只读，`--output` 不覆盖已有文件。

## 版本与增量管理：完整快照与向量复用

当前实现的是普通线性版本：解析器与版本库共用 `src/document_identity.py`，同一规范化绝对路径对应同一个 `document_key/document_id`，固定原件 SHA-256 只作为 `content_hash/source_sha256`；原件内容变化时发布下一 `revision`，从 `r000000` 开始；路径和原件内容都未变则返回 `status=unchanged`，不创建版本、不复制向量。移动或改名默认是新文档，后续若需保留身份应显式换绑，不能仅凭内容猜测。DocumentIR 0.2、原件快照与导出清单显式携带 `identity_scheme=source-path-sha256-v1`，发布器同时校验 `document_id == document_key_for_source(source_path)`。

每次发布只消费一份自包含的单文档 `retrieval-preparation.v1` 导出。普通文本导出必须在构建期完成向量化；纯资产导出没有文本向量也可发布。`--input` 同时提供原始路径、原件哈希、固定原件、全部 units／parents／assets、真实受管资产文件、实际存在的预计算 NPY 向量和清单；发布器逐项复核资产 SHA-256、大小、MIME 和安全路径，再复制到版本快照。发布器不接受 `--source`、`--model` 或设备参数，不加载模型，也不读取外部“当前源文件”。`--input` 只读，`--store` 是唯一写入位置，旧版本由版本库自己的 `current.json` 自动提供，不需要传入旧结果目录：

```bat
.venv\Scripts\python.exe scripts\versions\publish_document_version.py --input "var\retrieval-units-exp01" --store "var\knowledge-version-store"
```

首次发布前需对文档完整执行所选结构策略的解析、切块和检索导出；`chapter_tree` 包含标题预测，`native_fixed` 明确跳过该阶段。普通文本导出使用 `--model`，后续更新只对新版文档执行同一构建流程，再把新导出目录交给发布器。旧的导出若没有固定原件，或普通文本缺少预计算向量，不能直接用于此入口；可用已有 DocumentIR 和所需预测重新执行切块与导出，不必重跑 OCR。发布前会验证快照与向量路径不能逃逸输入目录、原件大小和 SHA-256、`content_hash`、unit 与 `vector_ref` 绑定、模型／维度／存储格式，以及实际 NPY 的形状、dtype 和有限数值；缺件或非法输入会在提交版本前失败，输入目录不会被修改。无模型的发布器能检查文件与绑定是否完整合法，但不能独立证明向量在语义上确实由该正文算出。

版本库结构如下：

```text
knowledge-version-store/
  vectors/
    vec_<模型与正文哈希>.npy     # 跨文档共享的不可变内容寻址向量
  documents/<document_key>/
    current.json                 # 原子替换的当前版本指针
    versions/r000000/
      source/original.docx
      retrieval-units.jsonl
      retrieval-parents.jsonl
      retrieval-assets.jsonl  # 含空文本图片及显式图题检索代理元数据
      assets/<哈希前两位>/<完整SHA-256>.<扩展名>  # 已复核的真实资产快照
      manifest.json            # 含 asset_file_count
    versions/r000001/
      ...
```

parent 的 `parent_key` 来自 `producer + title_path + 同路径出现序号`，空标题路径记为 `<root>`；child 的 `unit_key` 只是 parent 内的顺序坐标。当前不把它当作可靠语义身份，也不做复杂单元匹配。向量复用只看 `content_hash + embedding_model`：正文相同且模型相同，即使 child 移动到其他 parent，也原样复用上一版的 `vector_ref`，不复制 NPY；正文变化、新增或换模型则使用上游已经算好的新向量，复制到版本库对应的新 `vector_id`。同版重复正文在导出阶段只编码一次，发布阶段只复制一次；其他文档已写入全局向量池的相同正文也直接复用。

`vector_ref` 显式记录后端、存储格式、模型、`vector_id` 和相对路径；版本只保存完整快照，不保存 diff、JSON Patch 或 `changes.json`，需要比较时现场计算。版本发布不会再次切块，而是消费 `build_chunks.py` 已经生成的 CDC children，并把导出清单中的 `chunking` 配置原样写入版本 manifest。因此局部文字修改后，远处内容相同的 child 可以继续按哈希复用向量。当前尚未实现分支 merge、Milvus／pgvector 的版本索引同步，也不把本地 NPY 向量池伪装成线上向量数据库。若输入校验或复制失败，不提交新版本；全局内容寻址向量可能留下未被版本引用的缓存，可按引用情况另行回收。

清单中的 `reused_from_previous_count` 和 `reused_from_global_count` 按 child 数统计，`newly_copied_vector_count` 按本次实际复制进版本库的去重向量数统计，不再有 `newly_encoded_text_count`。固定原件未变时直接沿用当前版本清单，因此即使新导出使用另一个嵌入模型，也不会为相同原件制造新版本。

### 六类版本对象

`src/versions/` 把"版本"从文档级 revision 扩展为六类可独立比较的对象：`source`、`parse`、`knowledge`、`index`、`rule`、`task`。每个 `version-object.v1` 的 `version_id` 由 `components` 的规范化 JSON 内容指纹决定（`sort_keys`、紧凑分隔符、拒绝非有限数值），同内容必然同 ID，与字段顺序无关。

`collectors.py` 只读取现有产物与配置，不修改任何文件；缺失的产物对应版本缺席：

| 类别 | 组件来源 |
|---|---|
| `source` | DocumentIR 的 `source_path`、`content_hash`、`mime_type` |
| `parse` | `metadata.pipeline`、解析配置、模型名 |
| `knowledge` | `decision.json` 的结构策略／特征依据／长度策略、`preprocessing.json` 的跨页策略、提取器描述 |
| `index` | 索引清单的 schema、嵌入模型与维度、`evidence_source`、`table_row_policy` |
| `rule` | 在线可调规则：注入模式码与数量、主题词、`max_query_chars`、证据源选项、章节路径上限 |
| `task` | `task_id`、`index_id`、`evidence_source`、`query_plan`、路由配置 |

```bat
.venv\Scripts\python.exe scripts\versions\write_versions.py --document-ir "var\parsed\results\document.json" --chunks-dir "var\chunks-exp01" --index-dir "var\retrieval-index-exp01" --extraction-manifest "var\extraction-rules\manifest.json" --parser-config "config\parser.json" --output "var\versions-exp01.json"
.venv\Scripts\python.exe scripts\versions\write_versions.py --index-dir "var\retrieval-index-exp01" --output "var\versions-exp02.json" --compare "var\versions-exp01.json"
```

`rule` 版本收集的是"规则本身"的指纹，因此调整注入模式或路由表会得到新的 `rule` 版本，即使文档、索引都没有变化。

## 结果回流：问题单、审核决策、局部重跑与回归门禁

任务侧的缺口、冲突与失败原因不再停在日志里，而是回流成可审核、可局部重跑、可门禁的记录：

```text
对话 --feedback → issues.jsonl（证据上下文＋分类＋定位）
                     ↓ 批量审核
                   updates.jsonl（决策：接受／拒绝／延后＋范围＋复核人＋结论）
                     ↓ 程序按决策局部重跑（页级／单元级）
                   新 revision（复用未变 child 的向量）
                     ↓ 回归门禁（测试全绿＋issue 消除＋指标不劣化）
                   采用 → review_issues.jsonl（谁改的、谁审的、改了什么）
```

`issues.jsonl` 与 `updates.jsonl` 都是追加式 JSONL：issue 只追加不修改，状态由 `updates.jsonl` 中最新的决策推导（`open`／`accepted`／`rejected`／`deferred`），人工结论不覆盖历史记录，只生成新的决策记录。issue 的 `issue_id` 由内容决定，重复采集同一轮不会产生重复记录。

`ISSUE_CATEGORIES` 把问题定位到层：`page_quality`／`table_structure` → `layer1`，`unit_boundary`／`fact_extraction`／`index` → `layer2`，`retrieval_eval` → `retrieval`，`permission` → `config`。TaskContext 的缺口按 `reason` 自动映射到类别，例如 `required_evidence_group_not_covered`、`dependency_evidence_group_not_covered`、`chapter_scope_excluded_all_candidates`、`required_evidence_not_retained_within_context_budget` 都归入 `retrieval_eval`。issue 的 `scope` 只填本轮真实出现的 `document_ids`／`page_numbers`／`block_ids`／`unit_ids`／`evidence_ids`／`group_ids`／`task_ids`，不凭空补定位。

对话中输入 `--feedback` 进入反馈模式，为上一轮结果填写问题单；它是旁路采集，不影响任何一轮回答。`--collect-issues` 则每轮自动把缺口与冲突写成问题单草稿。

```bat
.venv\Scripts\python.exe scripts\feedback\review_issues.py --issues "var\feedback\issues.jsonl" --updates "var\feedback\updates.jsonl"
.venv\Scripts\python.exe scripts\feedback\review_issues.py --issues "var\feedback\issues.jsonl" --updates "var\feedback\updates.jsonl" --decide issue_xxx --decision accepted --reviewer "复核人" --conclusion "表格结构缺失，需重解析第 3 页" --action reprocess_pages --action-scope "{\"page_numbers\":[3]}"
```

`apply_updates.py` 按已接受且尚未成功执行过的决策执行局部重跑。只有真正"局部"的两类动作会自动执行，且处理器必须由调用方注入：

| 动作 | 处理方式 |
|---|---|
| `reprocess_pages` | 可执行；`reprocess.py` 只替换 DocumentIR 中的指定页，其余页与文档级字段不变，新页必须通过 DocumentIR 校验，引用已消失对象的关系显式丢弃并记录 |
| `rebuild_facts` | 可执行；`reextract.py` 只重抽受影响单元 |
| `rebuild_units`／`rebuild_index` | 只产出明确命令并标记 `planned`，不假装执行 |
| `adjust_rule` | 人工动作，标记 `skipped` |

执行记录写入 `review_issues.jsonl`，状态为 `succeeded`／`failed`／`planned`／`skipped`；`planned`／`skipped`／`failed` 允许重试，`succeeded` 不重复执行。`--dry-run` 只输出计划，不执行也不写记录。

```bat
.venv\Scripts\python.exe scripts\feedback\apply_updates.py --issues "var\feedback\issues.jsonl" --updates "var\feedback\updates.jsonl" --executions "var\feedback\review_issues.jsonl" --executor "执行人" --dry-run
```

`regression_gate.py` 在采用改动前证明"没有把原来对的东西弄坏"，三道检查：既有测试全绿、目标 issue 确实消除、关键指标劣化不超过阈值。任何"未验证"在策略要求时都按阻断处理——门禁默认失败关闭，不给"没跑所以算过"的路径。

```bat
.venv\Scripts\python.exe scripts\feedback\regression_gate.py --test-command ".venv\Scripts\python.exe -m pytest -q" --issue-checks "var\feedback\issue-checks.json" --baseline-metrics "var\metrics-baseline.json" --candidate-metrics "var\metrics-candidate.json" --candidate-label "r000001" --baseline-label "r000000" --report "var\gate-r000001.json"
```

策略默认值 `require_tests=true`、`require_issues_resolved=true`、`require_metrics=false`、`max_metric_regression=0.02`。**指标检查默认是关闭的**：不提供 `--baseline-metrics`／`--candidate-metrics` 时，指标一项记为 `not_verified` 且不阻断。要把指标纳入门禁，必须通过 `--policy` 显式打开 `require_metrics`。

## 统一知识构建与证据定位

解析器只负责生成 DocumentIR；已有 `document.json` 的正式离线构建统一使用 `scripts/offline/build_chunks.py` 或 `scripts/offline/build_chunks_batch.py`。不再存在另一套 `knowledge-units` 正式生产器。`chapter-groups.v1` 保证正文块完整、有序、恰好覆盖一次，`structural-chunk.v1` 保存两层父子块及以下来源信息：

- `body_text` 是真实原文，`context_prefix` 是生成的章节上下文，`text` 只由二者组成；CDC 字符区间回指原块，不通过 LLM 改写正文。
- `source_refs` 保存页、块、bbox、字符区间、原生指针、页面图像和页面元数据；`block_metadata` 保留公式 LaTeX、表格行列、题注显式指针等逐块字段。
- `content_kinds` 和 `asset_refs` 保留模态与资产；真实文件按 SHA-256 固化并贯穿 chunks、导出、合并、索引和版本快照。无文字图片仍进入资产视图，但不生成空字符串向量。
- 有显式图题的图片生成独立文本代理，进入本地 BM25／dense 检索；代理不冒充图片原文，命中保留真实图片引用和题注来源。
- `quality_status` 只聚合显式块级和页级质量，缺失时为 `unknown`；VisualGate 风险路由不被冒充为识别质量结论。
- 结构关系只消费显式 `caption_of/target_id/caption_ids` 和已 accepted 的 DocumentIR 关系。原始块 ID 映射到叶子知识单元，避免 parent／child 聚合视图造成歧义；不根据相邻位置猜题注或跨页续段。跨页表格与跨页段落都只新增保守 `proposed` 候选，按 `cross_page_auto_accept` 策略决定是否接受，未经 accepted 绝不合并。
- 表格块携带 `table-structure.v1`（行列、跨度、表头与解析告警），原生 DOCX／XLSX／PPTX 表格直接读库给出的精确结构；行级检索记录由该结构在导出时派生，不冒充原文。

字段、契约和失败边界见 [知识单元构建与证据定位技术方案](docs/知识单元构建与证据定位技术方案.md)。

## 通用 Fact／Relation 与 Evidence 提取

该模块直接消费现有 `chunks.jsonl`，只增加派生记录，不改写 DocumentIR、章节树和知识单元。`knowledge-units.jsonl` 仅保留历史产物读取兼容，不再是构建入口。核心模型没有合同、会议纪要等领域字段；`profile_id=open-generic-v1` 只约束通用属性、事件、状态、开放关系和限定条件。

```bat
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-structure" --structure-only
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-rules" --extractor rules
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-deepseek" --extractor deepseek
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-qwen" --extractor qwen_online --model "your-qwen-model"
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-local" --extractor qwen_local --model-path "models\your-local-qwen"
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-other" --extractor openai_compatible --base-url "http://127.0.0.1:8000/v1" --model "your-model"
```

`--input` 也可直接传 `run_document_build.py` 生成的整个 `chunks/` 批次根目录，Windows 与 Linux 都不需要 shell 循环：

```bat
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\full-exp01\chunks" --output "var\full-exp01\extraction-rules" --extractor rules
```

程序递归发现 `chunks.jsonl`，只处理同目录 `self_check.json` 中 `integrity.status=passed` 且非空的文档；空文件、完整性未通过和上游切块失败均明确写入批次 `batch-manifest.json` 的 `skipped_documents`，不静默缺文档。所有通过文档复用同一个提取器，避免本地模型逐文档重新加载。单文档输出位于 `documents/<原 chunks 相对路径>/`，其他汇总和拒绝候选计数位于批次清单。`--document-ir` 只接受单文档输入，批量模式不能用它把某一份 IR 错套给所有文档；`--fail-on-rejected` 则按全批次拒绝候选总数返回退出码 2。

DeepSeek、Qwen 在线服务和其他 OpenAI 兼容服务共用严格 JSON 协议；Qwen 本地模式使用 Transformers 直读含 `config.json` 的本地目录并设置 `local_files_only=True`。密钥只从 `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY` 或 `ASSERTION_MODEL_API_KEY` 等环境变量读取，不接受命令行密钥参数，也不进入描述文件。默认文档构建流程不会自动调用这些在线服务。

模型候选只有在 `evidence_quotes` 逐字存在于当前单元 `body_text` 时才发布；重复出现导致定位歧义、引用标题前缀、部分 quote 不存在或缺少 Evidence 的候选全部进入 `rejected.json`。字符偏移由程序计算，`body_parts` 存在时进一步映射到原块 `source_refs`。`source_verified` 仅表示当前单元原文支持，不表示现实世界事实核验或模型精度验收。

确定性结构层只生成父子包含、同父相邻、显式题注归属、DocumentIR 中已接受关系和唯一编号题注引用；不会根据最近图片猜题注，也不会自行猜跨页续段。传入 `--document-ir` 可导出 IR 中已有的显式关系。

```text
extraction-output/
  facts.jsonl          # 通过 Evidence 门禁的派生事实
  relations.jsonl      # 语义关系＋确定性结构关系
  evidence.jsonl       # 单元正文区间、逐字 quote 与来源块指针
  rejected.json        # 未发布候选及机器可读拒绝原因
  snapshot.json        # 文档派生快照：逐单元事实、关系、证据、上下文申请与去重记录
  context-requests.json # 按需上下文申请：方向、理由、放行单元与跳过原因
  diagnostics.json     # 缺失父指针、歧义编号等结构诊断
  manifest.json        # 单元正文哈希、提取器非敏感描述与计数
```

### 按需上下文与 queue 模式

切分本来就会把信息切断，跨页续接只是把"切在哪"换了个位置。因此不再靠合并解决切断，而是让提取器在发现单元被切断时向程序申请相邻上下文。提取器在候选里输出可选字段 `need_context: {"direction": "next"|"prev"|"both", "reason": "..."}`，程序决定放行哪些相邻单元，再调用 `extract_with_context` 重新提取。

- 默认关闭（`max_requests=0`），保持既有单单元行为；命令行优先于配置文件；
- 每次申请都记录方向、理由、放行单元和跳过原因；超出预算记 `context_request_budget_exhausted`，无可用单元记 `no_eligible_context_unit`；
- 放行门禁拒绝跨文档、父子/祖先后代单元（共享正文只会让 quote 绑定歧义）、空正文和质量不在 `accepted_quality_statuses` 内的单元；
- 带上下文时 Evidence 可以在扩展范围内绑定，`evidence_quotes` 必须逐字出现在 `body_text` 或某个放行单元正文中，且只能出现在其中一个单元里。

`--extraction-mode queue` 按阅读顺序推进叶子单元：作为别人 parent 的单元不再单独抽取，避免同文重复；已提取的单元只标记不删除，仍可作为上下文被读取，向后申请只能读已提取单元，向前申请可以读尚未提取的单元。`--max-total-requests` 与 `--max-total-context-chars` 是 queue 模式的全局预算，超出分别记 `queue_request_budget_exhausted` 和 `queue_context_budget_exhausted`。

同一候选加同一证据身份（quote + 源块区间）只保留一次。parent 正文是 children 的拼接，同时抽取两者会把同一句话绑到两个单元；证据 ID 含 `unit_id`，按 ID 去重无效，因此按内容去重并把重复项记入快照的 `duplicates`。

```bat
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-ctx" --extractor deepseek --max-context-requests 2 --max-context-units 2
.venv\Scripts\python.exe scripts\offline\extract_knowledge.py --input "var\chunks\chunks.jsonl" --output "var\extraction-queue" --extractor deepseek --extraction-mode queue --max-context-requests 2 --max-total-requests 20 --max-total-context-chars 8000
```

也可以在 `config/knowledge_extraction.json` 的 `context` 段统一配置 `mode`、`max_requests`、`max_context_units`、`max_total_requests` 和 `max_total_context_chars`。

### 单元级事实重抽

`reextract.py` 只重抽受影响的单元，其余沿用上一次 `snapshot.json`。受影响集合 = 请求的单元 ∪ 正文哈希已变的单元 ∪ 旧记录引用了受影响单元的单元；最后一项保证跨单元事实不会留下指向已重抽单元的陈旧来源。未知 `unit_id` 直接失败，不修改 `previous` 与 `units`。该入口由结果回流的 `rebuild_facts` 动作调用。

## 事实单元／知识单元互斥检索对照

在线证据服务支持 `--evidence-source knowledge_units|facts|routed`，默认 `knowledge_units`，旧命令行为不变。`knowledge_units` 与 `facts` 两种单一来源模式互斥，不在同一索引中混合；规划、权限前置、质量门禁、dense、BM25、RRF、重排、补检、预算和回答引用逻辑保持共用。`routed` 在两个独立索引之上做组级来源路由，路由规则见"任务类型来源路由"一节。

- `knowledge_units`：消费既有 `retrieval-unit.v1`，回答器接收知识单元原文或显式图题。
- `facts`：消费独立 `retrieval-fact.v1` 索引，回答器只接收确定性展开的派生事实文本，不把源原文 quote 一并塞进回答视图。证据明确标记 `record_type=fact`、`evidence_origin=derived_fact_text`，同时保留 `source_unit_id` 和 `source_evidence_ids` 供审计。
- 参数、索引清单和记录 schema 必须一致；旧索引没有 `evidence_source` 清单字段时按 `knowledge_units` 兼容。不同索引具有不同指纹，不能恢复另一来源的会话证据。

### 1. 从同一知识单元快照导出事实检索记录

先按上一节运行 `extract_knowledge.py`，再把单文档或批量抽取目录适配为检索记录。`--units` 必须指向生成这些事实时对应的知识单元快照，批量语料通常位于检索导出目录的 `merged/`：

```bat
.venv\Scripts\python.exe scripts\offline\export_fact_retrieval_units.py --extraction "var\full-exp01\extraction-qwen" --units "var\full-exp01\retrieval\merged\retrieval-units.jsonl" --parents "var\full-exp01\retrieval\merged\retrieval-parents.jsonl" --output "var\full-exp01\fact-retrieval-qwen" --model "models\bge-small-zh-v1.5" --device cuda --batch-size 16
```

该步骤不调用提取 LLM，也不改写输入。适配器逐条复核 Fact、Evidence、源知识单元 ID、文档 ID、源正文哈希和 quote 字符区间，并从源知识单元继承权限、质量和章节上下文。缺源、缺 Evidence、跨文档绑定、旧哈希或 quote 不匹配都会使整个导出失败，不静默跳过。事实索引是独立证据源，派生视图（表格行、图题代理）与资产一律为空。`--model` 可选：提供则同时预计算内容寻址向量与 BM25（也支持 `--reuse-vectors`），不提供则只产出纯文本语料、不能建索引。输出包括：

```text
fact-retrieval-output/
  retrieval-facts.jsonl
  retrieval-parents.jsonl
  bm25-index.json       # 预计算 BM25
  vectors/              # 有 --model 时的内容寻址向量
  manifest.json         # evidence_source=facts、输入哈希和完整性状态
```

### 2. 构建并导入独立事实索引

复用既有索引和 pgvector 导入命令，使用不同输出目录和 schema。建索引只装配导出语料，不编码：

```bat
.venv\Scripts\python.exe scripts\offline\build_retrieval_index.py --export "var\full-exp01\fact-retrieval-qwen" --output "var\full-exp01\fact-index-qwen"
.venv\Scripts\python.exe scripts\offline\store_dense_pgvector.py --index "var\full-exp01\fact-index-qwen" --schema retrieval_facts_exp01
```

知识单元索引仍按原命令构建，并导入另一个 schema，例如 `retrieval_units_exp01`。不要覆盖已有实验 schema。

### 3. 用同一计划做受控 TaskContext 对照

对同一问题准备一份 `query-plan.v1` JSON，分别执行：

```bat
.venv\Scripts\python.exe scripts\online\query_task_context.py --plan "var\experiments\plan-001.json" --index "var\full-exp01\unit-index" --schema retrieval_units_exp01 --evidence-source knowledge_units --principal "group:engineering" --accept-quality pass --accept-quality unknown --output "var\experiments\plan-001-units.json"
.venv\Scripts\python.exe scripts\online\query_task_context.py --plan "var\experiments\plan-001.json" --index "var\full-exp01\fact-index-qwen" --schema retrieval_facts_exp01 --evidence-source facts --principal "group:engineering" --accept-quality pass --accept-quality unknown --output "var\experiments\plan-001-facts.json"
```

使用同一个计划文件可以避免规划 LLM 在两次运行中生成不同查询。嵌入模型、设备、Top-K、candidate_k、重排配置、身份、质量范围和文档范围也应一致；输出目录不得混用。TaskContext 顶层记录 `evidence_source`，便于聚合实验结果。

### 4. 完整对话对照

知识单元模式可省略参数，这里显式写出便于记录：

```bat
.venv\Scripts\python.exe scripts\online\chat_document.py --index "var\full-exp01\unit-index" --schema retrieval_units_exp01 --evidence-source knowledge_units --base-url "http://127.0.0.1:8000/v1" --model "your-model" --principal "group:engineering" --session-dir "var\chat-sessions-units" --trace
```

事实模式：

```bat
.venv\Scripts\python.exe scripts\online\chat_document.py --index "var\full-exp01\fact-index-qwen" --schema retrieval_facts_exp01 --evidence-source facts --base-url "http://127.0.0.1:8000/v1" --model "your-model" --principal "group:engineering" --session-dir "var\chat-sessions-facts" --trace
```

完整对话仍允许规划和复核模型动态重规划，因此不是严格的单变量检索实验；应先做同一计划对照，再比较端到端回答。单一来源模式仍然互斥；`routed` 只做组级来源选择与一次"没找到"回退，不做事实命中后回填源知识单元原文，也不做跨来源分数融合——命中事实单元后如何回填源单元，仍需在实验后另行决定。`source_verified` 只表示派生事实通过原文绑定校验，不表示事实抽取精度或答案正确率已经验收。

## 并行参数

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `cpu_workers` | 0 | 0 为自动，最多 4 个且不超过文件数；正整数为固定值 |
| `gpu_workers` | 0 | 0 为显存自动准入；正整数为固定运行时数 |
| `max_gpu_workers` | 4 | 自动模式的 GPU 运行时上限 |
| `gpu_free_margin_mb` | 4096 | 每次新增运行时必须额外保留的 MiB |
| `gpu_worker_floor_mb` | 2048 | 显存增量异常偏小时采用的最低估计 |

也可通过 CLI 覆盖：`--cpu-workers 4 --gpu-workers 0 --max-gpu-workers 3 --gpu-free-margin-mb 6144`。解析器只产出 DocumentIR；统一知识构建由独立切块入口完成。详细算法和限制见 [并行与实验说明](docs/并行与实验说明.md)。

## 完整输出

```text
输出目录/
  batch-manifest.json
  documents/<原相对路径及扩展名>/
    manifest.json
    native/
    pages/
    page_packages/
    results/
      document.json          # DocumentIR 主输入/输出
      document.md            # 阅读导出，不代替结构化 IR
      manifest.json          # 解析摘要及统一知识构建入口
      routes.jsonl
```

每个文件使用独立输出目录；不支持的格式记为 `unsupported`，坏文件记为 `failed`，其余文件继续处理。纯文本和纯原生文档不会触发模型加载。

### 压缩包展开与安全

ZIP/TAR 使用 `archive_security.py` 中的单一公开入口 `iter_archive_documents_safely()`。它按 BFS 惰性产出普通文件：发现文档后立即交给预处理，发现子压缩包则入队，不递归调用文档处理，也不等待整棵压缩树全部解压。DOCX/PPTX/XLSX 会先被识别为 Office 文档，不会误当普通 ZIP 展开。

压缩包根 `manifest.json` 使用扁平 `documents` 清单，不再嵌套 `children`。每个成员保留：

- `source_path`：从外层压缩包到当前文件的完整来源链；
- `archive_path`：包含当前文件的压缩包链；
- `relative_path`：当前文件在最内层压缩包中的相对路径；
- `path`：本成员的独立预处理产物目录。

安全边界拒绝绝对路径、`..` 路径穿越、软链接/硬链接、非普通文件、加密 ZIP 成员、重名成员和异常压缩比，并核对声明大小与实际写出字节。整次 BFS 共享文件数量、解压总字节和嵌套深度预算；默认上限分别为 10000 个成员、2 GiB、4 层。安全拒绝会使当前压缩包任务失败，不会把攻击样本静默记为普通不支持文档。加密 ZIP 明确报出 `Encrypted archive member is unsupported`，不提供密码遍历，也不在配置、日志或清单中保存密码。

## 基准实验

```bat
.venv\Scripts\python.exe scripts\debug\benchmark_parser.py --input "待处理目录" --output "var\bench-001" --rounds 3 --warmups 1 --gpu-workers 0
```

实验目录包含逐轮记录、输入哈希、解析配置、源码快照和 warm 轮中位数。基准只测解析，不把后续统一知识构建混入解析耗时。基准输出不能放在输入目录内，防止后续轮次把前轮产物当成输入。

## 逐块查看离线产物

每一层都完全信任上一层，所以要能停在任意一层单独验。查看器只读，把各层产物按 `block_id` 串起来，逐页显示红框，鼠标移到框上看该块在该层的产物；点击可固定。

```bat
.venv\Scripts\python.exe scripts\debug\inspect_document.py --root "var\build-exp01" --list
.venv\Scripts\python.exe scripts\debug\inspect_document.py --root "var\build-exp01" --document sql --open
.venv\Scripts\python.exe scripts\debug\inspect_document.py --parsed "var\parsed" --headings "var\headings.jsonl" --chunks "var\chunks"
```

- `--root` 自动探测解析、标题预测、切块、检索单元导出、索引与知识抽取各层；也可用 `--parsed/--headings/--chunks/--export/--index/--extraction` 单独指定某一层。
- 只读：不修改、不推断、不补写任何产物；找不到页图或某一层时只在界面标为缺失，不报错。
- 红框信息按层展开：解析层给类型、阅读顺序、置信度、来源引擎与原文；标题层给 label、层级与父标题、章节树节点；切块层给 chunk、层级、title_path 与切分原因；检索单元层给 unit、content_hash、密级、派生表格行记录、图题代理记录，以及向量所在文件与行号、BM25 文件与分词器；事实层给事实与逐字证据区间。
- 正文↔图片的引用关系目前代码里尚未实现，界面会如实标为缺失，并列出文档里实际存在的关系类型。

## 验证状态与当前边界

- 原生文本路由回归使用 SQL 实验的真实坐标覆盖：版面框顶部比 PDF 行框少 3.84 像素时，4 像素容差能保留首行 `MySQL2`，零容差复现漏行，大面积欠覆盖仍拒绝；同时验证配置传递与非法容差拒绝。DocumentIR 正文比较回归覆盖：`MYSQL → MYSQL2` 的稳定块对齐与字符插入区间、原件容器哈希变化但 IR 正文相同时的范围提示、同 ID 块重排、真实增删块、不同逻辑文档拒绝、文本／JSON 报告与输入只读。原始 DOCX 独立比较回归覆盖：主文档修改、页眉修改、嵌套文本框不重复提取、纯格式与元数据变化、相同原件、CLI 文本／JSON 输出、输入只读和报告不覆盖。路径身份回归覆盖：同一路径 `MYSQL → MYSQL2` 后 document/page/block ID 不变而原件 `content_hash` 改变；Qwen 续跑拒绝内容、模型配置变化和不完整检查点，且实验目录不参与输入指纹；批量切块拒绝陈旧 IR；合并与发布拒绝未标记路径身份的旧导出，发布也拒绝接入既存旧版本链；原件 SHA 仍控制 unchanged／新 revision，未变 child 继续复用 `vector_ref`。
- 当前测试套件为 65 个文件、540 个测试函数（另有 11 处 parametrize 子测试），实际通过数需以本机 `pytest -q` 为准；新增 facts／knowledge_units 互斥来源参数、事实检索记录确定性展开、源知识单元正文哈希与 quote 区间复核、权限和质量继承、独立索引类型、派生事实回答视图、错误来源拒绝及输入只读导出回归；新增默认关闭且默认仅清理 parent 的逐页 GPU 缓存清理、both／parent／worker 可选作用域、父／子进程开关继承、每页物理显存 before／after、OOM 失败 after 与 error_type、采样失败不改变页面结果、清理异常不掩盖原异常、Paddle ResourceExhausted 识别及四阶段入口参数转发回归；目录批次在原生模型关闭前先写出 `runtime_shutdown=pending` 清单，正常关闭后更新为 `completed`，Python 关闭异常记为 `failed`，并保留单文档结果与全部页级 trace，真实显存恢复及原生关闭安全仍须同输入 A/B 验证；新增自适应对话的规划／复核／回答严格 JSON 契约、generic 任务、运行时计划门禁、最多两次重规划、重复与无进展停止、实际检索及模型预算、ready 空证据拒绝、正文与数组一致引用、会话保存恢复、权限范围隔离、滚动摘要失败保留原文，以及 `/new`、单轮失败继续和 trace 的 CLI 回归；既有在线 QueryPlan、证据组形状与多跳依赖、检索前权限／质量／文档范围、数据库与本地目录混版拒绝、来源门禁、有限补检、Context 预算缺口、显式图题证据、索引指纹与资产复核、Agent 身份绑定及直接 CLI 回归继续通过；新增批量知识抽取直接消费 chunks 根目录、跨平台无 shell 循环、提取器复用及 skipped 审计回归；同时覆盖四种交互模式的路由、单路 Top-K 参数隔离、BM25 无数据库／无嵌入模型运行、dense 无本地索引运行、模式必需参数拒绝和旧命令自动兼容回归；同时覆盖 Cross-Encoder 默认离线、显式下载、query／document 成对批处理、标量分数校验、非有限分数拒绝、重排后保留 RRF 原排名，以及交互流程先取 RRF Top-30 再输出重排 Top-10 的回归；同时覆盖 dense＋BM25 加权 RRF 数值、双路／单路命中、参数校验、重复 ID、跨版本拒绝、pgvector 与本地索引清单一致性、混合会话模型复用和交互输出回归；覆盖 pgvector 交互式 Top-10 查询、单次模型加载、退出控制与 DSN 不输出、嵌入模型默认离线、本地下载路径与显式下载开关，以及空白 child 过滤审计、全空 parent 同步排除、全空文档批量 skipped 与原始 chunks 不变回归；覆盖批量检索单元导出仅消费完整性通过的非空文档并自动合并、排除块预测作用域与真实未知 ID 拒绝、空 IR／纯排除块无预测合法空结果及非空正文缺预测失败关闭、长输入逐块临时张量释放与 CUDA 缓存清理、层级提示 512 字符预览且不修改原文、逐文档 CUDA 缓存释放且保留模型、原生超长文本无损分段、现有 IR 与预测迁移备份、模型上下文超限生成前失败、原生 JSON／文本 IR 与 OCR 页联合加载且不重复的 Qwen 输入回归、Python 批量切块失败继续／续跑、空标题／空正文来源覆盖与全空 group 回归；覆盖中文 Windows GBK／GB18030 外部日志、OCR UTF-8 JSON 协议与中文响应、同一 Qwen 两阶段标题识别与层级恢复、本地单块分类七候选与 streaming 父节点 token 前缀约束、批量预测的文档隔离、按文档检查点与续跑跳过、四种层级模式、无模型纯原生 baseline、HF 本地量化模型加载与层级复用、本地生成设备与逐次耗时日志、CUDA 请求失败关闭、活动路径与上下文开关、流式当前标题编号隔离、自父节点拒绝、原生／编号锚点优先、模型标签别名与正文冗余层级审计、单块非法 JSON 白名单字段受限恢复及歧义拒绝、重复预测一致折叠与冲突拒绝、虚构额外 ID 丢弃及真实缺块拒绝、无占位输出的分类／层级纠正重试、原始错误响应诊断、不完整批次自动拆分及单块持续非法失败、`none` 下游一致平铺、零样本标题输入输出校验、DOCX 原生段落映射与样式回写、知识单元、章节树、CDC 与自然边界、两层父子块、双策略共享 groups／CDC、模态与质量完整性、显式题注叶子解析、纯资产导出／合并／版本快照、native_fixed 无预测编排、双策略统一适配器、压缩包安全、核心管线与并行边界，以及 BM25 分词／评分／序列化、稠密 Top-K 排序、两路索引查询和版本发布／向量复用。
- 自包含版本发布回归覆盖：切块与导出携带固定原件和真实资产、上游原件或资产后续变化不影响已构建输入、缺失或篡改原件／资产失败关闭、发布前后 input 全文件哈希不变、store 不能嵌套在 input 内，以及只传新 input＋store 时自动读取旧版本并复用向量。资产链另覆盖内容寻址去重、合并与索引真实文件复制、显式图题 BM25／dense／交互 BM25 命中、无图题空图片不编码、路径穿越拒绝和同路径换图触发批量 stale。
- 构建期向量化回归覆盖：离线假模型导出、重复正文去重编码、NPY 形状与 dtype、`vector_ref` 绑定、批量合并去重与冲突拒绝；向量复用回归覆盖命中即跳过编码、全部命中时不调用嵌入器、换模型必然不命中、复用与新编码维度冲突拒绝、来源向量形状／dtype／非有限数值失败关闭、输出目录已有同名向量拒绝，以及批量导出把已导出文档目录并入复用来源；发布回归覆盖纯文本导出拒绝、缺向量、错误引用、非法形状／dtype／非有限数值失败关闭，以及换模型时不复用旧向量。发布 CLI 只接收 input＋store，测试未加载真实嵌入模型，也不代表真实模型精度。
- 四阶段编排与版本比较回归覆盖：阶段顺序、参数传递、失败即停、新输出目录、可选逐文档发布、独立 OCR 解释器仅作用于 parse、最近两版增删移动、重复正文位置优先匹配、CLI JSON／文本输出及版本库只读。headings 结构化比较另覆盖路径剥离、行顺序、分类与层级分类、块增删、零共同块与 document_id 换血的不可判定报告、无层级时的 heading_level 归类、重复／缺失 block_id 失败关闭、输入只读和报告不覆盖；章节树比较覆盖纯 document_id 换血归零、MYSQL 单字符小改仅保留 title／title_path 差异、真实新增标题节点不被归一化抹掉、JSON Pointer 报告与 CLI 只读／不覆盖。小样本只验证构建编排和差异数据流，真实 OCR、Qwen 与嵌入模型仍需用本机模型和小数据集运行。
- 跨页关系回归覆盖：相邻页表格＋重复表头／明确续表生成 `proposed`、页眉过滤、输入 IR 不变、候选不被 M1 合并、accepted 关系仍按原逻辑合并、已有 accepted 不重复提案，以及不同表头、列数冲突、中间标题和普通未完段落不生成候选。跨页段落另覆盖强／中信号识别、句末标点与右侧新编号的阻断、high／medium／none 三档划分、`cross_page_auto_accept` 三种段落策略与表格默认接受、接受后仍走完整合并门禁、未接受候选以 `relation_not_explicitly_accepted` 拒绝，以及 `inspect_cross_page_paragraphs.py` 的只读输出。
- 本轮新增回归覆盖：表格结构规范化的 HTML／OTSL／管道表解析、合并告警、行列上限与校验失败关闭；DOCX `gridSpan`／`vMerge` 与显式 `tblHeader`、XLSX 合并范围与 `first_row_heuristic`、PPTX 跨度与 `first_row`；行级记录的表头拼装、`table_row_scope` 过滤、`source_row_numbers` 映射失败整块跳过、重复 `unit_id` 拒绝；索引启动时的行记录缺失／行数不符／schema 混入三类失败；按需上下文的申请预算、放行门禁、Evidence 扩展绑定、queue 推进与全局预算；同一候选加同一证据身份的去重；单元级重抽的受影响集合推导；任务类型路由表、硬约束、显式组级来源、四种路由模式与回退条件；章节范围前缀匹配与范围兜底；父块扩展的原子单元排除与逐级回退；证据冲突的事实字段与显式键值行两条路径、值保留策略与回答策略切换；查询清洗的规范化、注入模式拒绝、线索提取与已知绕过样例的 xfail 固化；问题单内容 ID、缺口类别映射、状态推导、审核决策、执行记录与回归门禁三道检查；六类版本对象的指纹稳定性与集合比较。
- CDC 冒烟样例将 80 个短句切成 14 个 child；只在开头编号增加一个字符后，第一个 child 改变，后续 13 个 child 正文完全不变。两版导出分别完成上游编码后，对应版本发布只复制 1 个新 child 的现成向量，其余 13 个 `vector_ref` 完全复用。该样例验证局部稳定性与数据流，不代表所有文档都只会改变一个块。
- 已用显式小型向量完成索引构建、BM25 独立查询及版本发布 CLI 冒烟，并用真实 Milvus Lite 文件库完成 FLAT+COSINE 建库、加载和 Top-K 查询；这些结果只验证算法和存储数据流。真实 `sentence-transformers` 模型尚未在本次环境中完成加载、检索精度或批量性能验证。
- 已在 Windows、RTX 4070 Laptop 8GB 上完成单页真实模型冒烟：布局模型、VLM 和轻量 OCR 均成功加载，一页产生 8 条区域路由且全部由轻量 OCR 识别，阅读顺序状态为 `confirmed`。该次 VLM 只加载未参与识别；单页成功不等于多栏精度、整本速度或显存峰值已经验收。
- 表格识别文本若既不是 HTML、也不是 OTSL 或管道表，会原样保存在 IR 并标 `table_structure_error=unparsed_table_text`，在 Markdown 的 `<pre>` 中展示，不伪装成结构化表格；能解析时挂 `metadata["table_structure"]`，单元格坐标是表格内逻辑行列，不是页面坐标。
- 统一知识构建保守生产跨页表格与跨页段落 `proposed` 候选，不做 LLM 改写或数据库写入；是否接受由 `cross_page_auto_accept` 策略决定（表格默认接受、段落默认不合并），真正合并仍由 `preprocess_document` 的门禁执行。候选生产不等于恢复精度已验收，跨页段落与跨页表格的真实召回／误报、表格真实结构识别精度、公式／图片模型精度、页面质量模型、多模态图片向量、CDC 检索调参和 pgvector／Milvus 的图题代理与行记录支持仍需另行实现或验证。
- 结果回流目前只自动执行页级重解析与单元级事实重抽两类局部动作，且处理器必须由调用方注入；切块与索引重建只产出命令并标 `planned`。回归门禁的指标检查默认关闭（`require_metrics=false`），在提供真实指标对比前不会拦截任何改动。
- 查询清洗不是安全边界，只做确定性规范化与显式模式匹配；间接注入、同音拆字、多轮分段等绕过不会命中，真正的约束在身份绑定、计划门禁、排序前权限与质量收敛和回答引用校验。
- 当前交付是 CLI 与 Python 库入口，不包含线上 FastAPI 服务。

运行全部测试：

```bat
.venv\Scripts\python.exe -m pip install pytest
.venv\Scripts\python.exe -m pytest -q
```
