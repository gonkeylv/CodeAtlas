# CodeAtlas

面向大型代码仓库的增量索引、混合检索与可溯源智能问答系统。

CodeAtlas 的目标不是把代码简单切块后丢进向量库，而是建立一条可评测、可扩展的代码检索链路：

- Tree-sitter 多语言结构解析（Python、JS/TS、Java、Go、C/C++、Rust）
- SQLite FTS5/BM25 与向量检索
- 符号定义、调用边与代码图谱扩展
- BM25、向量、图谱三路 Reciprocal Rank Fusion（RRF）
- LLM 查询分解、批量 Multi-Query 检索与第二层 RRF 融合
- 可选的确定性检索路由、逐阶段延迟追踪与配对评测
- USearch/HNSW 持久化近似向量索引与增量同步
- 基于文件内容哈希的增量索引与删除同步
- 文件路径和行号级引用
- 本地 Ollama `bge-m3` 语义检索 + 云端 OpenAI 兼容 LLM 问答（如智谱 BigModel，免单卡换模，同时兼容纯离线本地 Ollama Qwen）
- Git 历史 query-to-file 评测集生成
- BM25、向量、混合和图扩展检索消融实验
- RepoProbe 固定快照下载、问题集适配与一键检索基准
- RepoProbe Agent 容器合约适配、Checklist judge 评分与幻觉统计
- 大仓库评测 checkpoint/断点续跑、自动失败分类和 Markdown 报告
- 可查询进度、取消和失败原因的后台索引任务
- 支持多轮上下文、SSE 流式输出和引用校验的仓库问答
- 仓库管理、后台索引、流式聊天和源码预览一体化 Web 工作台
- CLI、FastAPI 与离线评测共用同一检索内核

当前已完成 `v0.21` 应用与评测闭环：索引、检索、代码图谱、查询分解、问答和评测共用同一存储与运行时。默认推荐**本地 Ollama `bge-m3` 检索 + 云端 OpenAI 兼容 LLM 问答**（消除 8 GB 单卡在 Embedding 与 7B 问答模型之间反复换模的 ~17 s 延迟，同时保留纯本地 Ollama 离线回退）。Web 工作台可以管理本地仓库、观察索引进度、进行多轮流式问答，并从回答引用打开带行号的源码证据。CodeAtlas 还可以作为 RepoProbe Agent 运行，将检索、引用校验和 Checklist 答案评分拆成独立指标，并对长时间批量实验进行逐题 checkpoint、失败重试和断点续跑。

## 1. 快速开始

Windows PowerShell：

```powershell
D:\anaconda\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

对任意本地 Git 仓库建立索引：

```powershell
codeatlas index "D:\path\to\repository"
codeatlas search "认证失败后在哪里刷新 token" --repo "D:\path\to\repository" --top-k 8
```

默认使用零配置的 hashing embedding 和持久化 USearch 索引，适合跑通流程和单元测试。推荐使用本地 Ollama + BGE-M3 建立真实语义索引：

```powershell
ollama pull bge-m3
$env:CODEATLAS_STATE_DIR = ".codeatlas-ollama"
$env:CODEATLAS_EMBEDDING_PROVIDER = "ollama"
codeatlas index "D:\path\to\repository"
```

`ollama` provider 默认连接 `http://localhost:11434` 并使用 `bge-m3`，无需 API Key。使用独立的 `CODEATLAS_STATE_DIR` 可以避免哈希向量与 BGE-M3 向量混用。也可以显式覆盖模型或地址：

```powershell
$env:CODEATLAS_EMBEDDING_MODEL = "bge-m3"
$env:CODEATLAS_EMBEDDING_BASE_URL = "http://localhost:11434"
```

使用云端或其他 OpenAI 兼容语义向量服务时：

```powershell
$env:CODEATLAS_EMBEDDING_PROVIDER = "openai"
$env:CODEATLAS_EMBEDDING_BASE_URL = "https://your-endpoint.example/v1"
$env:CODEATLAS_EMBEDDING_API_KEY = "..."
$env:CODEATLAS_EMBEDDING_MODEL = "your-embedding-model"
codeatlas index "D:\path\to\repository"
```

如果有独立的 PyTorch CUDA 环境，可以按需启动 [BGE-M3 本地 Embedding 服务](integrations/bge_m3/README.md)，用同一题集对照 Ollama 的召回、检索延迟与建索引时间。

推荐使用**本地 BGE-M3 检索 + 云端 OpenAI 兼容 Chat API**（如智谱 BigModel `glm-5.3-flashx` 或免费 `glm-4-flash-250414`），本机显存仅常驻 ~1.6 GB 的 `bge-m3`，无单卡换模开销：

```powershell
$env:CODEATLAS_CHAT_PROVIDER = "openai"
$env:CODEATLAS_CHAT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
$env:CODEATLAS_CHAT_API_KEY = "<your-api-key>"
$env:CODEATLAS_CHAT_MODEL = "glm-5.3-flashx"
codeatlas ask "用户登录失败时系统会如何重试？" --repo "D:\path\to\repository"
```

如需完全离线运行，也可以切换为本地 Ollama 问答（默认 `qwen2.5:7b-instruct`，地址 `http://localhost:11434/v1`）：

```powershell
$env:CODEATLAS_CHAT_PROVIDER = "ollama"
codeatlas ask "用户登录失败时系统会如何重试？" --repo "D:\path\to\repository"
```

复杂业务逻辑问题可以显式启用查询改写。原始问题始终保留；模型连接失败、JSON
格式错误或没有生成有效查询时会自动回退为单查询，不会中断搜索：

```powershell
$env:CODEATLAS_QUERY_REWRITE_ENABLED = "true"
$env:CODEATLAS_QUERY_REWRITE_MAX_QUERIES = "4"
codeatlas rewrite-query "登录失败后，重试、限流和错误返回是怎么串起来的？"
codeatlas search "登录失败后，重试、限流和错误返回是怎么串起来的？" `
  --repo "D:\path\to\repository" --top-k 10
```

查询改写复用 `CODEATLAS_CHAT_*` 模型配置。可通过
`CODEATLAS_QUERY_REWRITE_TIMEOUT_SECONDS`、`CODEATLAS_QUERY_REWRITE_MAX_TOKENS`、
`CODEATLAS_QUERY_REWRITE_RRF_K` 和 `CODEATLAS_QUERY_REWRITE_CANDIDATE_MULTIPLIER`
控制超时、生成长度和融合候选规模。

启动 API：

```powershell
codeatlas serve --host 127.0.0.1 --port 8000
```

在 Windows 上也可以用 `powershell.exe -NoProfile -File scripts/Start-CodeAtlas.ps1`
启动本地工作台。启动器支持三种运行组合（全部在被 `.gitignore` 忽略的 `.codeatlas/local-launch.json` 中配置）：
- **本地 PyTorch CUDA 双档 Embedding + 云端 OpenAI 兼容 LLM（推荐，免启动 Ollama）**：
  - **高召回长代码档 (`"embeddingBackend": "cuda-bge-m3"`)**：568M / 1024 维 / 4K 上下文，适合注重长函数极限召回的中大型仓库（Flask 建索引 `72.6 chunks/s`、38 题 P50 `17.5 ms`）。
  - **极速万文件档 (`"embeddingBackend": "cuda-e5-small"`)**：118M / 384 维 / 官方 `query:`/`passage:` 前缀，适合万文件级 Monorepo 与极致延迟（ADK 8,757 块仅 `45 s`、Flask `5.8 s`、82 题 P50 `26.4 ms`、1.3 万文件 LobeHub 全量 `33.1 min` 且热态检索 `171–174 ms`）。
- **本地 Ollama BGE-M3 + 云端 OpenAI 兼容 LLM（零额外权重下载，8 GB 单卡免换模）**：在环境变量中提供 `BIGMODEL_API_KEY` / `CODEATLAS_CHAT_API_KEY`，或在 `.codeatlas/local-launch.json` 中配置 `chatProvider`、`chatBaseUrl`、`chatModel` 和 `chatApiKey`；此时本机 Ollama 只常驻轻量 `bge-m3`（约 1.6 GB 显存），不再加载本地 7B 问答模型。
- **全本地 Ollama 回退**：未配置云端 Key 且未启用 `cuda-bge-m3` 时，自动回退为本地 `bge-m3` + `qwen2.5:7b-instruct`。

可以用 `-NoBrowser` 只启动服务，用 `-Stop` 停止该启动器开启的全部服务（Web、CUDA Embedding、Ollama）。`.codeatlas/local-launch.json` 还可选设置 `python`、`state`、`ollama`、`models`、`ollamaKeepAlive`、`webPort`、`embeddingPort` 和 `ollamaPort`。Python 默认为项目的 `.venv`，工作台索引默认为 `.codeatlas/local-workspace`（`cuda-bge-m3` 模式下默认为 `.codeatlas/local-workspace-cuda`）。

启动后访问 [http://127.0.0.1:8000](http://127.0.0.1:8000) 打开本地工作台。页面提供：

- 本地仓库注册、列表和规模统计
- 后台增量索引、实时进度与取消
- 在左侧选择仓库后，在「源码检索」页输入文件名、符号或问题，点击结果查看带行号的源码
- 多轮 SSE 流式问答和最终引用审计
- 每轮问答显示检索、模型首字和总耗时。三个时间都从后端开始处理请求时计起，正文在引用校验后显示。
- 点击 `[[path:start-end]]` 引用查看源码上下文
- 删除 CodeAtlas 索引但保留本地源码

可通过 `CODEATLAS_ANSWER_PROMPT_STYLE=compact` 请求简短的分点回答。
`CODEATLAS_ANSWER_CONTEXT_MAX_CHARS` 控制发送给模型的源码片段字符预算，默认 40,000。
预算按召回顺序保留完整片段，首条即使超出预算仍会保留。
`CODEATLAS_CHAT_MAX_TOKENS` 可限制输出长度。这些设置作用于生成阶段，检索排序与 Top-K 由检索配置控制。
三道真实源码题的延迟对照和人工核对结果见 [本地问答评测](docs/benchmarks/LOCAL_CHAT_LATENCY.md)。

仓库管理 API：

```text
POST   /repositories
GET    /repositories
GET    /repositories/{repository_id}
POST   /repositories/{repository_id}/index
GET    /repositories/{repository_id}/source
DELETE /repositories/{repository_id}
```

`DELETE /repositories/{repository_id}` 只删除 SQLite、FTS 和 USearch 中的索引数据，响应始终包含 `source_deleted=false`；存在活跃索引任务时会返回 `409`，不会与后台写入并发删除。

大型仓库建议使用后台索引 API，提交任务会立即返回 `job_id`：

```powershell
$body = @{ repository = "D:\path\to\repository" } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/index/jobs" `
  -ContentType "application/json" -Body $body

Invoke-RestMethod "http://127.0.0.1:8000/index/jobs/$($job.id)"
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/index/jobs/$($job.id)/cancel"
```

任务状态包括 `queued`、`running`、`completed`、`failed` 和 `cancelled`，响应中包含当前阶段、文件进度、当前文件、统计结果与失败原因。同一仓库的重复提交会复用正在运行的任务；索引执行采用单工作线程，避免多个大型任务同时争用本地模型和索引文件。当前任务元数据保存在服务进程内，服务重启后可重新提交增量索引。

多轮同步问答通过 `history` 传入之前的用户和助手消息：

```powershell
$body = @{
  repository = "D:\path\to\repository"
  query = "它失败时会怎么处理？"
  history = @(
    @{ role = "user"; content = "令牌刷新入口在哪里？" },
    @{ role = "assistant"; content = "入口是 refresh_token。" }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/ask" `
  -ContentType "application/json" -Body $body
```

流式问答使用 SSE：

```powershell
curl.exe -N -X POST "http://127.0.0.1:8000/ask/stream" `
  -H "Content-Type: application/json" `
  --data-binary $body
```

事件顺序为 `evidence`、若干 `delta`，最后为 `done`。`delta` 带有 `provisional=true`，表示内容仍未完成引用校验；客户端应以 `done.answer` 作为最终可展示答案。若回答缺少引用、引用了未召回的代码或没有检索证据，`done.grounded=false` 并返回 `refusal_reason`。同步 `/ask` 同样执行该校验，不会直接返回未经验证的生成结果。

当前引用审计验证的是模型引用是否真实存在于本次召回证据中，可以阻止伪造路径和无引用回答；它不等同于对回答中每一项自然语言断言进行形式化事实验证。

## 2. 系统架构

```text
Repository
   │  Git-aware discovery + content hash
   ▼
Language detection ──▶ Tree-sitter / symbol-aware chunking
   │
   ├──▶ SQLite FTS5 (BM25)
   └──▶ Embedding store ──▶ persistent USearch/HNSW
   └──▶ Symbol + call graph
              │
Query ─▶ optional LLM decomposition ─▶ original + rewritten queries
              │                                  │
              └──────────────────────────────────┘
                                                 ▼
                          BM25 + vector + graph RRF per query
                                      │  batched embeddings
                                      ▼
                              optional query-level RRF
                                      │
                                      ├──▶ path:line search evidence
                                      └──▶ Context builder ─▶ LLM ─▶ grounded answer
```

详细设计见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，评测规范见 [docs/EVALUATION.md](docs/EVALUATION.md)，后续计划见 [docs/ROADMAP.md](docs/ROADMAP.md)。

## 3. 离线评测

数据集为 JSONL，每行包含查询以及相关文件或符号：

```json
{"query":"token refresh retry", "relevant_files":["src/auth/refresh.py"], "relevant_symbols":["TokenService.refresh"]}
```

运行：

```powershell
codeatlas evaluate examples/eval.sample.jsonl --repo "D:\path\to\repository" `
  --top-k 10 --details --output reports\evaluation.json

codeatlas benchmark-ann examples/eval.sample.jsonl --repo "D:\path\to\repository" `
  --top-k 10 --output reports\ann-vs-exact.json

codeatlas generate-git-dataset --repo "D:\path\to\repository" `
  --output datasets\git-history.jsonl --max-cases 200

codeatlas benchmark-ablation datasets\git-history.jsonl `
  --repo "D:\path\to\repository" --split test --top-k 10 --diversity `
  --output reports\ablation-test.json

codeatlas benchmark-paired datasets\git-history.jsonl `
  --repo "D:\path\to\repository" --split validation `
  --baseline hybrid_diverse --candidate hybrid_graph_diverse `
  --repeats 2 --output reports\paired-validation.json

codeatlas prepare-review datasets\git-history.jsonl --split validation `
  --output datasets\review-validation.pending.jsonl

$env:CODEATLAS_QUERY_REWRITE_ENABLED = "true"
codeatlas benchmark-query-rewrite datasets\git-history.jsonl `
  --repo "D:\path\to\repository" --split test --top-k 10 `
  --output reports\query-rewrite-test.json

codeatlas benchmark-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --max-cases 300 --top-k 10

codeatlas trace-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --top-k 10 --retrieve-only

codeatlas score-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --scoring-model qwen2.5:14b-instruct --iterations 3

codeatlas analyze-repoprobe adk-python `
  --workspace "D:\benchmarks\CodeAtlas" `
  --catalog "D:\benchmarks\CodeAtlas\sources\RepoProbe"
```

输出 Hit Rate@K、Recall@K、MRR、nDCG@K、P50/P95 延迟和逐查询失败详情。`benchmark-ann` 对比 HNSW 与精确余弦检索；`benchmark-ablation` 使用相同标注对比 BM25、向量、两路混合和图扩展混合检索，`--diversity` 增加文件覆盖约束版本；`benchmark-paired` 逐题交错运行两个版本并报告退步问题和延迟差；`benchmark-query-rewrite` 只改变查询改写与第二层 RRF，用于判断 Multi-Query 的收益是否覆盖额外 LLM 延迟。

实验性路由默认关闭。设置 `CODEATLAS_ADAPTIVE_RETRIEVAL_ENABLED=true` 后，短且明确的代码定位问题可走纯词法路径，调用关系问题走图扩展，其余问题保留混合检索；纯词法结果为空时回退混合检索。可用 `codeatlas profile-search "Where is Runner.run_async defined?" --repo <仓库路径> --variant adaptive` 查看路径及各阶段耗时。此路由尚未在人工审核的通用问题集上证明整体收益，不应作为默认提速结论。

默认检索每个文件最多取 2 个代码块，避免同一文件占满 Top-K；不足 Top-K 时会回填其余代码块。可通过 `CODEATLAS_RETRIEVAL_MAX_CHUNKS_PER_FILE` 调整。默认保留图扩展；需要更低延迟时设置 `CODEATLAS_RETRIEVAL_GRAPH_ENABLED=false`。ANN 索引在同一进程内复用，索引更新后自动失效；BM25 与查询向量生成并行。

Git 历史标注是可扩展的弱监督数据，不等同于人工审核的 Issue-to-File 测试集。正式实验前应审核测试集，并记录被索引的 Git 快照，详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

RepoProbe 一键基准的工作区结构、固定 commit 策略和结果解读见 [docs/REPOPROBE.md](docs/REPOPROBE.md)。Agent 容器接入、镜像内预建索引和 Checklist judge 配置见 [docs/REPOPROBE_AGENT.md](docs/REPOPROBE_AGENT.md)。目标仓库、索引和数据集不提交到 CodeAtlas 源码仓库。

首次真实仓库运行见 [google/adk-python pilot benchmark](docs/benchmarks/ADK_PILOT.md)。该报告明确保留了弱标注和小测试集限制，不将 pilot 数字当作正式结论。

完整的 BGE-M3 + Qwen 本地大仓库实验见 [google/adk-python v0.8 reproducible benchmark](docs/benchmarks/ADK_LARGE_REPO_V080.md)：覆盖 1,203 个文件、8,757 个代码块、四路检索消融、30 个 RepoProbe 问题、引用审计、Checklist 评分和自动失败分类。

查询分解的独立对照见 [CodeAtlas v0.9 query-rewrite benchmark](docs/benchmarks/QUERY_REWRITE_V090.md)：在同一快照和 30 条测试集上，Multi-Query 提升 Recall、MRR 和 nDCG，同时完整报告额外在线延迟和适用边界。

文件覆盖约束与检索延迟的对照见 [CodeAtlas v0.10 retrieval benchmark](docs/benchmarks/RETRIEVAL_V010.md)。

逐题交错评测结果和人工审核流程见 [CodeAtlas v0.11 paired evaluation](docs/benchmarks/PAIRED_EVAL_V011.md)。

检索策略对答案、引用和 Checklist 分数的影响见 [CodeAtlas v0.12 answer comparison](docs/benchmarks/ANSWER_COMPARISON_V012.md)。

原始答案诊断与提示词试跑见 [CodeAtlas v0.13 answer diagnostics](docs/benchmarks/ANSWER_DIAGNOSTICS_V013.md)。

同证据提示词对照与风险案例见 [CodeAtlas v0.14 prompt ablation](docs/benchmarks/PROMPT_ABLATION_V014.md)。

检索路由与阶段耗时的试验和失败案例见 [CodeAtlas v0.15 adaptive retrieval](docs/benchmarks/ADAPTIVE_RETRIEVAL_V015.md)。

精确定位使用已建立的符号和文件索引。设置 `CODEATLAS_EXACT_NAVIGATION_ENABLED=true` 后，可以用 `Where is Runner.run_async defined?` 或 `定位 src/google/adk/runners.py` 测试。命中唯一目标时无需调用 embedding，歧义或缺失时继续原有检索。30 道人工编写并逐行核对源码的评测题、分题型数据和复现命令见 [v0.16 精确定位实验](docs/benchmarks/EXACT_NAVIGATION_V016.md)。

`diagnose-candidates` 能按题输出标注所在的词法、向量、图扩展、融合和最终结果排名。实验变体 `call_source` 在明确询问调用关系时，降低测试、示例和文档目录的排序权重。复现方法与结果见 [v0.17 调用关系检索实验](docs/benchmarks/CALL_RETRIEVAL_V017.md)。

可选变体 `call_sites` 在短问题明确指出调用方、候选也命中该符号时，按图谱里的调用行补回证据。运行时可用 `CODEATLAS_SCOPED_CALLS_ENABLED=true` 打开。复现方式与定向扩展的结果见 [v0.18 调用点扩展实验](docs/benchmarks/CALL_SITES_V018.md)。

`trace-answer-audit`、`prepare-answer-review` 和 `summarize-answer-audit` 用于对照两组最终回答。报告同时记录检索命中的标注、进入上下文的标注、引用校验与逐题复核结论。数据、审核规则和复现命令见 [v0.19 答案证据审核](docs/benchmarks/ANSWER_EVIDENCE_V019.md)。

设置 `CODEATLAS_SCOPED_CALLS_ENABLED=true` 和 `CODEATLAS_FOCUS_CALL_SITES=true`，可对明确询问单个调用点的问题实验性缩小上下文。相关方法、样本与结果见 [v0.20 调用点问答](docs/benchmarks/CALL_ANSWER_FOCUS_V020.md)。

设置 `CODEATLAS_DIRECT_CALL_SITES=true` 和 `CODEATLAS_SCOPED_CALLS_ENABLED=true` 可试用 Python 单调用点直接回答。代码能确认匹配表达式时，系统直接展示调用方、接收对象、方法和源码引用。双仓库评测见 [v0.21 基准报告](docs/benchmarks/CROSS_REPO_CALLS_V021.md)。

复杂题实验使用 `CODEATLAS_FOCUSED_EVIDENCE_ENABLED=true`。它为自然语言调用题重排首轮候选，也能在首轮命中的少量文件里补一个源码片段。可以用 `navigation_and_focused_module_evidence` 跑独立对照。适用场景、分题型结果和实验设置见 [复杂题证据检索评测](docs/benchmarks/FOCUSED_EVIDENCE.md)。

按词法文件名补查还需要 `CODEATLAS_LEXICAL_MODULE_ANCHOR_ENABLED=true`。两种复杂题策略与原基线的双仓库比较见 [词法文件补查与检索总测](docs/benchmarks/LEXICAL_MODULE_RECALL.md)。

测试到实现的图谱桥接、检索路径存储加速（免反序列化向量 + SQLite 连接复用）与子行号引用校验的复现报告见 [图谱桥接与存储检索性能评测](docs/benchmarks/TEST_BRIDGE_AND_STORAGE_PERF.md)。

本地 BGE-M3 检索搭配本地 Qwen 7B 与云端 BigModel 模型（`glm-5.3-flashx`、`glm-4-flash-250414`、`glm-4-flash`）的 12 题固定证据对照见 [本地 BGE + 云端 LLM 问答对照](docs/benchmarks/CLOUD_CHAT_COMPARISON.md)。

PyTorch CUDA FP16 BGE-M3（`integrations/bge_m3/serve.py`）配合跨文件批量索引对比 Ollama 的建索引吞吐与 38 题检索延迟实测见 [CUDA FP16 BGE-M3 加速评测](docs/benchmarks/CUDA_BGE_M3_PERF.md)。

4 款本地 CUDA Embedding 模型（`bge-m3` / `multilingual-e5-small` / `jina-v2-base-code` / `bge-small-en-v1.5`）的中英文召回×速度消融、82 题全集与 1.3 万文件 LobeHub 实测见 [Embedding 模型速度与召回消融](docs/benchmarks/EMBEDDING_MODEL_ABLATION.md)。

## 4. 开发与验证

```powershell
pytest
ruff check .
```

## 5. 设计原则

1. **检索先于生成**：搜索功能不依赖 LLM，可以独立评测。
2. **默认可运行**：没有模型 API 时仍可使用 BM25 + hashing embedding。
3. **结果可追溯**：所有上下文携带仓库相对路径和行号。
4. **增量优先**：重复索引只处理新增、修改和删除的文件。
5. **算法可替换**：Embedding、Chunker、Retriever 和生成模型均通过接口隔离。

小型数据集可切换为精确余弦扫描，便于进行 ANN 召回率对照实验：

```powershell
$env:CODEATLAS_VECTOR_BACKEND = "exact"
```

