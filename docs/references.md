# 参考仓库核查与来源说明

核查日期：2026-11-17（Asia/Shanghai）。以下结论来自当天读取默认分支 HEAD 的 README、许可证和列出的源码；版本固定到 commit，不把 README 宣称的能力当作实测结果。**未安装、运行或评测这些仓库，也没有将它们的实现复制进 ResearchCheck。** 机器可读的版本与所读文件 SHA-256 见 [reference-lock.json](reference-lock.json)。

## 版本快照

### 本地中文分词依赖

2026-11-28 接入 [Jieba](https://github.com/fxsjy/jieba)，固定 PyPI 版本 `0.42.1`，上游声明 MIT 许可（[LICENSE](https://github.com/fxsjy/jieba/blob/master/LICENSE)）。通过包依赖调用其分词 API，不复制上游实现；本项目保留词表与分词规则的边界说明，未整体引入外部停用词表。问题与论文的中文片段使用搜索模式，英文和代码参数由项目规则处理。本次验证本地分词及工程测试，没有声称该依赖提升了真实论文检索指标。

### 原有参考仓库

| 仓库 | 默认分支 / 核实的 commit | 版本信息 | 根许可证 |
|---|---|---|---|
| [Huixin615/my-research-agent](https://github.com/Huixin615/my-research-agent) | master / `d3c6c8d9992575504103a2ad39cd338d3f38083e` | Go 工程；未核实发布二进制与此 commit 的对应关系 | MIT |
| [opendatalab/Sciverse-Agent-Tools](https://github.com/opendatalab/Sciverse-Agent-Tools) | main / `ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3` | Python SDK 的 pyproject.toml 为 `1.0.1`，Python ≥3.10 | Apache-2.0 |
| [sylearn/paper_copilot](https://github.com/sylearn/paper_copilot) | master / `43f79fe58c0485e2b9a353c402811c201f99e8da` | README 要求 Python ≥3.10；未核实发行包版本 | MIT |
| [Future-House/paper-qa](https://github.com/Future-House/paper-qa) | main / `c692d0dfeac4a0296599f7fe21a253a58b7ac12a` | README 使用 PaperQA2 名称、2025-12 起采用 CalVer；pyproject 动态生成版本，Python ≥3.11,<3.15 | Apache-2.0 |
| [allenai/asta-bench](https://github.com/allenai/asta-bench) | main / `b0f436711e052cec1f216c296e804c70e4ec529b` | pyproject.toml 为 `0.5.5`，Python ≥3.11 | Apache-2.0 |

HEAD 使用 GitHub REST 读取（Sciverse API 限流，改用 `git ls-remote` 并浅克隆只读核查）。关键源文件按完整 commit 获取。README 中的版本、安装链接可能落后于代码，因此表中分别记录；没有用 GitHub stars、README 示例答案或营销措辞证明功能效果。

## 1. my-research-agent

- [README](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/README.md) 展示 arXiv 推送、偏好评分、BibTeX 导入和本地 PDF 解读；工程实际使用 Go，不能直接当成统一 Python 后端。
- [routine.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/agent/routine.go#L18) 用 LLM 工具调用进行检索，程序限制最多 5 轮；提示词要求低相关结果时调整 query。提示词约束本身不能证明模型一定有效修复检索。
- [arxiv.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/skills/arxiv.go#L201) 构造 arXiv API 请求，最多 3 次 HTTP 尝试，间隔为 2/4/6 秒。README 的“指数退避”表述与此处的线性递增实现不相同。
- [rag.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/agent/rag.go#L16) 从高分历史论文召回最多 3 篇；[text_processor.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/utils/text_processor.go#L65) 的 `CalculateSemanticSimilarity` 实际计算小写空白分词的词重叠，没有调用 Embedding API。函数名不能作为向量检索证据。
- [ingest.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/agent/ingest.go#L13) 检测特定 BibTeX 标记走本地解析，否则走模型；[deepread.go](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/internal/agent/deepread.go#L14) 当前只接受本地 PDF，明确拒绝在线链接；纯文本抽取后拼接输入模型，没有在该流程保留逐条结论的页码证据。

借鉴：工具结果反馈、显式轮数限制、个人文献偏好与本地导入。ResearchCheck 仍需独立实现论文—代码对照、运行预算和可复算评测。这里没有证明该仓库覆盖这些需求。

## 2. Sciverse-Agent-Tools

- [README](https://github.com/opendatalab/Sciverse-Agent-Tools/blob/ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3/README.md) 与 [Python client.py](https://github.com/opendatalab/Sciverse-Agent-Tools/blob/ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3/packages/python/src/sciverse/client.py#L116) 对应远端学术检索 API：`list_catalog`、`search_metadata`、`semantic_search`、`list_paper_relations`、`read_content`、`get_resource` 六个正式工具；同时保留旧接口兼容代码。SDK 示例里的 Agent 循环由调用方提供。
- 构造器从参数、环境变量或凭证文件读取 Bearer token；没有 token 会抛异常，默认后端为 `https://api.sciverse.space`。这是客户端/工具协议实现，不能据此宣称后端数据库可离线部署、服务完全免费或无配额。
- [read_content](https://github.com/opendatalab/Sciverse-Agent-Tools/blob/ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3/packages/python/src/sciverse/client.py#L301) 用 `doc_id` 和 Unicode 字符位置读取原文范围；引用关系接口使用 `unique_id`，两种身份不能混用。README 提醒全文可访问性取决于内容和权限；429 表示生产网关配额/限流。
- [MCP server.ts](https://github.com/opendatalab/Sciverse-Agent-Tools/blob/ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3/packages/mcp/src/server.ts#L14) 注册工具列表和执行处理器，将调用交给工具客户端；未提供 ResearchCheck 的任务状态机或论文—代码核验器。

借鉴：统一工具 schema、字段目录发现、受限语义检索和相邻原文扩展。计划作为可选外部证据源接入，本地文档流程不能依赖它。图像资源接口超出本项目第一版范围。本次没有 Sciverse token，也没有测试检索后端可用性、价格或质量。

## 3. paper_copilot

- [README](https://github.com/sylearn/paper_copilot/blob/43f79fe58c0485e2b9a353c402811c201f99e8da/README.md) 描述本地知识库、问答和会话管理；其中 clone 示例指向另一个仓库地址，核查仍以用户指定的 `sylearn/paper_copilot` 为准。
- [vector_indexer.py](https://github.com/sylearn/paper_copilot/blob/43f79fe58c0485e2b9a353c402811c201f99e8da/src/vector_indexer.py#L23) 调用现成 Embedding API，按字符切块并重叠，SQLite 保存正文与序列化向量，Python 中做余弦检索。只用“文件名对应的表已存在”跳过索引，不能作为内容或模型版本失效机制。
- [agent.py](https://github.com/sylearn/paper_copilot/blob/43f79fe58c0485e2b9a353c402811c201f99e8da/src/agent.py#L58) 过滤检索结果后将原文拼进用户消息，并把消息累加进 history；支持会话 JSON 保存与加载。这里的会话持久化不能直接等同于可恢复的科研任务状态管理。

借鉴：本地文献索引与 CLI 的低成本入口。ResearchCheck 使用结构化证据、明确版本和独立过程记录，避免重复原文无限增长。不复用上游的 pickle 持久化实现。

## 4. paper-qa / PaperQA2

- [README](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/README.md) 描述“检索文献→收集证据→生成答案”，并支持 Agent 重新组织检索；当前仓库也包含多模态阅读等能力，本项目只参考文本证据流程。
- [GatherEvidence](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/agents/tools.py#L217) 调用 `Docs.aget_evidence` 收集上下文，返回当前问题的排序证据和状态；[GenerateAnswer](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/agents/tools.py#L314) 进一步调用 `Docs.aquery` 生成答案。
- [docs.py](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/docs.py) 与 [core.py](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/core.py) 区分原始文本、上下文摘要和模型结果；核心代码对不合法上下文 JSON/超时设专门错误，保留模型结果以供成本跟踪。
- [pyproject.toml](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/pyproject.toml) 使用 `setuptools_scm` 动态版本，故未从 README 名称推定具体 PyPI 最新版本；当前最低 Python 为 3.11，与本机 3.9 不同。

借鉴：证据收集与答案生成分离、引用定位、过程状态和成本记录。未把其论文报告的质量指标视作 ResearchCheck 的效果；也没有证明该工具已具备跨论文与仓库的实际配置追踪、预算实验和差异标注评测。

## 5. asta-bench

- [README](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/README.md) 定位是科研 Agent 评测框架，包含检索、文献问答、代码执行、数据分析等任务，以及标准工具和运行环境。README 的 clone 示例仍使用旧 tag，当前版本以 [pyproject.toml](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/pyproject.toml#L7) 的 0.5.5 和上述 commit 为准。
- [code_diagnostics/task.py](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/code_diagnostics/task.py#L273) 在 sandbox 中执行代码，分别记录可执行性、输出与变量指标，并处理超时；[任务定义](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/code_diagnostics/task.py#L419) 使用 Docker 并提供 dev/test 入口。这支持将“命令成功”和“行为正确”分开记录的设计。
- [sqa/task.py](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/evals/sqa/task.py#L467) 包括内容、精确性、引用的评分器，显式区分 dev/test 并给检索设时间约束；其中一些评分调用模型，会产生额外成本。
- [SandboxToolManager](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/astabench/util/sandbox/sandbox_tool_manager.py#L230) 将宿主工具通过受控接口提供给隔离代码，并保留日志。借鉴能力边界与记录方式，不在第一版引入整套框架。
- README 要求对应模型/检索凭证；数据集需要 Hugging Face 访问许可。部分任务资源需求明显高于轻量本地验证。代码根许可证并不自动授予数据集或第三方任务资料使用权。

借鉴：固定 split、求解与评分分离、可复算产物、工具权限一致性、调用成本记录。它可作后续补充能力评测；ResearchCheck 仍需要自己的论文条件、定位、差异和故障修复评测集。

## 2026-11-20 补充参考：dailypaper-skills

本轮根据用户提供的 [huangkiki/dailypaper-skills](https://github.com/huangkiki/dailypaper-skills) 的公开main分支说明与源码规划主题订阅，读取了README、ARCHITECTURE.md、LICENSE、daily-papers-fetch/SKILL.md，以及 [fetch_and_score.py](https://github.com/huangkiki/dailypaper-skills/blob/main/skills/daily-papers/fetch_and_score.py) 和 [agent_ranker.py](https://github.com/huangkiki/dailypaper-skills/blob/main/skills/_shared/agent_ranker.py)。此次未锁定发行版本，也未安装运行该仓库。

借鉴分阶段发现、明确兴趣条件、保留筛选依据和历史去重的设计；ResearchCheck独立实现Python主题查询、LangGraph获取/规则筛选/提交、SQLite收件箱及编号阅读。没有复制该项目的源码、提示词、笔记模板或测试数据，也没有将其效果指标移植为本项目结果。本轮只支持arXiv元数据关键词筛选，不宣称具备其宿主模型评分、Hugging Face热门来源、公式/图表阅读或概念笔记能力。

该仓库声明 [Apache-2.0](https://github.com/huangkiki/dailypaper-skills/blob/main/LICENSE)。未来若实际复用其受保护内容，需要随衍生分发保留许可证、适用归属通知和修改说明。

## 许可证与实际复用边界

本次仅参考设计并在文档保留出处；**未复制所列参考仓库的源码、提示词模板、数据集或测试数据**。临时核查副本位于系统临时目录，不属于 ResearchCheck 发布产物。

- MIT：[my-research-agent LICENSE](https://github.com/Huixin615/my-research-agent/blob/d3c6c8d9992575504103a2ad39cd338d3f38083e/LICENSE)、[paper_copilot LICENSE](https://github.com/sylearn/paper_copilot/blob/43f79fe58c0485e2b9a353c402811c201f99e8da/LICENSE)。若后续复制实质内容，需随副本保留上游版权和许可文本；paper_copilot 原始版权行含占位符，应原样保留，不替上游推定作者信息。
- Apache-2.0：[Sciverse LICENSE](https://github.com/opendatalab/Sciverse-Agent-Tools/blob/ee6983d4e7ffe660a0b0d33696a6a047be4d0ac3/LICENSE)、[paper-qa LICENSE](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/LICENSE)、[asta-bench LICENSE](https://github.com/allenai/asta-bench/blob/b0f436711e052cec1f216c296e804c70e4ec529b/LICENSE)。若后续再分发衍生内容，需要提供许可证、保留相关通知、标明修改，并保留适用的 NOTICE 归属信息。
- 根许可证只描述核查到的工程许可。若实际引入依赖、子模块、论文全文、服务结果或评测数据，需要分别记录其来源与许可/服务条款，不能从工程许可证推定全部资料可以自由再分发。

这份核查没有对上游做完整安全审计，也没有对未阅读的调用路径作“未实现”的绝对判断。其作用是约束本项目的设计依据与复用范围。


## 2026-11-22 README 组织参考

本次读取 [dailypaper-skills 中文 README](https://github.com/huangkiki/dailypaper-skills/blob/main/README.zh-CN.md) 与 [paper-deep-reader-skill README](https://github.com/Linwei-Chen/paper-deep-reader-skill/blob/main/README.md)，参考面向用户说明入口、交互示例、产物与能力边界的组织思路。此次只阅读公开 main 分支文档，没有锁定其源码版本或安装运行；不据 README 证明上游实际效果。

ResearchCheck 的文字、流程图与示例按本项目源码独立编写，没有复制上游 README 段落、源码、提示词或报告模板。前者仓库声明 Apache-2.0，后者仓库声明 MIT；声明不扩展到第三方论文或服务内容。既有五个参考项目的锁定版本记录保留在上文与 `reference-lock.json`。
