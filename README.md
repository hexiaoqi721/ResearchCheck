# ResearchCheck

**用中文追论文、带着问题读原文，把论文描述、代码证据和运行记录放在一起核对。**

ResearchCheck 是一个基于 **Python + LangGraph + SQLite** 的科研助手，主要面向 Agent、RAG、检索和 Agent Memory 等文本研究方向。输入论文标题即可从 arXiv 获取全文；也可以订阅研究主题，把候选论文放进本地收件箱，再按编号继续阅读。

项目目前提供持续交互的终端界面，不需要本地 GPU。模型问答与语义筛选使用现成 API；未配置密钥时，仍可使用关键词检索、文献管理、链接提取和本地核验示例。

[快速开始](#快速开始) · [日常用法](#日常用法) · [配置模型](#配置模型) · [数据与报告](#数据与报告) · [测试](#测试与验证边界) · [发布检查](docs/publishing.md)

## 能做什么

| 需求 | 当前能力 |
| --- | --- |
| 按标题读论文 | arXiv 标题 / ID 检索、候选选择、获取 HTML 或可提取文字的 PDF |
| 带着问题继续读 | 中文追问、原文证据定位、带引用回答；复用已获取的全文 |
| 追踪研究方向 | 中文兴趣草案、缩写与全称多路检索、手动更新、本地收件箱、按编号阅读 |
| 挑选相关论文 | 关键词基线，或使用当前模型根据标题与摘要给出相关性判断和原文依据 |
| 找对应代码 | 提取论文中的 GitHub 链接，区分作者自述、文中提及和归属不明；按需查询公共仓库元数据 |
| 保存与整理 | 选择论文下载目录；报告按论文标题整理，重复生成前选择保留或覆盖 |
| 比较与核验 | 2～4 篇已读论文的证据对照；本地论文与仓库的显式参数核验 |
| 运行有限验证 | 内置轻量检索评测；另支持代码运行条件分析与受限Docker样例检查 |
| 接入国内模型 | Qwen、DeepSeek、Kimi 和自定义 OpenAI 兼容服务；独立配置可选 Embedding |

**当前边界：** 在线发现以 arXiv 为来源；不支持任意网站全文爬取、扫描 PDF 的 OCR、图像理解、自动邮件或定时推送。代码核验目前以可定位的显式参数和文本证据为主，不能据某处出现参数就证明其在实际入口生效。外部仓库的任意代码执行尚未开放；内置验证成功也不等于复现了论文结果。

## 快速开始

### 1. 安装

需要 **Python 3.10+、Git**，运行环境为 macOS / Linux（Windows 建议使用 WSL）；推荐使用 Python 3.13 创建虚拟环境。下载本仓库后，在项目根目录执行：

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

如果没有 `python3.13`，可将其替换为已安装的 Python 3.10+ 解释器。文件锁和受限执行使用 POSIX 能力，原生 Windows 尚未适配；WSL 中沿用上述命令。终端不支持 Esc 时，可输入 `q` 或 `退出`。

需要解析文字 PDF 时再安装：

```bash
python -m pip install -e ".[pdf]"
```

`requirements.lock` 是 Python 3.13 开发环境的精确依赖快照；需要使用该快照时，可先安装它，再安装项目：

```bash
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
```

### 2. 启动一次，持续交互

```bash
researchcheck
# 等价入口：python -m researchcheck
```

首次启动按提示选择已有工作现场，或输入 `n` 新建。工作现场就是存放文献、订阅、报告和进度的本地目录；选定后会记住，之后启动继续使用。

首页示意（内容随本地状态变化）：

```text
ResearchCheck · 首页
当前工作现场：你选定的目录
回答模型：离线模式
上次阅读：暂无
论文收件箱：0 篇未读推荐 · 0 篇待确认 · 0 个订阅

1 继续上次阅读    2 查看新论文（本地收件箱）
3 搜索或阅读论文  4 管理订阅  5 设置
```

直接输入需求即可。完成一篇后还可以读下一篇，直到输入 `q`、`退出`，或在支持的终端按 Esc。`首页` / `返回` 回到首页，不删除已有资料。数字只对应当前页面显示的菜单或列表。

### 3. 先跑一个不需要密钥或网络的例子

```bash
python -m researchcheck --state-dir .researchcheck-demo run examples/toy_memory/task.json
python -m researchcheck --state-dir .researchcheck-demo list
```

第一条命令会返回新建任务的 `task_id`、状态和报告路径，实际执行内置检索验证。运行产物在 `.researchcheck-demo/tasks/<task_id>/`。这是原创微型工程示例，用来核查流程、配置差异和指标复算，不是公开论文的复现结果。

## 日常用法

以下内容在 `researchcheck` 启动后的输入框中输入，不是 shell 命令。

### 阅读、追问与找代码

```text
帮我读一下 Attention Is All You Need，重点讲实验设置
它使用了哪些数据集？
查看依据
找代码
保存论文
查看报告
换一篇
```

首次读新论文时需要联网。存在标题歧义时会列出候选；可直接输入 arXiv ID 减少歧义。获取全文后，追问和查看依据复用本地文档。

未开启回答模型时，只进行规则分析和证据查找；要获得自然语言解读，先输入 `设置模型`。模型回答只基于预算内选中的原文片段，程序校验引用 ID 与逐字引文；引文存在不等于解释一定正确。

`找代码` 展示提取到的 GitHub 候选及原文出处，不自动克隆或执行仓库。`/repo-check` 可进一步选择候选并查询公共仓库元数据。没找到链接不能判定未开源，找到公共链接也不能直接判定它是官方实现或具有开源许可证。

`保存论文` 可选原始格式或 PDF、指定目录，成功后附带来源与 SHA256 文件。原始 HTML 会保留 HTML 后缀；已有同名下载文件不会被静默覆盖。

### 检查论文代码能不能跑

在同一个助手里输入：

```text
检查代码能不能跑 https://github.com/xhluca/bm25s
```

或者读完论文后输入 `检查代码能不能跑`，按提示选择论文中的仓库链接。本地目录也支持，包含空格时加引号。

助手先固定源码版本，只读检查依赖、入口和测试，保存带来源的报告；然后选择只看报告、受限试跑、其他入口或调整预算。真实试跑需要本机Docker与受控镜像，可输入 `准备代码运行环境`，或执行 `python -m researchcheck code-env --prepare` 准备。镜像准备会联网下载固定依赖，试跑禁网、不传宿主密钥，在有大小上限的临时空间运行。

目前支持选定Python测试文件、帮助入口及BM25S微型检索适配器，不自动执行仓库安装脚本。缺Docker/依赖/数据时明确记录未执行或失败，不回退宿主执行。样例通过只代表该入口在本次环境下满足输出要求，不证明论文复现。操作、限制和两篇论文的固定案例见 [代码运行检查](docs/code-checks.md)。

### 中文订阅 → 手动更新 → 收件箱 → 阅读

```text
订阅论文：我想关注RAG的方法改进，重点看检索、重排和评测，应用论文可以少一点，不太关注视觉。
```

助手会展示待确认的兴趣草案，例如：

```text
主题：RAG
优先推荐：方法改进、检索、重排、评测
次要推荐：应用案例
降低优先级：视觉方向
严格排除：无
搜索表达：RAG、retrieval augmented generation 等
```

这是交互示意，具体字段以实际提取和你的确认为准。配置了模型时用当前模型整理兴趣；缺密钥或接口失败时使用有限规则，并明确提示。仅输入 `订阅 RAG` 时，会补问方法与评测、应用案例或都关注。保存前可检查搜索词、每次推荐数量和筛选方式；严格排除需另行确认，软偏好不会直接删除论文。

确认后继续输入：

```text
最近一周论文
论文收件箱
查看第1篇摘要
读第1篇，重点讲它的检索与评测
我的订阅
修改订阅 1
```

更新大致经过：

```mermaid
flowchart LR
    A[中文研究兴趣] --> B[确认兴趣与搜索表达]
    B --> C[手动查询 arXiv 标题和摘要]
    C --> D[合并别名命中与去重]
    D --> E{筛选方式}
    E --> F[关键词基线]
    E --> G[模型判断与逐字摘要依据]
    F --> H[本地收件箱]
    G --> H
    H --> I[选中编号后阅读全文]
```

默认查询最近 7 天首次发表的论文，单次更新候选预算默认 60 篇，每个订阅默认最多新增 5 篇推荐。缩写与全称分路查找，结果按论文身份合并。关键词模式按匹配排序；模型模式依据标题与摘要判断主题相关性、方法 / 应用等类别和偏好，未评估或不确定的项目进入待确认。

推荐依据是**主题相关性与个人偏好**，不是学术质量认证；摘要筛选也不等于阅读全文。近 N 天查询不保证穷尽所有相关论文或覆盖旧论文的新版本。来源失败、没有新论文和模型筛选未完成会分别呈现。

收件箱是 SQLite 保存的本地待阅读列表，**不是真实邮箱**。查看列表不联网；只有手动更新才查新论文，选中阅读全文后才进入阅读流程。没有自动调度、邮件发送或其他外部推送。

### 文献库与比较

| 输入 | 用途 |
| --- | --- |
| `文献库` / `/library` | 查看已读文献并按编号选择 |
| `继续阅读` | 继续上次选中的论文 |
| `比较论文` / `/compare` | 选择 2～4 篇，围绕同一问题生成证据对照 |
| `查看依据` / `/evidence` | 查找带章节、页码或代码行号的原文片段 |
| `查看状态` / `/status` | 查看当前论文、模型、预算、检索与偏好 |
| `帮助` / `/help` | 查看全部交互操作 |

重启只恢复当前论文引用、最近问题和偏好，不自动重新下载或调用模型，也不把所有聊天历史无限追加给模型。

## 配置模型

### 推荐：在助手里设置

输入 `设置模型`，选择服务，再隐藏输入 API Key。默认采用项目预设；如需更换模型系列，选择“更多设置”，手动填写服务商提供的模型 ID、地址和预算。

| 服务 | 项目预设模型 | 预设 Base URL | 可读取的环境变量 |
| --- | --- | --- | --- |
| Qwen | `qwen-plus` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` |
| DeepSeek | `deepseek-flash` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| Kimi | `kimi-k3.1-pro` | `https://api.moonshot.cn/v1` | `MOONSHOT_API_KEY` |
| 自定义兼容服务 | 自行填写 | 自行填写 HTTPS 地址 | `RESEARCHCHECK_API_KEY` |

这些是代码中的预设值，不表示自动发现当前最新模型，也不保证每个账号或地域都可调用。模型名称、地域和地址以服务商控制台为准；兼容服务需要支持 Chat Completions 和 JSON 输出模式。请求参数与已核查来源见 [模型接入说明](docs/models.md)。

Key 只在当前进程内使用，或从环境变量读取，不写入普通配置文件。模型、地址和预算会保存在工作现场的 `model-settings.json`。设置本身不发请求；输入 `测试连接` 才会实际调用一次 API 并可能计费。

### 可选：环境变量

[.env.example](.env.example) 列出支持的变量，所有密钥示例均为空。**程序不会自动加载 `.env`**。如果想在 macOS / Linux 当前终端设置 Qwen Key，可以使用隐藏输入，避免把值直接写进命令历史：

```bash
# 在 bash 中执行；read -s 隐藏输入
bash
read -r -s -p "Qwen API Key: " DASHSCOPE_API_KEY
export DASHSCOPE_API_KEY
python -m researchcheck
```

进入助手后仍需在 `设置模型` 中选择 Qwen；选择服务不会仅因环境变量存在而自动完成。退出该 bash 后变量不再保留。其他服务替换为对应环境变量即可；也可直接使用助手的隐藏输入，步骤更少。

默认每进程最多 20 次聊天模型调用，每次最多输出 2048 Token；意图理解、兴趣提取、摘要筛选、回答和连接测试都可能占用预算，失败请求也计数。可选单价用于估算费用，真实账单仍以服务商为准；本地预算不是服务端扣费硬限制。

### 可选：向量检索

默认是**关键词检索**，不调用 Embedding API。输入 `/retrieval` 可开启关键词与向量混合检索：Qwen 预设为 `text-embedding-v4`，也支持自定义兼容接口。回答模型与 Embedding 分开配置，选择 DeepSeek 或 Kimi 不会自动开启向量服务。

向量服务有独立调用预算，费用不计入聊天金额估算。缺 Key、失败或预算不足会提示并降级到关键词检索。向量缓存按文本、模型、端点、维度和版本保存；复用已有回答与命中向量缓存分别记录。输入 `/offline` 可关闭聊天和向量调用；在线找论文仍然需要网络。

## 数据与报告

显式固定工作现场：

```bash
python -m researchcheck --set-workspace ~/.local/share/researchcheck
researchcheck
```

临时测试，保持日常设置不变：

```bash
python -m researchcheck --state-dir .researchcheck-test
```

下面是典型目录结构，部分文件在相应功能首次使用后才会出现：

```text
工作现场/
├── researchcheck.sqlite          # 任务、证据、订阅与论文收件箱
├── langgraph.sqlite              # 核验 / 问答执行检查点
├── workspace-session.json        # 当前论文、最近问题与阅读偏好
├── model-settings.json           # 公共模型参数，不含 Key
├── cache/                       # 解析、检索与筛选缓存
├── discovery/                   # 已获取的论文资料
├── tasks/<task_id>/              # 内部任务历史、日志与原始产物
└── reports/论文标题/              # 交互界面整理出的可读报告
    ├── answer.md                 # 本次问题的模型回答；可能标记无有效回答
    ├── report.md                 # 资料版本、条件核验、证据与运行状态
    └── ...                      # 配套 JSON 与来源清单
```

输入 `阅读偏好` 可设置论文保存目录、回答语言、阅读深度和报告目录；输入 `设置报告目录` 可直接修改报告根目录。更改目录不自动搬迁旧资料。重复生成同篇论文前会列出现有文件，让你保留、全部更新或选择更新项；默认保留并停止本次生成，内部任务历史继续保留。

脚本命令的原始报告仍在 `tasks/<task_id>/`；按标题整理是交互层提供的展示功能。数据中可能包含私人研究问题、论文全文和本机路径，不应直接作为公开示例上传。

## 本地论文、仓库与脚本调用

本地文档通过 JSON 任务指定，支持 Markdown、HTML 和可提取文字的 PDF。复制 [示例任务](examples/toy_memory/task.json)，修改 `question`、`paper`、`repo`、`checks` 等字段；相对路径以 JSON 所在目录为基准。

| 模式 | 行为 |
| --- | --- |
| `paper` | 只分析论文，无需仓库 |
| `audit` | 收集论文与本地仓库证据，生成显式条件对照 |
| `full` | 在核验基础上运行已支持的轻量验证场景 |

命令示例：

```bash
python -m researchcheck read "Attention Is All You Need" --search-only
python -m researchcheck read "1706.03762" --question "提取实验条件"
python -m researchcheck read "1706.03762" --save-dir ./papers --save-format pdf
python -m researchcheck run examples/toy_memory/task.json
python -m researchcheck list

# 将 TASK_ID 替换为 list 返回的真实任务 ID
python -m researchcheck show TASK_ID
python -m researchcheck graph TASK_ID
python -m researchcheck resume TASK_ID
python -m researchcheck links TASK_ID
python -m researchcheck download TASK_ID --directory ./papers --format original
python -m researchcheck --help
```

`read` / `inbox-read` 脚本命令默认走离线分析，不会自动套用交互模型问答；需要模型阅读时优先使用持续交互入口。高级 JSON 的 `provider=api` 是独立的条件候选提取接口，需显式设置模型、价格与预算，见 [架构说明](docs/architecture.md) 和环境变量示例。

## 实现方式

中文关键词检索使用本地 Jieba 搜索模式，并在问题侧过滤少量提问套话和语气词；论文与问题采用兼容分词，保留代码参数、数字和否定词。分词不调用模型 API、不需要 GPU，首次使用会加载词典。分词不是自动翻译，中文查询英文论文仍依赖有限主题扩展或可选 Embedding。规则及边界见 [检索设计](docs/retrieval-design.md)。

```mermaid
flowchart TB
    UI[中文持续交互 / CLI] --> T[任务与版本身份]
    T --> W[LangGraph 核验图]
    W --> P[论文解析与项目链接]
    P --> A[证据检索与条件对照]
    A --> V[按需运行内置验证]
    V --> R[完整报告]
    A --> Q[LangGraph 引用问答图]
    Q --> C[调用模型 → 引用校验 → 问答报告]
    T <--> DB[(SQLite 与本地产物)]
    W <--> CP[(SQLite Checkpointer)]
    Q <--> CP
```

当前是一个协调入口加分工明确的工具和子流程，使用真实 `StateGraph`，没有为了展示而堆叠多 Agent。LangGraph 用来显式组织状态、分支和恢复；解析、参数校验、哈希、预算和指标复算由 Python 完成。

核验图和问答图持久化节点进度；订阅使用独立获取、筛选、提交图，付费筛选另有按输入身份保存的派发收据。图检查点不直接存放密钥和全文。已确认的模型响应可复用；派发后结果不明时禁止自动重发，需用户明确重试。缓存失效依据来源、仓库内容 / commit、模型、配置和相关实现版本；它不是永久可信的模型记忆。

主要模块见 [架构](docs/architecture.md)、[LangGraph 与恢复语义](docs/langgraph-migration.md)、[检索设计](docs/retrieval-design.md)、[主题筛选](docs/subscription-intelligence.md)。

## 测试与验证边界

```bash
python -m unittest discover -s tests -q
python -m pip check
python scripts/check_publication.py
```

测试覆盖真实本地解析、SQLite、LangGraph、引用定位、预算、恢复、报告覆盖，以及模拟 HTTP 下的模型 / Embedding 接口和错误反馈。固定工程评测集位于 `evals/`，开发集与测试集分开并固定哈希；它们是人工构造的工程案例。

| 类别 | 如何理解 |
| --- | --- |
| 本地工程验证 | 测试和内置任务可直接运行，产物由程序生成 |
| 网络功能 | arXiv 查询与全文获取曾进行真实联调；当前可用性受网络和上游限制 |
| 模型接口 | 有模拟 HTTP 测试；运行时需自己的 Key，未建立真实模型质量基准 |
| 检索与推荐收益 | 真实 Embedding 效果、推荐 Precision@K、公平 Agent 基线与性能提升尚未完成 |
| 论文复现 | 尚未交付公开真实项目的端到端复现结论 |

测试通过不能证明科研答案一定正确、推荐论文质量高或任意仓库可复现。验证范围和可复现命令见 [验证记录](docs/verification.md)、[评测协议](docs/evaluation.md)。

## 常见问题

- **全文没获取到怎么办？** 换完整英文标题或 arXiv ID；检查网络。仅有摘要不会冒充已阅读全文，扫描页与无法可靠提取的内容会保留解析限制。
- **为什么没有 `answer.md`？** 未开启模型，或问答在调用 / 写入阶段失败时，可能只有完整核验报告。已有 `answer.md` 也可能明确标记没有有效回答；查看终端与报告的限制提示。
- **为什么有“待确认”？** 模型未评估、失败或依据不足时保留未知，不当成已推荐或已排除。
- **401 / 404 怎么处理？** 在 `设置模型` 的更多设置中核对 Key 地域、权限、模型 ID 和 Base URL；连接测试会实际调用服务。
- **是否自动安装 / 执行论文仓库？** 获取原文和链接时不会执行。使用“检查代码能不能跑”并选择试跑后，在受限Docker中执行明确计划；不自动执行仓库安装脚本，也不回退到宿主机运行。
- **能否放到公开 GitHub？** 只发布源码、文档和原创微型示例。工作现场、Key、全文下载和私人报告保持本地；具体步骤见 [发布指南](docs/publishing.md)。

## 许可证

本项目原创代码采用 [MIT License](LICENSE)。论文全文、外部数据和服务返回内容不自动适用本项目许可证。
