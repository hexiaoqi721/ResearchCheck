# 论文代码能否运行：分析与受限试跑

这个功能检查“某个仓库版本的某个入口，能否在记录的环境和预算下运行并满足输出要求”。通过帮助入口或单元测试，不等于论文实验复现成功。

## 一个交互入口

激活虚拟环境后启动 `researchcheck`。输入：

```text
检查代码能不能跑 https://github.com/xhluca/bm25s
```

也支持本地目录，包含空格时加引号：

```text
检查代码能不能跑 "./paper-code"
```

读过论文后，输入 `检查代码能不能跑`，在来源提示中回车，可从论文已提取的GitHub候选中选一个。候选的作者归属仍显示为自述、文中提及或不明确，不会因选择它就自动断言是官方实现。

检查完成后展示源码版本、依赖和运行入口的出处、可执行计划及预算：

```text
当前计划：BM25S 小型 CPU 检索样例
最长120秒 · 内存2048MiB · CPU1核
可写工作区128MiB＋临时目录32MiB

1 开始受限试跑    2 只保留检查报告（回车）
3 选择其他入口    4 调整资源限制
```

默认只保存静态报告。选择开始后才执行，环境不足会保存 `blocked`，不会回退到宿主机运行。可以继续原来的中文阅读或订阅操作。

输入 `代码检查记录` 查看最近10个检查，按编号继续，不重新下载源码。之前失败或中断的入口会明确显示“重试此入口（保留历史）”；用户选择后建立新尝试，原日志保留。

## 环境准备

静态检查只需现有Python依赖。真实试跑还需本机安装并启动 [Docker Desktop](https://docs.docker.com/desktop/setup/install/)。只支持本机Unix socket的Linux容器上下文及cgroup v2资源限制。

Mac上的试跑实际发生在本机Docker的Linux环境中，固定镜像使用Python 3.11；通过不代表原生macOS或README列出的其他Python版本已经通过。

在助手输入：

```text
准备代码运行环境
```

等价脚本命令：

```bash
python -m researchcheck code-env
python -m researchcheck code-env --prepare
```

第二条显式准备固定镜像，会联网下载Python基础镜像和固定CPU依赖（NumPy、SciPy、pytest、Jinja2、tqdm、Pydantic）。它不使用论文仓库的Dockerfile，不执行仓库setup.py，不安装到ResearchCheck虚拟环境。基础镜像使用 [Docker官方的AWS ECR Public发布](https://gallery.ecr.aws/docker/library/python)，用于避开部分网络中的Docker Hub认证超时。镜像准备与试跑是两种预算范围：镜像下载/构建会占Docker自身磁盘，不能用试跑的128MiB临时空间限制来代表镜像大小。

试跑时记录实际镜像ID和依赖版本。镜像标签不代表远端基础镜像永远不变；同名镜像重建后的身份变化会影响运行复用。

第一版不自动安装仓库提出的任意依赖。若固定镜像不能满足某个入口，会报告缺依赖或不兼容，不在宿主机执行安装命令。需要GPU、付费API或大数据的入口不保证可运行。

## 三类试跑计划

| 计划 | 依据与验收 | 不能证明什么 |
| --- | --- | --- |
| 启动帮助 | README命令或Python主入口；检查正常退出和非空输出 | 某些入口忽略--help；不能证明完整应用运行 |
| 仓库测试 | 选定test文件；检查退出码和至少一个通过测试的pytest输出 | 依赖作者自己的断言，不是独立科研正确性验证 |
| BM25S适配器 | 按README接口建立索引并检索；检查自建3条语料的结果结构、有限分数及预设首条结果 | 不是BEIR评测，不验证论文性能或速度 |

测试入口最多列出前3个文件，帮助入口最多列出前3个；不是覆盖仓库的全部测试。配置、脚本和命令均来自受限计划，不接受任意shell字符串。系统不会因为README写了命令就自动执行。

## 获取与静态分析范围

- GitHub来源先确定完整commit，再获取文件树。小仓库优先使用有界压缩包，大仓库只下载筛选后的文件；校验Git blob身份，避免把响应正文当成锁定版本源码。
- 单个文本文件最多1MiB，快照最多400文件/16MiB；大数据、二进制、隐藏配置、链接和子模块等会省略并记录。它不是完整克隆。
- 本地仓库复制独立快照，不改原目录；保留实际复制内容的哈希，Git commit不能代替未提交内容的身份。
- 只读解析Python语法、依赖声明、README命令及GPU/API相关提及，不导入仓库或执行安装逻辑。
- “提及GPU”不等于每个入口都需要GPU；依赖列表也可能包含测试或可选组件。语法按当前ResearchCheck解释器检查，不替代目标环境兼容性验证。
- 快照含小型 `.prompt` 等模板。缺少其他被省略资料时，报告具体入口的缺输入问题，不断言原仓库没有该文件。

## 执行与结果

受控容器禁网、不传入宿主模型/云凭证，不挂载个人目录或Docker管理socket。源码和可信runner只读挂载；运行副本和输出位于有大小上限的tmpfs，临时目录另限32MiB，共享内存另限16MiB。限制CPU、内存、进程数、时间和日志。运行结束强制清理对应容器；若清理没有确认，会记录警告。容器隔离不是绝对安全保证。

可信runner在接触仓库代码前，读取容器内实际用户、权限、挂载、网络接口和cgroup限制进行自检；未确认只读、禁网、内存/CPU/进程/可写空间上限时，记录 `blocked` 并拒绝启动仓库入口。不是仅根据Docker命令中出现限制参数就声称隔离通过。

不提供可写宿主输出挂载：可信runner捕获子进程日志，只导出计划明确允许的少量输出，以大小、类型和结构检查后保存。当前日志最多64KiB，文件输出最多128KiB，协议总输出另受上限约束。大结果应另做适配，不自动放宽限制。

结果分别保存：

```text
command_succeeded       命令是否正常完成
output_validated        是否满足当前计划的输出要求
paper_reproduction_status = not_verified
```

失败区分缺依赖、缺输入、GPU/API要求、网络限制、超时、日志/存储超限和输出不完整。判断范围只是当前入口与环境。

完成运行只有在输入、计划、镜像、runner版本及产物哈希匹配时才复用。失败或中断不自动重跑，需 `--retry` 明确建立新尝试，保留旧记录。源码快照或计划被改写会拒绝执行。

## 脚本调用与保存位置

```bash
python -m researchcheck code-check https://github.com/xhluca/bm25s
# 上一条返回独立的代码检查编号 CHECK_ID，不是论文任务编号
python -m researchcheck code-run CHECK_ID --plan 1
python -m researchcheck code-report CHECK_ID
python -m researchcheck code-run CHECK_ID --plan 1 --timeout 180 --memory 2048 --retry
```

在命令前使用 `--state-dir .researchcheck-code-smoke` 可固定本轮测试现场。GitHub来源可通过 `code-check URL --ref 完整commit` 指定版本；本地来源请先自行选择目标版本。

记录位于 `工作现场/code-checks/检查编号/`：`check.json`、`report.md`、独立源码快照与各次运行目录。数据库增加 `code_checks` 表，不混入已读论文列表。关联论文时保存其任务编号。

代码检查的获取/分析采用LangGraph，记录持久化到SQLite和文件；不是逐节点Checkpointer恢复。试跑有独立派发状态和产物复用；不承诺进程中断后从任意代码行继续。

## 两篇公开论文的验证

固定案例：

| 论文 | 仓库 | 固定commit | 选择范围 |
| --- | --- | --- | --- |
| [BM25S](https://arxiv.org/abs/2407.03618) | [xhluca/bm25s](https://github.com/xhluca/bm25s) | `b335013d0172e8c2aabd1399d60146cc51768458` | 自建微型语料的索引/检索接口 |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172) | [nelson-liu/lost-in-the-middle](https://github.com/nelson-liu/lost-in-the-middle) | `29b8a6d042ce29abccee3db1a73171a107d7e6af` | 作者的提示模板测试 |

```bash
# 真实下载并静态检查，不执行代码
python scripts/validate_paper_code.py
# Docker和镜像准备好后执行，复用已下载版本
python scripts/validate_paper_code.py --reuse --execute
# 先前运行失败或中断后，明确重试
python scripts/validate_paper_code.py --reuse --execute --retry
```

缺Docker时第二条返回 `blocked` 和非零退出码，而不是 `passed`。运行记录位于选定工作现场的 `paper-code-validation.json`。具体实际验证状态见 [验证记录](verification.md)，不能把模拟Docker协议测试当成真实容器通过。

这两个仓库的README分别提供论文关联、使用接口和测试说明。本项目仅下载原始源码到私人工作现场进行分析，不把其源码并入ResearchCheck发行；各自的许可证保留在下载快照中。适配器的小语料和检查逻辑由ResearchCheck编写，不移植上游效果数字。

## 自动测试

```bash
python -m unittest discover -s tests -p 'test_code_*.py' -v
# 只有Docker与受控镜像就绪时，显式启用真实容器测试
RESEARCHCHECK_TEST_DOCKER=1 python -m unittest discover -s tests -p test_code_runtime.py -v
```

普通测试中的Docker响应为模拟，源码/SQLite/LangGraph/输出校验是真实本地逻辑。worker单元测试只执行项目原创的可信测试脚本，不在宿主运行下载的论文代码。真实容器测试另验证只读根文件系统、网络接口、可写空间和内存限制等边界。
