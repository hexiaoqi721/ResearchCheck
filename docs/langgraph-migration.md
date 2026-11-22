# LangGraph迁移说明

本轮实际安装并使用 LangGraph 1.2.22、langgraph-checkpoint-sqlite 3.1.3；均要求 Python≥3.10。本机已有Python 3.13，因此创建项目内`.venv`，没有修改系统Python。直接依赖固定于pyproject，完整安装快照见requirements.lock。

## 为什么选LangGraph

ResearchCheck有明确的证据采集、确定性检查、可选验证和模型解释步骤，同时需要持久化中间状态、失败恢复与清晰的分支。LangGraph允许在同一图里组合确定性节点和模型节点，并提供checkpointer；这与本项目的需求匹配。[官方概述](https://docs.langchain.com/oss/python/langgraph/overview)

因此本次使用StateGraph直接定义流程，保留原来的模型适配器和预算工具，没有同时叠加多个Agent框架。框架负责节点调度与恢复，工具负责来源、参数、指标、文件和资源边界。它不会因为使用框架就自动获得科研判断能力，也没有新增无边界的shell或模型自主工具路由。

## 真正迁移的两条执行图

```mermaid
flowchart LR
    S([START]) --> I[ingest]
    I --> L[paper_links]
    L --> A[audit]
    A -->|full| V[verify]
    A -->|paper/audit| R[report]
    V --> R
    R --> F[finish]
    F --> E([END])
```

```mermaid
flowchart LR
    S([START]) --> R[retrieve_evidence]
    R --> M[call_model]
    M --> C[validate_citations]
    C --> W[write_answer]
    W --> E([END])
```

图构建分别位于workflow.py和llm.py；graph_runtime.py编译图并使用官方SqliteSaver执行。命令入口实际调用这些图，没有保留一条自动回退旧自建执行器的路径。在线元数据检索、候选选择、下载以及多论文外层循环仍为已有工具调用；不是所有菜单都伪装成模型自主Agent。

## 状态与持久化

- `researchcheck.sqlite`：原应用任务、证据、中间产物和费用事件；保持原格式。
- `langgraph.sqlite`：官方LangGraph节点检查点，使用独立连接；线程ID含flow/task/输入代次。
- `graphs/workflow.mmd`、`graphs/qa.mmd`：由实际编译图本地导出的Mermaid结构，无需联网渲染。
- `graph_workflow`、`graph_qa`应用stage：当前线程ID、框架版本、待执行节点及状态字段列表，方便CLI查看。

图state只包含任务ID、阶段和简单控制字段。原文、证据、模型响应放在应用存储，通过节点闭包访问；密钥和ModelSession不进入checkpointer。SqliteSaver使用禁止pickle回退的显式安全序列化白名单。图执行关闭外部LangSmith tracing，不要求LangSmith账号或托管服务。依赖包含LangChain生态基础包，但本项目的编排框架是LangGraph。

## 恢复与副作用

LangGraph有待执行节点时使用`invoke(None, config)`恢复；直接重新提交输入会从入口开始新的工作，因此代码区分首次调用、待完成恢复和已完成缓存。[官方检查点说明](https://docs.langchain.com/oss/python/langgraph/checkpointers)

恢复入口始终校验论文、仓库、验证数据和现有产物，不能因图跳过ingest就信任旧数据。模型响应确认后先保存收据，引用校验或写报告失败可复用；派发后结果未知时拒绝自动重发。Embedding的未完成付费尝试也需要明确确认，不能假定LangGraph能提供远端API的exactly-once保证。

旧阶段有完整产物时节点可以引用旧产物，首次经过新图才建立LangGraph检查点；不伪造旧任务的图历史。修改验证配置保留审计，只使验证/报告失效；修改问题等输入还会清除QA和证据派生阶段，保留费用事件。完成后的图遇到新增QA或检索结果时，以新报告代次执行，节点复用已验证的中间产物。

会话预算仍以当前进程为范围；持久化派发账本另外阻止同任务恢复时重复模型请求。跨所有新任务/重启的账户预算不是服务端扣费硬上限。外部仓库Docker执行依然禁用，迁移框架不放宽原执行边界。

## 使用

```bash
source .venv/bin/activate
python -m researchcheck
python -m researchcheck run examples/toy_memory/task.json
python -m researchcheck graph TASK_ID
python -m researchcheck resume TASK_ID
python -m unittest discover -s tests -q
```

原有`/model`、`/retrieval`、`/evidence`、`/links`、`/download`、`/ask`与`/compare`保留；新增`/graph`查看当前线程状态，`/resume`恢复当前论文任务。迁移的测试记录见verification.md，真实模型效果和公开论文复现仍与工程迁移验证分开。

LangGraph及SQLite检查点组件使用MIT许可证，安装后各依赖保留其自身许可证；本项目未复制其内部源码，参考了上述官方API文档。
