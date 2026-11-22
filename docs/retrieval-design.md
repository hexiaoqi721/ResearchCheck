# 双语混合检索与定位评测

本轮首先解决中文研究问题对英文论文的证据召回。运行时采用一个协调器与确定性工具，不因加入向量检索而自动增加多个模型角色。开发中的并行实现/审查与产品运行时的多Agent架构是不同事情。

## 运行设计

`retrieval.retrieve` 先限定论文、路径、版本或章节范围，再对问题中的主题做有限的中英关键词扩展，使用现有BM25式关键词索引召回。仅当主题词面覆盖出现缺口时在有限轮次内补检索；词面命中不是字段已得到科学确认。默认没有Embedding请求，没有相关命中就保持未知，不插入整篇无关锚点。

开启独立Embedding配置后，对预算允许的文本块和原问题调用现成Embedding API，余弦排序与关键词排序通过RRF融合。文档、查询向量按文本哈希、服务地址、模型和维度/检索版本缓存。邻近扩展只发生在同来源、同版本、同章节/页的连续文本块，并保留准确原文与位置。最终仍受上下文字符预算限制。

Embedding与回答模型是独立能力。选择DeepSeek/Kimi作为回答模型并不自动获得其Embedding接口；可另选Qwen或自定义兼容服务。批量大小、输入字符、调用次数和超时均受限；接口失败明确降级到关键词检索，在trace记录失败与未知费用，不用人工构造向量冒充真实模型结果。模型别名可能在服务端升级，因此记录调用时间、返回模型信息，不能承诺远端版本严格冻结。

这些是已实现的机制，不是已证明的通用收益。完整语义核验、可学习重排和真实领域论文评测仍未完成。具体Embedding接口支持和参数应以当前官方文档为准；本轮没有真实Key时只验证请求协议与错误路径。

接口核查参考[阿里云官方 OpenAI 兼容 Embedding 文档](https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai/)。预设使用text-embedding-v4，维度1024，批量至多10条；业务空间地址可通过菜单修改。实际服务可用性、模型别名变化和账单金额仍以账号与服务商为准。

## 新增固定工程集

新增 `evals/retrieval/dev.json` 与 `test.json`，各6例；每组5个有gold的定位问题和1个没有标注支持证据的问题。文档是本项目原创的微型英文研究笔记，问题以中文为主并包含英文对照。不存在自然论文或自然故障样本，不能用这些结果概括真实科研检索质量。

输入文档/问题与gold行区间分开存储，运行时的materialize接口只接input。scorer在检索之后用文档路径、文件SHA256、坐标体系与完整行区间覆盖判命中，不依赖chunk ID；即使扩展后ID变化，正确源区间也可计分。位置字面完整性另验证片段内容是否等于源文件对应行。

fixture哈希先写入 `manifest.json` 再执行任何split。dev可用于开发；test仅在实现冻结后运行一次，不允许根据其结果调参数或修改fixture。若后续需要根据test调试，应重新建立独立holdout和版本。旧的 `evals/test/cases.json` 不用于此次检索调优。

协议固定：两侧 `top_k=4`、上下文700字符、关闭邻近扩展。比较原始问题的关键词召回和有限多语扩展的关键词召回。可通过显式 `--hybrid` 加入已配置的真实Embedding服务；没有配置/Key时输出 `not_run`，发生回退时只将实际 `mode=hybrid` 的案例计入hybrid指标并标记整体未完成。没有使用模拟Embedding形成效果数字。真实hybrid arm的缓存是本次评测独立目录，不覆盖用户配置。

```bash
python3 -m researchcheck.retrieval_benchmark --split dev --output .researchcheck/retrieval-eval/dev.json
# 实现冻结后再执行独立测试，不据此调参
python3 -m researchcheck.retrieval_benchmark --split test --output .researchcheck/retrieval-eval/test.json
# 仅显式需要真实Embedding时增加 --hybrid，会实际调用服务并可能计费
```

评测拒绝覆盖已有输出，逐例原文、证据和trace保存在同名 `*-artifacts` 目录。输出记录fixture/manifest/实现源码哈希、时间、模式、缓存和API响应usage。API已派发而未有可信账单时费用保持未知；零调用的离线arm费用为0。

## 指标与边界

- gold source recall：命中的独立gold行区间数除以所有gold行区间数；无证据案例不充当正确阴性。
- MRR：每个有gold问题首次命中的倒数排名，再按有gold问题平均。未命中为0。
- returned source precision：覆盖任一gold完整区间的返回块数除以实际返回块数；没有任何返回块时为未知，不声称100%。这是来源覆盖率，不是解释的语义支持率。
- 无证据问题返回上下文比例：单列，避免只报告有答案任务的成功情况。
- 定位字面正确率：原文行切片和文件哈希是否一致，独立于相关性。
- 上下文字符、耗时、派发API次数与实际响应usage：同时保存，单次本地耗时不证明加速。

词典扩展对这些合成双语样例有先验优势，向量索引也可能受文档数量/字符预算截断。工程集只用于证明定位与预算机制能运行；真实论文的召回、语义支持和成本收益需要另行冻结具有代表性的任务，并固定模型、资料和预算做公平比较。
