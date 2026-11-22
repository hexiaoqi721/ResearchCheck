# 国内模型接入

交互入口输入 `设置模型` 或 `/model`：常用服务只选择编号并隐藏输入密钥，默认模型与地址直接采用下表预设；“更多设置”才展开模型、地址与预算。自定义服务仍需填写模型和地址。配置不自动测试连接，详见 [中文交互与现场](chinese-interaction.md)。

核查日期：2026-11-18。只接文本 Chat Completions，不依赖服务商 SDK、训练或本地GPU。以下为官方文档核查的配置起点，不保证每个账号/地域都可访问；模型和base URL允许在菜单里覆盖。

| 服务 | 默认模型 | Base URL | 密钥环境变量 |
|---|---|---|---|
| Qwen | qwen-plus | https://dashscope.aliyuncs.com/compatible-mode/v1 | DASHSCOPE_API_KEY |
| DeepSeek | deepseek-flash | https://api.deepseek.com | DEEPSEEK_API_KEY |
| Kimi | kimi-k3.1-pro | https://api.moonshot.cn/v1 | MOONSHOT_API_KEY |
| 自定义 | 用户填写 | 用户填写HTTPS兼容地址 | RESEARCHCHECK_API_KEY |

阿里云文档保留上述旧地址可用，同时建议使用业务空间专属域名，密钥地域必须匹配。菜单可填 `https://你的WorkspaceId.cn-beijing.maas.aliyuncs.com/compatible-mode/v1` 等控制台实际地址。[官方兼容说明](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)

DeepSeek 当前官方首次调用示例使用 `deepseek-flash`，因此没有沿用旧的 `deepseek-chat` 默认值；本项目使用非思考模式以控制交互延迟。[官方调用说明](https://api-docs.deepseek.com/)

Kimi 当前官方模型列表及快速开始使用 `kimi-k3.1-pro`，没有沿用已下线的 `moonshot-v1` 模型。请求使用 `reasoning_effort=low`；更换其他模型时需确认该参数受支持。[官方快速开始](https://platform.kimi.com/docs/get-api-key)、[官方模型列表](https://platform.kimi.com/docs/models)

公共请求字段为 model/messages/max_tokens/response_format=json_object/stream=false；Qwen增加enable_thinking=false，DeepSeek增加thinking.type=disabled，Kimi使用上述推理参数。自定义服务只发送公共字段，需支持JSON模式。请求拒绝重定向，避免密钥被转发到其他服务；错误只展示HTTP状态和可操作建议，不打印可能含密钥的上游错误体。

配置文件只写经白名单校验的公共参数，权限0600。Key隐藏输入仅保留内存，也可由各自环境变量读取。退出进程后重新输入或使用环境变量。没有引入明文Key文件或自动读取仓库.env。模型请求体不包含宿主环境变量。

论文问答是独立QA阶段：原始解析/常量核验保持确定性，QA模型解释不改写核验状态、不执行模型建议命令、不证明论文复现。回答必须有可匹配的证据ID与逐字引用；未通过的回答被移除。实际语义支持仍需进一步人工或独立核验，不能用“引用存在”代替“解释正确”。

每个问答记录请求/返回模型、调用时间、prompt版本、请求hash、usage、价格配置估算与未知的实际账单。会话预算在发送前预留，失败、/test和可选的模糊意图识别占用次数，切换服务不重置；金额按相同币种累计，不隐式换汇。没有填写价格时费用未知，不能声称免费或零成本。仅在当前进程限制会话预算，远端计费差异和进程重启不构成服务端扣费硬限制。

自动验证采用模拟HTTP响应和真实本地状态/解析/报告链路，检查三家参数、凭证隔离、错误处理、预算和引用。发布检查不调用用户的真实Key；这些测试不提供真实模型质量或当前服务可用性结论。旧的合成holdout不用于调优此次问答功能。
