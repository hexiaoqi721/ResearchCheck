# 公开发布到 GitHub

只发布源码、文档和原创示例；工作现场与私人导出文件保留在本地。以下命令供仓库拥有者执行，不会由应用自动发布。

## 本次检查结论与范围

2026-11-22 检查时项目尚未初始化 Git，因此没有可检查的本地提交历史或远端发布记录。本次检查当前目录中的待发布文件，并对现有本地工作现场补充扫描常见凭证格式；没有读取 shell 历史、系统钥匙串或工作目录以外的个人资料。

已修复：

- 原先忽略规则仅覆盖 `.researchcheck/`，遗漏测试工作现场；现覆盖 `.researchcheck*/`，包括 `.researchcheck-manual-test/`，不删除原数据。
- 清理 README 与操作文档中的个人电脑目录，删除公开文档中指向私人运行产物的失效链接。
- 论文、报告示例导出目录、环境文件、SQLite、私钥文件及本机 Agent 配置纳入忽略规则；公共空白配置 `.env.example` 继续发布。
- 合并旧模型配置向导到当前向导，避免两个入口的密钥复用和端点确认行为不一致。

未发现待发布源码中的真实 API Key、个人手机号或私人邮箱。命中的测试凭证均为人工样例；测试仍验证隐藏输入、凭证隔离和错误处理。现有 617 个本地运行文件的常见 Key / 私钥格式扫描也未发现命中，但这些运行文件仍全部作为私人数据保留，不随源码发布。

这是一次有限范围检查，不保证任意格式秘密均能被识别；也不能判断其他副本或远端曾否公开。Git 忽略规则只影响正常的 Git 加入操作，不会保护手动压缩上传、强制加入的文件或既有提交历史。

## 发布前复查

在激活虚拟环境后执行：

```bash
python scripts/check_publication.py
python -m unittest discover -s tests -q
```

检查脚本只打印文件位置、行号和风险类型，不打印匹配到的密钥文本。未初始化 Git 时用临时 Git 目录计算忽略规则，不会在项目中创建 `.git`；已初始化后也会检查被追踪但现在被忽略的文件。它检查常见 Key、凭证字面值、私钥、用户目录、邮箱和手机号模式，二进制或过大文件要求人工复核；不扫描 Git 历史。

若使用自定义下载 / 报告 / 工作现场目录，先把仓库内的这些目录加到 `.gitignore`。例如将产物放在仓库外，或沿用已忽略的 `.researchcheck*/`、`papers/`、`research-reports/`。不要把整个项目文件夹压缩上传。

## 首次公开上传

### 1. 创建空仓库

登录 GitHub，新建名为 `researchcheck` 的仓库，选择 **Public**。不要在网页创建 README、License 或 `.gitignore`，本地已有这些文件，避免产生不同的初始提交。[GitHub 官方上传说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)

### 2. 初始化并设置公开提交身份

在项目根目录执行（已有 `.git` 时跳过 `git init`）：

```bash
git init -b main
git config user.name "YOUR_PUBLIC_NAME"
git config user.email "YOUR_GITHUB_NOREPLY_EMAIL"
```

将两个占位值替换为愿意公开的名字和 GitHub Settings → Emails 中显示的 **noreply 邮箱**。提交作者邮箱会随 commit 公开，即使源码里没有邮箱；这里设置仅对当前仓库生效。[GitHub 官方邮箱说明](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address)

### 3. 仅加入源码，检查实际暂存内容

```bash
git add .gitignore .env.example README.md LICENSE pyproject.toml requirements.lock researchcheck tests examples evals docs scripts
git diff --cached --name-only
python scripts/check_publication.py --staged
```

`--staged` 检查下一次 commit 实际使用的暂存字节，防止“工作文件已删掉 Key，但暂存区还是旧内容”。正常结果是没有私人运行目录，检查输出 `需人工处理 0 项`，退出码为 0。若不为 0，先修正文件、重新 `git add`，再检查。

### 4. 提交与推送

```bash
git commit -m "Initial public release of ResearchCheck"
git remote add origin https://github.com/YOUR_USERNAME/researchcheck.git
git push -u origin main
```

替换 `YOUR_USERNAME`，使用你在 GitHub 创建的仓库地址。GitHub 登录与模型 API Key 是两套凭证，认证按 GitHub 的浏览器 / 凭证管理流程完成，不要把 LLM Key 填进 Git 密码或仓库 URL。若已配置 origin，不要再次添加，先确认其指向自己的目标仓库。

后续更新也先做发布检查。若真实密钥已经推送，先在服务商撤销或轮换，再处理历史记录；仅删除当前文件或新增忽略规则不会移除旧 commit 中的内容。[GitHub 敏感信息处理说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)

## 运行时的数据边界

- Key 由环境变量或隐藏输入提供，普通模型配置不保存 Key；不要将环境变量值、私人提问、账单截图粘贴进 Issue。
- 模型问答会把选中的论文证据及问题发往你配置的服务，兴趣提取与摘要筛选也会发送相应文本。外部服务的数据处理适用其条款。
- 模型 / Embedding 请求拒绝重定向，错误不直接打印上游响应体；本地报告仍含问题、原文片段和路径，不能自动视为公开可分享版本。
- 论文全文与其他第三方资料的再分发权独立于本项目 MIT 许可证。公开演示优先使用 `examples/` 的原创材料和已脱敏结果。
