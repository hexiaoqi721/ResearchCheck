"""Report generated from persisted facts; numeric results come from artifacts."""
import json
from pathlib import Path

from .models import now


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;").replace(">", "&gt;")


def render(task, ingest, audit, run, events, answer=None, paper_links=None, retrieval_result=None):
    spec = task["spec"]
    lines = ["# ResearchCheck 核验报告", "", "生成时间（UTC）：" + now(), "",
             "任务：`%s`；模式：`%s`；提取器：`%s`。" % (task["id"], spec["mode"], audit["provider"]),
             "", "研究问题：" + cell(spec["question"]), "", "## 输入与版本", "",
             "- 论文路径：`%s`；仓库路径：`%s`" % (cell(spec["paper"]), cell(spec["repo"])),
             "- 论文 SHA256：`%s`" % ingest["paper"]["version"],
             "- 仓库 commit：`%s`；dirty：`%s`" % (ingest["repo"].get("version"), ingest["repo"].get("dirty")),
             "- 索引树 SHA256：`%s`（仅包含允许索引的文件；不等价于完整 Git tree）" % ingest["repo"]["tree_hash"],
             "", "## 方法与条件", "",
             "下表只核对显式条件。离线规则无法解释完整方法和调用链，相关语义分析保留待确认。",
             "", "| 检查项 | 论文声称与证据 | 代码文本与证据 | 状态 | 运行时生效 |",
             "|---|---|---|---|---|"]
    if spec.get("source"):
        source = spec["source"]
        lines[2:2] = ["在线论文：" + cell(source["title"]), "",
                      "全文来源：[在线原文](%s)；arXiv版本：`%s`；获取时间：%s。" % (
                          source["fulltext_url"], source["id"], source["retrieved_at"]), "",
                      "全文已自动获取并索引；规则提取不等于完整语义理解。", ""]
    for c in audit["checks"]:
        p = ", ".join(c["paper_values"]) or "未知"
        v = ", ".join(c["code_values"]) or "未知"
        lines.append("| %s | %s %s | %s %s | %s | %s |" % (
            cell(c["key"]), cell(p), " ".join("[来源](#e-" + r + ")" for r in c["paper_evidence"]),
            cell(v), " ".join("[来源](#e-" + r + ")" for r in c["code_evidence"]), c["status"], c["activation"]))
    lines.extend(["", "consistent/different 仅描述显式取值。missing 表示未检索到充分证据；uncertain 表示候选冲突。",
                  "", "## 本次实际运行", ""])
    if run is None:
        lines.append("未请求执行。未验证任何实验效果。")
    else:
        lines.extend(["运行记录见 `run.json`。命令成功、评测完成和论文复现分别记录。", "",
                      "```json", json.dumps(run, ensure_ascii=False, indent=2), "```"])
        if run.get("kind") == "builtin_lexical_retrieval":
            lines.extend(["", "该检索演示使用不同 k 值；较大的 k 天然有利于 recall。它只检查工程链路，不是等预算的研究方法比较，也不证明任何优化收益。"])
    if audit.get("semantic_candidates"):
        lines.extend(["", "## 模型提取候选（尚需语义确认）", "",
                      "只校验引用存在和 quote/value 字面包含；不等于结论得到语义支持。", "",
                      "```json", json.dumps(audit["semantic_candidates"], ensure_ascii=False, indent=2), "```"])
    if answer:
        lines.extend(['', '## 模型论文问答', '', '仅基于预算内选中证据；引用ID及原文已匹配，语义支持仍需核验。', ''])
        for c in answer['claims']:
            lines.extend(['- ' + cell(c['text']) + ' [来源](#e-' + c['evidence_id'] + ')', ''])
        if not answer['claims']:
            lines.append('未获得通过引用校验的回答，问题仍待确认。')
        lines.extend('- ' + cell(s) for s in answer['limitations'])
        lines.extend(['', '模型与Token/成本记录：', '', '    ' + json.dumps(answer['call'], ensure_ascii=False)])
        if answer.get('retrieval'):
            lines.extend(['', '检索方式、Embedding调用与预算：', '',
                          '    ' + json.dumps(answer['retrieval'], ensure_ascii=False)])
    if paper_links:
        from .assets_ui import RELATION_LABELS
        lines.extend(['', '## 论文中的 GitHub 链接', '',
                      '未发现链接不能证明未开源；作者自述也不等于已核验官方归属或许可。', ''])
        if not paper_links.get('candidates'):
            lines.append('本次未在已获取原文中找到可识别的 GitHub 仓库链接。')
        for c in paper_links.get('candidates', []):
            lines.extend(['- [%s](%s)：%s' % (cell(c['url']), c['url'], RELATION_LABELS.get(c['relation'], '待确认')), ''])
            for e in c.get('evidence', []):
                lines.extend(['位置：' + cell(json.dumps(e['locator'], ensure_ascii=False)), ''])
                lines.extend('    ' + line for line in e['text'].splitlines())
        lines.extend('- ' + cell(w) for w in paper_links.get('warnings', []))
    if retrieval_result:
        lines.extend(['', '## 按问题检索的原文证据', '', '结果仅表示本次预算内召回，不保证覆盖全部条件。', ''])
        for e in retrieval_result['evidence']:
            lines.append('- [来源](#e-%s)：%s' % (e['id'], cell(e['text'][:180])))
        if not retrieval_result['evidence']:
            lines.append('预算内未找到相关证据，保留未知。')
    lines.extend(["", "## 有限范围的发现", ""])
    for f in audit["findings"]:
        lines.append("- " + cell(f["conclusion"]) + " 范围：" + cell(f["scope"]) + "；不确定性：是。")
    lines.extend(["", "## 尚未验证的假设与解析限制", ""])
    for message in ingest["paper"].get("warnings", []) + ingest["repo"].get("warnings", []) + audit["limitations"]:
        lines.append("- " + cell(message))
    lines.extend(["- 受信验证器执行不证明被分析仓库入口实际调用，也不证明公开论文结果得到复现。",
                  "- 合成演示数据只验证工程链路；API 接口模拟测试不证明模型质量。",
                  "", "## 调用与成本", ""])
    dispatches = [e for e in events if e["kind"] in ("api_dispatch", "qa_dispatch")]
    responses = [e["payload"] for e in events if e["kind"] in ("api_response", "qa_response")]
    lines.append("聊天/条件提取 API 实际发起次数：%d；响应 usage：%s。" % (len(dispatches),
                cell(json.dumps([r["usage"] for r in responses], ensure_ascii=False))))
    lines.append("聊天/条件提取实际账单费用：%s。价格配置估算与实际账单分开记录；超时调用费用可能未知。" % (
                 "未发生此类调用（0）" if not dispatches else "未知（未接账单接口）"))
    retrieval_events = [e['payload'] for e in events if e['kind'] == 'retrieval']
    if retrieval_events:
        embedding_calls = sum(e.get('calls', 0) for e in retrieval_events)
        lines.extend(['', 'Embedding 实际发起次数：%s；实际费用：%s。' % (
                          embedding_calls, '未知（未接账单接口）' if embedding_calls else '未发生此类调用（0）'),
                      'Embedding独立计数，未纳入上面的LLM调用数；用量/降级记录：', '',
                      '    ' + json.dumps(retrieval_events, ensure_ascii=False),
                      '', '不将聊天Token预算视为Embedding预算。'])
    lines.extend(["", "## 证据原文与位置", ""])
    combined_evidence = {e['id']: e for e in audit['evidence']}
    if answer:
        combined_evidence.update({e['id']: e for e in answer['evidence']})
    if retrieval_result:
        combined_evidence.update({e['id']: e for e in retrieval_result['evidence']})
    for e in combined_evidence.values():
        lines.extend(['<a id="e-%s"></a>' % e["id"], "", "### " + e["id"], "",
                      "来源：`%s`；版本：`%s`；位置：`%s`" % (
                          cell(e["path"]), e["version"], cell(json.dumps(e["locator"], ensure_ascii=False))), ""])
        # Indented blocks prevent a hostile source from terminating a fenced block.
        lines.extend("    " + text for text in e["text"].splitlines())
        lines.append("")
    return "\n".join(lines)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
