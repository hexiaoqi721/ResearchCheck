"""Retrieval configuration and evidence preview for the terminal workspace."""
import os

from .model_ui import hidden_key


def retrieval_status(session, console):
    p = session.config
    hybrid = p['mode'] == 'hybrid'
    console.panel('证据检索  /  当前策略', [
        '● ' + ('关键词 + Embedding · RRF 融合' if hybrid else '中英关键词检索 · 无 Embedding 调用'),
        '向量模型：%s · %s维' % (p['model'], p['dimensions']) if hybrid else '可用 /retrieval 开启混合检索',
        '密钥：' + ('已配置（隐藏）' if session.key() else '未配置；混合检索将明确降级'),
        '本会话 Embedding 尝试：%s / %s' % (session.calls, p['max_calls']),
        '每次检索最多输入 %s 字符 · 每问题最多 %s 轮' % (p['max_input_chars'], p['max_rounds']),
        'Embedding 独立计数，按服务商计费；实际账单未知。'])


def retrieval_settings(session, ask, console, secret_fn=None, chat_session=None):
    secret_fn = secret_fn or hidden_key
    retrieval_status(session, console)
    console.panel('选择检索方式', ['0  中英关键词（无需凭证）', '1  混合检索 · Qwen Embedding',
                   '2  混合检索 · 自定义兼容 Embedding 服务',
                   '回车取消；设置不触发请求，检索时才调用。'])
    choice = ask('检索方式 > ')
    if not choice:
        return
    p = dict(session.config)
    if choice == '0':
        p['mode'] = 'lexical'
        session.configure(p)
        retrieval_status(session, console)
        return
    if choice not in ('1', '2'):
        raise ValueError('请输入 0..2 的编号')
    provider = 'qwen' if choice == '1' else 'custom'
    if p['provider'] != provider:
        p['base_url'] = 'https://dashscope.aliyuncs.com/compatible-mode/v1' if provider == 'qwen' else ''
        p['model'] = 'text-embedding-v4' if provider == 'qwen' else ''
    p.update(mode='hybrid', provider=provider)
    p['model'] = ask('Embedding 模型 [%s] > ' % p['model']) or p['model']
    p['base_url'] = ask('Base URL [%s] > ' % p['base_url']) or p['base_url']
    env = 'DASHSCOPE_API_KEY' if provider == 'qwen' else 'RESEARCHCHECK_EMBEDDING_API_KEY'
    key = os.environ.get(env)
    if (provider, p['base_url']) == (session.config['provider'], session.config['base_url']):
        key = session.key() or key
    if chat_session is not None and provider == 'qwen':
        chat_profile = chat_session.profiles.get('qwen', {})
        if chat_profile.get('base_url') == p['base_url']:
            key = key or chat_session.keys.get('qwen')
    if not key:
        key = secret_fn('Embedding API Key（隐藏输入，回车取消） > ')
        if not key:
            console.say('已取消；检索策略未更改。')
            return
    if any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise ValueError('密钥包含无效字符')
    console.say('论文片段和问题将发送到这个 Embedding 服务；聊天模型与Embedding可分别配置。')
    if ask('调整维度/输入预算/调用上限？[y/N] > ').casefold() in ('y', 'yes', '是'):
        for field, label in [('dimensions', '向量维度'), ('max_input_chars', '每次检索最大输入字符'),
                             ('max_calls', '本会话最大 Embedding 调用次数')]:
            p[field] = int(ask('%s [%s] > ' % (label, p[field])) or p[field])
    session.configure(p, key)
    console.say('已保存检索配置；Key未写入配置。Embedding失败会明确降级，不自动重试。')
    retrieval_status(session, console)


def show_evidence(located, console):
    trace = located['trace']
    lines = ['实际模式：' + str(trace.get('mode')), '耗时：%.3f 秒' % trace.get('elapsed_seconds', 0)]
    for i, e in enumerate(located['evidence'], 1):
        loc = e['locator']
        position = '第%s页 ' % loc['page'] if loc.get('page') is not None else ''
        position += '行 %s–%s · %s' % (loc.get('line_start'), loc.get('line_end'), loc.get('section', ''))
        lines.extend(['', '%d. %s' % (i, e['id']), position, e['text'][:420] + ('…' if len(e['text']) > 420 else '')])
    if not located['evidence']:
        lines.append('预算内未检索到证据；不表示论文没有相关内容。')
    lines.extend(trace.get('warnings', []))
    console.panel('证据预览  /  保留原文位置', lines)
