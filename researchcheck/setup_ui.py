"""面向日常使用的简短中文配置向导；不自动请求模型服务。"""
import os

from .model_config import PRESETS, validate_profile
from .model_ui import hidden_key


YES = {'y', 'yes', '是', '好', '确认'}


def _valid_key(value):
    if not isinstance(value, str) or not value or any(ord(c) < 33 or ord(c) > 126 for c in value):
        raise ValueError('密钥不能为空，也不能包含空格或控制字符；未更改配置。')
    return value


def _activate(session, profile, key):
    """Saving failure must not leave an unsaved model active in memory."""
    previous = (session.active, dict(session.profiles), dict(session.keys))
    try:
        session.activate(profile, key)
    except Exception:
        session.active, session.profiles, session.keys = previous
        raise


def _advanced(profile, ask, include_endpoint=True):
    p = dict(profile)
    if include_endpoint:
        p['model'] = ask('模型名称 [%s] > ' % p['model']) or p['model']
        p['base_url'] = ask('服务地址 [%s] > ' % p['base_url']) or p['base_url']
    p['max_output_tokens'] = int(ask('每次最多输出Token [%s] > ' % p['max_output_tokens']) or p['max_output_tokens'])
    if not 128 <= p['max_output_tokens'] <= 8192:
        raise ValueError('每次输出Token上限应为128～8192；未更改配置。')
    p['max_calls'] = int(ask('本会话最多调用次数 [%s] > ' % p['max_calls']) or p['max_calls'])
    if not 1 <= p['max_calls'] <= 100:
        raise ValueError('本会话调用次数上限应为1～100；未更改配置。')
    p['currency'] = (ask('价格币种 CNY/USD [%s] > ' % p['currency']) or p['currency']).upper()
    for field, label in [('input_price', '输入单价／百万Token'), ('output_price', '输出单价／百万Token'),
                         ('max_cost', '会话估算金额上限')]:
        shown = '未知' if p[field] is None else p[field]
        value = ask('%s [%s]（回车保留，- 清空） > ' % (label, shown))
        if value:
            p[field] = None if value == '-' else float(value)
    return validate_profile(p)


def quick_model_settings(session, ask, console, secret_fn=None):
    """常用服务默认只选择服务和隐藏输入密钥，高级参数按需展开。

    ``ask`` 的退出/取消命令由调用方处理。所有修改只在向导完成时提交，
    任一步取消不改变现有配置；不会自动测试连接或产生API费用。
    """
    secret_fn = secret_fn or hidden_key
    console.panel('模型设置', ['1  通义千问 Qwen', '2  DeepSeek', '3  Kimi',
                   '4  其他兼容服务', '0  使用离线工具',
                   '回车取消；常用服务已准备好默认参数。'])
    choice = ask('选择服务 > ')
    if not choice:
        return
    choice = {'qwen': '1', '千问': '1', '通义千问': '1', 'deepseek': '2', '深度求索': '2',
              'kimi': '3', '自定义': '4', '离线': '0'}.get(choice.casefold(), choice)
    if choice == '0':
        previous = session.active
        try:
            session.active = 'offline'
            session.save()
        except Exception:
            session.active = previous
            raise
        console.panel('已切换为离线模式', ['模型问答已关闭；文献、证据和报告仍保留。'], '32')
        return
    name = {'1': 'qwen', '2': 'deepseek', '3': 'kimi', '4': 'custom'}.get(choice)
    if name is None:
        raise ValueError('请输入0～4的编号，或回车取消。')
    preset = PRESETS[name]
    saved = session.profiles.get(name)
    p = dict(saved or {'provider': name, 'model': preset['model'], 'base_url': preset['base_url']})
    if name == 'custom':
        p['model'] = ask('模型名称 [%s] > ' % p['model']) or p['model']
        if not p['model']:
            console.say('已取消，原模型配置未更改。')
            return
        p['base_url'] = ask('服务地址 [%s] > ' % p['base_url']) or p['base_url']
        if not p['base_url']:
            console.say('已取消，原模型配置未更改。')
            return
    p = validate_profile(p)
    console.say('使用：%s · %s。可在“更多设置”修改模型和预算。' % (preset['label'], p['model']))
    console.say('配置不会自动调用模型；问答时会将选中的论文证据发送到该服务。')
    origin = p['base_url']
    same_saved_endpoint = saved is not None and saved['base_url'].rstrip('/') == origin
    memory_key = session.keys.get(name) if same_saved_endpoint else None
    # Environment credentials have no endpoint metadata. They are automatic only
    # at the official preset endpoint; custom addresses require explicit choice.
    env_key = os.environ.get(preset['key_env'])
    official_endpoint = bool(preset['base_url']) and origin == preset['base_url'].rstrip('/')
    key = memory_key
    if key:
        console.say('已使用本次会话中保存的密钥（隐藏）。')
    elif env_key and official_endpoint:
        key = env_key
        console.say('已从 %s 读取密钥（隐藏）。' % preset['key_env'])
    elif env_key:
        console.say('发现 %s；当前为自定义地址：%s' % (preset['key_env'], origin))
        if ask('将该环境变量中的密钥用于此地址？[y/N] > ').casefold() in YES:
            key = env_key
    if not key:
        key = secret_fn('API Key（隐藏输入，回车取消） > ')
        if not key:
            console.say('已取消，原模型配置未更改。')
            return
    key = _valid_key(key)
    if ask('更多设置：更换模型或调整预算？[y/N] > ').casefold() in YES:
        p = _advanced(p, ask, include_endpoint=name != 'custom')
    if p['base_url'] != origin:
        console.say('服务地址已改为：' + p['base_url'])
        if ask('允许将刚才的密钥用于这个新地址？[y/N] > ').casefold() not in YES:
            key = secret_fn('请输入新地址的API Key（回车取消） > ')
            if not key:
                console.say('已取消，原模型配置未更改。')
                return
            key = _valid_key(key)
    _activate(session, p, key)
    console.panel('模型已准备好', [preset['label'] + ' · ' + p['model'],
                   '可以直接输入论文标题或继续提问。',
                   '默认每会话最多%s次调用，每次最多%s输出Token。' % (p['max_calls'], p['max_output_tokens']),
                   '模型设置已保存；密钥不写入普通配置文件。',
                   '隐藏输入的密钥仅本次有效；下次可设置环境变量 ' + preset['key_env'],
                   '需要验证连接时输入“测试连接”（会产生一次API调用）。'], '32')


def preferences_settings(memory, ask, console):
    """一次只修改一项常用设置，不创建保存目录或修改模型配置。"""
    p = memory.preferences
    languages = {'zh': '中文', 'en': '英文'}
    depths = {'brief': '简洁', 'standard': '标准', 'deep': '详细'}
    console.panel('常用设置', ['1  论文保存目录：' + (p['download_dir'] or '每次选择'),
                   '2  回答语言：' + languages[p['language']],
                   '3  阅读深度：' + depths[p['reading_depth']],
                   '4  报告保存目录：' + (p.get('report_dir') or '默认：状态目录/reports'),
                   '回车返回。'])
    choice = ask('要修改哪一项 > ')
    if not choice:
        return
    if choice == '1':
        value = ask('保存目录（回车保留，- 改为每次选择） > ')
        if not value:
            return
        memory.set_preferences(download_dir=None if value == '-' else value)
    elif choice == '2':
        value = ask('1 中文 / 2 英文（回车保留） > ')
        if not value:
            return
        value = {'中文': 'zh', '英文': 'en', 'chinese': 'zh', 'english': 'en'}.get(value.casefold(), value)
        if value not in ('1', '2', 'zh', 'en'):
            raise ValueError('请选择1中文或2英文。')
        memory.set_preferences(language={'1': 'zh', '2': 'en'}.get(value, value))
    elif choice == '3':
        value = ask('1 简洁 / 2 标准 / 3 详细（回车保留） > ')
        if not value:
            return
        value = {'简洁': 'brief', '简短': 'brief', '标准': 'standard', '详细': 'deep', '深入': 'deep'}.get(value, value)
        if value not in ('1', '2', '3', 'brief', 'standard', 'deep'):
            raise ValueError('请选择1简洁、2标准或3详细。')
        memory.set_preferences(reading_depth={'1': 'brief', '2': 'standard', '3': 'deep'}.get(value, value))
    elif choice == '4':
        value = ask('报告保存目录（回车保留，- 恢复默认：状态目录/reports） > ')
        if not value:
            return
        memory.set_preferences(report_dir=None if value == '-' else value)
    else:
        raise ValueError('请输入1～4的编号，或回车返回。')
    console.say('偏好已保存，下次启动继续使用。')
