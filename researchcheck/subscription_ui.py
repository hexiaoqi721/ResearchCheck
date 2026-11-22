"""中文主题订阅、确认后的研究兴趣及有来源的推荐。"""
import re

from .interest_profile import prepare_profile, validate_profile

from .subscriptions import (create_subscription, get_inbox_view, list_inbox,
                            list_subscriptions, mark_opened, set_inbox_view,
                            update_subscriptions)

ACTIONS = frozenset({'subscribe', 'subscriptions', 'subscription_update',
                     'inbox', 'inbox_read', 'inbox_abstract'})

def _ordinal(value):
    if value.isdecimal():
        return int(value)
    digits = {'一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
              '六': 6, '七': 7, '八': 8, '九': 9}
    if value in digits:
        return digits[value]
    if value == '十':
        return 10
    if '十' in value and value.count('十') == 1:
        before, after = value.split('十')
        if (not before or before in digits) and (not after or after in digits):
            return digits.get(before, 1) * 10 + digits.get(after, 0)
    return None


def route_subscription(text):
    """Only explicit operations are routed; ordinary research questions pass on."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    exact = text.casefold().rstrip('。！!')
    aliases = {'/subscribe': 'subscribe', '/subscriptions': 'subscriptions',
               '/update': 'subscription_update', '/inbox': 'inbox',
               '我的订阅': 'subscriptions', '查看订阅': 'subscriptions', '订阅列表': 'subscriptions',
               '查看订阅详情': 'subscriptions', '订阅详情': 'subscriptions',
               '论文订阅': 'subscriptions', '论文收件箱': 'inbox', '收件箱': 'inbox',
               '查看收件箱': 'inbox', '推荐列表': 'inbox', '待阅读论文': 'inbox',
               '更新订阅': 'subscription_update', '更新论文订阅': 'subscription_update',
               '检查新论文': 'subscription_update', '更新论文': 'subscription_update',
               '今日论文': 'subscription_update', '今日论文推荐': 'subscription_update'}
    if exact in aliases:
        action = aliases[exact]
        return {'action': action, **({'days': 1 if exact.startswith('今日') else 7}
                                   if action == 'subscription_update' else {})}
    edit = re.fullmatch(r'(?:修改|编辑|升级)订阅\s*([0-9]+)', text)
    if edit:
        return {'action': 'subscribe', 'subscription_id': int(edit.group(1))}
    retry = re.fullmatch(r'重新筛选订阅\s*([0-9]+)', text)
    if retry:
        return {'action': 'subscription_update', 'subscription_id': int(retry.group(1)),
                'days': 7, 'retry_ranking': True}
    subscribe = re.fullmatch(r'(?:(?:请|帮我)\s*)?(?:订阅论文|新增订阅|添加订阅|订阅主题|订阅)\s*[:：]?\s*(.*)', text)
    if subscribe:
        if re.match(r'订阅(?:是什么|什么意思|怎么|如何)', text):
            return None
        return {'action': 'subscribe', 'description': subscribe.group(1).strip()}
    update = re.fullmatch(r'(?:最近|过去)([0-9一二两三四五六七八九十]+)天(?:的)?论文(?:推荐)?', text)
    if update:
        days = _ordinal(update.group(1))
        if days is not None:
            return {'action': 'subscription_update', 'days': days}
    if re.fullmatch(r'(?:最近|过去)(?:一周|一星期|7天)(?:的)?论文(?:推荐)?', text):
        return {'action': 'subscription_update', 'days': 7}
    update = re.fullmatch(r'更新订阅\s*([0-9]+)', text)
    if update:
        return {'action': 'subscription_update', 'subscription_id': int(update.group(1)), 'days': 7}
    read = re.fullmatch(r'(?:(?:请|帮我)\s*)?(?:读|阅读|精读|打开)(?:一下)?第([0-9一二两三四五六七八九十]+)篇(?:论文)?(?:\s*[，,：:]\s*(.+))?', text)
    if read:
        index = _ordinal(read.group(1))
        if index is not None:
            return {'action': 'inbox_read', 'index': index,
                    **({'question': read.group(2).strip()} if read.group(2) else {})}
    abstract = re.fullmatch(r'(?:查看|看一下|看)?第([0-9一二两三四五六七八九十]+)篇(?:论文)?(?:的)?摘要', text)
    if abstract:
        index = _ordinal(abstract.group(1))
        if index is not None:
            return {'action': 'inbox_abstract', 'index': index}
    return None


def _terms(text):
    values = [part.strip() for part in re.split(r'[,，;；\n]+', text) if part.strip()]
    if not values or len(values) > 8 or any(len(value) > 100 for value in values):
        raise ValueError('搜索词请填写1～8项，每项最多100字符，用逗号分隔。')
    return list(dict.fromkeys(values))


def suggest_terms(description):
    """Visible dictionary suggestions, retaining acronyms and concept groups."""
    profile = prepare_profile(description)['profile']
    return [alias for concept in profile['concepts'] for alias in concept['aliases']]


class SubscriptionUI:
    def __init__(self, store, ask, console, session=None):
        self.store, self.ask, self.console = store, ask, console
        self.session = session
        self._view = None

    def _profile_lines(self, profile):
        return ['主题：' + profile['topic'],
                '优先推荐：' + ('、'.join(profile['priorities']) or '未细分'),
                '次要推荐：' + ('、'.join(profile['secondary_interests']) or '无'),
                '降低优先级：' + ('、'.join(profile['deprioritized_interests']) or '无'),
                '严格排除：' + ('、'.join(profile['strict_exclusions']) or '无'),
                '相关子方向：' + ('、'.join(profile['related_directions']) or '无'),
                '搜索表达：' + ('；'.join(c['name'] + ' = ' + ', '.join(c['aliases']) for c in profile['concepts']) or '待填写')]

    def _create(self, intent):
        previous = None
        if intent.get('subscription_id') is not None:
            previous = next((s for s in list_subscriptions(self.store)
                             if s['id'] == intent['subscription_id']), None)
            if previous is None:
                raise ValueError('没有这个订阅，请先输入“我的订阅”。')
        description = intent.get('description')
        if not description:
            if previous:
                description = self.ask('新的完整研究兴趣（回车沿用原描述） > ') or previous['description'] or previous['name']
            else:
                description = self.ask('想关注什么研究主题？ > ')
        if not description:
            return None
        draft = None
        for _ in range(3):
            model_ready = self.session is not None and self.session.profile is not None and self.session.key()
            if model_ready:
                self.console.say('正在用当前模型整理研究兴趣（计入模型调用预算）；保存前会展示供你确认。')
            draft = prepare_profile(description, self.session)
            profile = draft['profile']
            for warning in draft['warnings']:
                self.console.say(warning)
            # These choices are fixed templates, not generated by a model.
            detailed = re.search(r'重点|优先|方法|评测|评估|应用|不关注|不太|严格|检索|重排|method|application|evaluation', description, re.I)
            bare_topic = re.fullmatch(r'(?:我(?:想)?(?:关注|研究)|关注|研究)?\s*(?:RAG|检索增强生成|retrieval[- ]augmented generation|Agent\s*Memory|智能体记忆|长期记忆|long[- ]term memory)', description, re.I)
            if bare_topic or not detailed:
                self.console.panel('你更想看哪一种？', ['1  ' + profile['topic'] + '方法与评测',
                                   '2  ' + profile['topic'] + '应用案例', '3  都关注（回车）'])
                focus = self.ask('关注方式 [1/2/3] > ') or '3'
                if focus not in ('1', '2', '3'):
                    raise ValueError('关注方式请选择1、2或3。')
                profile['focus'] = {'1': 'methods', '2': 'applications', '3': 'all'}[focus]
                if focus in ('1', '2'):
                    profile['priorities'] = ['方法改进', '评测'] if focus == '1' else ['应用案例']
            self.console.panel('请确认研究兴趣', self._profile_lines(profile))
            value = self.ask('理解正确？（回车接受，2 重新描述，n 取消） > ').casefold()
            if value in ('n', 'no', '否'):
                self.console.say('已取消；已经发生的模型提取调用仍计入会话预算。')
                return None
            if value in ('', '1', 'y', 'yes', '是', '确认'):
                break
            description = self.ask('请重新完整描述研究兴趣 > ') if value == '2' else value
            if not description:
                return None
        else:
            raise ValueError('尚未确认研究兴趣，未保存；请重新输入订阅描述。')
        if profile['strict_exclusions']:
            self.console.say('严格排除会影响入选，请再次确认：' + '、'.join(profile['strict_exclusions']))
            if self.ask('确实严格排除这些条件？[y/N] > ').casefold() not in ('y', 'yes', '是', '确认'):
                profile['strict_exclusions'] = []
                self.console.say('已清空严格排除；降低优先级的偏好仍保留。')
        aliases = [a for c in profile['concepts'] for a in c['aliases']]
        self.console.say('缩写与全称保留为同一概念；子方向不会自动当作同义词。')
        entered = self.ask('英文搜索表达 [%s]（逗号分隔，回车保留） > ' % (', '.join(aliases) or '请填写'))
        if entered:
            aliases = _terms(entered)
            # User explicitly replaces this concept's search expressions. For
            # curated RAG keep the original acronym so full names cannot erase it.
            if re.search(r'(?<![a-z0-9])rag(?![a-z0-9])|检索增强', description, re.I) and not any(a.casefold() == 'rag' for a in aliases):
                aliases.insert(0, 'RAG')
            profile['concepts'] = [{'name': profile['topic'], 'aliases': aliases}]
        if not aliases:
            raise ValueError('该主题缺少可靠的英文搜索词，请重新订阅并填写英文搜索表达。')
        profile = validate_profile(profile)
        top_match = re.search(r'(?:每天|每次)?(?:最多|推荐)\s*(\d+)\s*篇', description)
        top_n = int(top_match.group(1)) if top_match else previous['top_n'] if previous else 5
        value = self.ask('每次最多推荐几篇 [%s] > ' % top_n)
        if value:
            if not value.isdecimal():
                raise ValueError('推荐数量请输入1～20的整数。')
            top_n = int(value)
        if not 1 <= top_n <= 20:
            raise ValueError('推荐数量请输入1～20的整数。')
        default_mode = previous.get('ranking_mode', 'keyword') if previous else 'model' if model_ready else 'keyword'
        self.console.panel('选择筛选方式', ['1  模型辅助：理解标题与摘要，保留判断依据，会产生API调用',
                           '2  关键词基线：不调用模型，不声称已完成语义判断'])
        choice = self.ask('筛选方式 [1模型/2关键词，默认%s] > ' % ('1' if default_mode == 'model' else '2'))
        if choice and choice not in ('1', '2'):
            raise ValueError('筛选方式请选择1或2。')
        mode = {'1': 'model', '2': 'keyword'}.get(choice, default_mode)
        if mode == 'model' and not model_ready:
            self.console.say('当前没有可用模型密钥；可以保存模型模式，更新时将标记待评估，不会冒充模型推荐。')
        if mode == 'keyword' and (profile['deprioritized_interests'] or profile['strict_exclusions']):
            self.console.say('关键词模式只做概念词匹配，不能完整判断这些偏好或语义排除；不会把它们当成关键词黑名单。')
        name = previous['name'] if previous else profile['topic']
        legacy_excludes = previous['exclude_terms'] if previous else []
        if legacy_excludes:
            self.console.say('旧配置有严格关键词：' + ', '.join(legacy_excludes) + '。旧版可能把普通偏好也转成了硬排除。')
            if self.ask('是否继续作为一票否决？[y/N] > ').casefold() not in ('y', 'yes', '是', '确认'):
                legacy_excludes = []
                self.console.say('本次保存将清空旧严格关键词；研究偏好仍按上面的确认内容保留。')
        self.console.panel('保存订阅', self._profile_lines(profile) + [
            '名称：' + name, '每次最多推荐：%s篇；来源：arXiv；筛选：%s' % (top_n, '模型辅助' if mode == 'model' else '关键词基线'),
            '旧版严格词过滤：' + (', '.join(legacy_excludes) or '无'),
            '仅手动更新，不会发送邮件。模型候选预算与未评估项会单独记录。'])
        if self.ask('保存这个订阅？[Y/n] > ').casefold() not in ('', 'y', 'yes', '是', '好', '确认'):
            self.console.say('已取消，未保存订阅；已发生的模型提取调用仍计入预算。')
            return None
        trace = {'source': draft['source'], 'call': draft['call'], 'warnings': draft['warnings'],
                 'description': description, 'confirmed_profile': profile}
        if previous:
            from .subscriptions import revise_subscription
            saved = revise_subscription(self.store, previous['id'], terms=aliases, description=description,
                                        exclude_terms=legacy_excludes, top_n=top_n, profile=profile,
                                        ranking_mode=mode, profile_trace=trace)
        else:
            saved = create_subscription(self.store, name, aliases, description=description,
                                        exclude_terms=[], top_n=top_n, profile=profile, ranking_mode=mode, profile_trace=trace)
        self.console.say('订阅已保存：%s（编号%s）' % (saved['name'], saved['id']))
        self.console.say('输入“更新订阅”查找新论文，或“查看订阅详情”；修改可输入“修改订阅 %s”。' % saved['id'])
        return saved

    def _subscriptions(self):
        subscriptions = list_subscriptions(self.store)
        lines = []
        for sub in subscriptions:
            lines.extend(['%s  %s · 每次最多%s篇' % (sub['id'], sub['name'], sub['top_n']),
                          '   搜索：' + ', '.join(sub['terms']),
                          '   旧版严格词过滤：' + (', '.join(sub['exclude_terms']) or '无'),
                          '   筛选方式：' + ('模型辅助' if sub.get('ranking_mode') == 'model' else '关键词基线'),
                          '   最近成功更新：' + (sub.get('last_success_at') or '尚未更新')])
            if sub.get('profile'):
                lines.extend('   ' + line for line in self._profile_lines(sub['profile']))
        self.console.panel('我的主题订阅', lines or ['当前没有订阅。输入“订阅论文”创建。'])
        self.console.say('输入“修改订阅 编号”可调整条件；“更新订阅”才查论文，不是定时邮件服务。')
        return subscriptions

    def _inbox(self):
        rows = list_inbox(self.store, limit=50)
        set_inbox_view(self.store, [row['id'] for row in rows])
        self._view = list(rows)
        lines = ['这里是助手内保存的待阅读推荐列表，不是真正的邮箱。']
        for i, row in enumerate(rows, 1):
            paper = row['paper']
            status = '已打开' if row['status'] == 'opened' else '未读'
            lines.extend(['', '%s. %s [%s]' % (i, paper['title'], status),
                          '   订阅：%s · 发表：%s' % (row['subscription_name'], paper.get('published', '')[:10]),
                          '   推荐依据：' + row['reason'], '   原文：' + paper['landing_url']])
            if row.get('bucket') == 'pending':
                lines.append('   筛选状态：待确认/未评估，不当作模型已推荐。')
            assessment = row.get('assessment')
            if assessment:
                kind = assessment.get('category', assessment.get('kind', 'unknown'))
                labels = {'method': '方法研究', 'methods': '方法研究', 'application': '应用研究',
                          'applications': '应用研究', 'evaluation': '评测研究', 'mention': '顺带提及',
                          'incidental': '顺带提及', 'unknown': '信息不足', 'insufficient': '信息不足'}
                labels.update(uncertain='信息不足', unrelated='不相关')
                lines.append('   内容类型：' + labels.get(kind, kind))
                priority = assessment.get('priority')
                if priority:
                    lines.append('   阅读优先级：' + {'high': '优先推荐', 'normal': '相关',
                                 'low': '次要推荐', 'pending': '待确认', 'reject': '不推荐'}.get(priority, priority))
                quote = assessment.get('quote', assessment.get('evidence_quote'))
                if not quote and assessment.get('evidence'):
                    quote = assessment['evidence'][0].get('quote')
                if quote:
                    lines.append('   原文依据：' + quote)
        if not rows:
            lines.append('暂无推荐。先“订阅论文”，再“更新订阅”。')
        lines.extend(['', '推荐依据仅为标题与摘要，不代表已阅读全文或核验代码；打开状态与阅读报告单独记录。',
                      '最多显示50篇。输入“读第1篇”继续阅读，或“查看第1篇摘要”。' if rows else ''])
        self.console.panel('论文收件箱 · 本地推荐列表', lines)
        return rows

    def _update(self, intent):
        days = intent.get('days', 7)
        if type(days) is not int or not 1 <= days <= 30:
            raise ValueError('查询天数请输入1～30天。')
        if intent.get('retry_ranking'):
            self.console.say('上次可能已计费，本次会按预算重新调用；旧收据保留，不保证服务端免重复收费。')
            if self.ask('确实重新发起模型筛选？[y/N] > ').casefold() not in ('y', 'yes', '是', '确认'):
                self.console.say('已取消重新筛选，没有发起新的模型调用。')
                return None
        self.console.say('正在更新订阅：查询最近%s天的arXiv标题与摘要；按已保存的筛选方式处理，不下载全文。模型模式会计入调用预算。' % days)
        options = {'subscription_id': intent.get('subscription_id'), 'days': days}
        if self.session is not None:
            options['model_session'] = self.session
        if intent.get('retry_ranking'):
            options['retry_ranking'] = True
        result = update_subscriptions(self.store, **options)
        if result['status'] == 'no_subscriptions':
            self.console.say('当前没有订阅。输入“订阅论文”创建。')
            return result
        if result['status'] == 'failed':
            self.console.say('本次更新失败，不表示没有新论文；原收件箱已保留。')
        elif result['status'] == 'partial':
            self.console.say('本次仅部分完成（来源、模型或预算限制）；已保存可用结果和待确认项，未评估不等于不相关。')
        elif result['status'] == 'needs_attention':
            self.console.say('候选已保存，但模型筛选尚未完成；请查看待评估项目，未冒充关键词结果为模型推荐。')
        else:
            self.console.say('订阅更新完成。')
        self.console.say('本次新增 %s 篇；重复 %s 篇；版本更新 %s 篇。' % (
            result['added'], result['duplicates'], result['updated']))
        for run in result.get('runs', []):
            if run.get('error'):
                self.console.say('订阅“%s”未完成：%s' % (run['subscription_name'], run['error']))
            elif run.get('truncated'):
                self.console.say('订阅“%s”达到候选上限，本次只筛选有限候选，不代表完整覆盖。' % run['subscription_name'])
            if run.get('ranking') == 'model':
                states = {'completed': '已完成', 'partial': '部分完成', 'unavailable': '模型不可用',
                          'failed': '未完成', 'keyword_only': '仅关键词', 'not_started': '未开始'}
                self.console.say('筛选进度：已评估 %s 篇 · 未评估 %s 篇 · 待确认 %s 篇 · 模型调用 %s 次；状态 %s' % (
                    run.get('assessed', 0), run.get('unevaluated', 0), run.get('pending', 0),
                    run.get('model_calls', 0), states.get(run.get('ranking_status'), '未知')))
                if run.get('ranking') == 'model':
                    self.console.say('本订阅新增：推荐 %s 篇 · 待确认 %s 篇（不占推荐名额）。' % (
                        run.get('recommended_added', 0), run.get('pending_added', 0)))
                for warning in run.get('errors', [])[:2]:
                    self.console.say('筛选提示：' + str(warning))
            elif run.get('ranking') == 'keyword':
                self.console.say('筛选方式：关键词基线，未进行模型语义判断。')
            for failure in run.get('source_failures', [])[:2]:
                message = failure.get('error', '查询未完成') if isinstance(failure, dict) else str(failure)
                self.console.say('来源提示：' + message[:240])
        if result['status'] == 'completed' and not result['added']:
            self.console.say('本次范围内没有新增入选论文；可能已有记录或没有匹配，不保证全网没有相关论文。')
        if result.get('report'):
            self.console.say('更新记录：' + result['report'])
        self._inbox()
        return result

    def _selected(self, intent):
        if self._view is None:
            self._view = get_inbox_view(self.store)
        rows = self._view
        index = intent.get('index')
        if type(index) is not int or not 1 <= index <= len(rows):
            raise ValueError('没有对应的收件箱编号，请先输入“论文收件箱”，再选择列表内的编号。')
        return rows[index - 1]

    def handle(self, intent, read_callback):
        action = intent['action']
        if action == 'subscribe':
            return self._create(intent)
        if action == 'subscriptions':
            return self._subscriptions()
        if action == 'subscription_update':
            return self._update(intent)
        if action == 'inbox':
            return self._inbox()
        if action == 'inbox_abstract':
            item = self._selected(intent)
            paper = item['paper']
            self.console.panel('论文摘要 · 尚未阅读全文', [paper['title'], paper['abstract'],
                               '原文：' + paper['landing_url'], '输入“读第%s篇”进入全文阅读。' % intent['index']])
            return item
        if action == 'inbox_read':
            item = self._selected(intent)
            self.console.say('准备阅读：%s [%s]' % (item['paper']['title'], item['paper']['id']))
            result = read_callback(item, intent.get('question'))
            if (isinstance(result, dict) and result.get('status') in ('completed', 'needs_attention')
                    and isinstance(result.get('task_id'), str)
                    and re.fullmatch(r'[0-9a-f]{12}', result['task_id'])):
                ingest = self.store.stage(result['task_id'], 'ingest')
                if isinstance(ingest, dict) and ingest.get('paper'):
                    try:
                        mark_opened(self.store, item['id'], result['task_id'])
                    except ValueError as error:
                        self.console.say('阅读结果已保存，但收件箱打开状态未更新：' + str(error))
                        self.console.say('可能有另一窗口更新了论文版本，请重新查看“论文收件箱”。')
            return result
        raise ValueError('不支持的订阅操作。')
