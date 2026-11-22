"""Persistent topic subscriptions and a local paper inbox, never email delivery.

Title/abstract relevance uses the explicitly selected keyword or model mode.
Snapshots and decisions are retained; this module does not read full papers.
"""
import json
import os
import re
import stat
import tempfile
import unicodedata
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .discovery import ID
from .models import now, digest

VERSION = 'topic-inbox-v2-interests'
MAX_TERMS = 8
MAX_CANDIDATES = 60


def _schema(store):
    store.db.executescript('''
        CREATE TABLE IF NOT EXISTS topic_subscriptions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            name_key TEXT NOT NULL UNIQUE, description TEXT NOT NULL,
            terms TEXT NOT NULL, exclude_terms TEXT NOT NULL,
            top_n INTEGER NOT NULL, created_at TEXT NOT NULL,
            last_success_at TEXT, last_run_status TEXT);
        CREATE TABLE IF NOT EXISTS topic_runs(
            id TEXT PRIMARY KEY, subscription_id INTEGER NOT NULL,
            status TEXT NOT NULL, started_at TEXT NOT NULL,
            ended_at TEXT, result TEXT);
        CREATE TABLE IF NOT EXISTS paper_inbox(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subscription_id INTEGER NOT NULL, base_id TEXT NOT NULL,
            paper TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'unread',
            reason TEXT NOT NULL, matched_terms TEXT NOT NULL,
            keyword_score INTEGER NOT NULL, task_id TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(subscription_id,base_id));
        CREATE TABLE IF NOT EXISTS paper_inbox_view(
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), item_ids TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS topic_subscription_revisions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, subscription_id INTEGER NOT NULL,
            at TEXT NOT NULL, before_config TEXT NOT NULL, after_config TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS topic_profile_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, subscription_id INTEGER NOT NULL,
            at TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS topic_judgments(
            subscription_id INTEGER NOT NULL, input_key TEXT NOT NULL, paper_id TEXT NOT NULL,
            at TEXT NOT NULL, assessment TEXT NOT NULL, PRIMARY KEY(subscription_id,input_key));
    ''')
    for table, columns in {
        'topic_subscriptions': {'profile': 'TEXT', 'ranking_mode': "TEXT NOT NULL DEFAULT 'keyword'",
                                'ranking_generation': 'INTEGER NOT NULL DEFAULT 0'},
        'paper_inbox': {'assessment': 'TEXT', 'bucket': "TEXT NOT NULL DEFAULT 'recommended'"},
    }.items():
        present = {row['name'] for row in store.db.execute('PRAGMA table_info(' + table + ')')}
        for name, declaration in columns.items():
            if name not in present:
                store.db.execute('ALTER TABLE ' + table + ' ADD COLUMN ' + name + ' ' + declaration)
    store.db.commit()


def _text(value, label, maximum, allow_empty=False):
    if (not isinstance(value, str) or len(value) > maximum
            or (not allow_empty and not value.strip())
            or any(unicodedata.category(c)[0] == 'C' and c not in '\n\t' for c in value)):
        raise ValueError(label + '必须是有效文字，最多%s字符' % maximum)
    return value.strip()


def _key(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def _terms(values, label, allow_empty=False):
    if not isinstance(values, (list, tuple)) or len(values) > MAX_TERMS:
        raise ValueError(label + '必须是最多%s项的词语列表' % MAX_TERMS)
    result = []
    for value in values:
        value = _text(value, label, 100)
        value = ' '.join(value.split())
        if _key(value) not in {_key(i) for i in result}:
            result.append(value)
    if not result and not allow_empty:
        raise ValueError(label + '不能为空')
    return result


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(label + '必须是正整数')
    return value


def _subscription(row):
    value = dict(row)
    value.pop('name_key', None)
    for field in ('terms', 'exclude_terms'):
        value[field] = json.loads(value[field])
    value['profile'] = json.loads(value['profile']) if value.get('profile') else None
    return value


def _interest_settings(profile, ranking_mode):
    if ranking_mode not in ('keyword', 'model'):
        raise ValueError('筛选方式必须是 keyword 或 model')
    if profile is not None:
        from .interest_profile import validate_profile
        profile = validate_profile(profile)
    if ranking_mode == 'model' and profile is None:
        raise ValueError('模型筛选需要先确认结构化研究兴趣')
    return profile


def _record_profile_trace(store, subscription_id, trace):
    if trace is None:
        return
    if not isinstance(trace, dict) or set(trace) - {'source', 'call', 'warnings', 'description', 'confirmed_profile'}:
        raise ValueError('兴趣提取记录包含无效字段')
    trace = dict(trace)
    if trace.get('call'):
        fields = {'model', 'provider', 'base_url', 'request_hash', 'prompt_version', 'started_at', 'ended_at',
                  'elapsed_seconds', 'returned_model', 'usage', 'estimated_cost', 'actual_billed_cost',
                  'finish_reason', 'currency', 'cost_source', 'reserved_cost'}
        trace['call'] = {k: v for k, v in trace['call'].items() if k in fields}
    raw = json.dumps(trace, ensure_ascii=False)
    if len(raw.encode('utf-8')) > 64000:
        raise ValueError('兴趣提取记录超过大小限制')
    store.db.execute('INSERT INTO topic_profile_events(subscription_id,at,payload) VALUES(?,?,?)',
                     (subscription_id, now(), raw))


def create_subscription(store, name, terms, description='', exclude_terms=None, top_n=5,
                        profile=None, ranking_mode='keyword', profile_trace=None):
    name = _text(name, '订阅名称', 160)
    description = _text(description, '研究兴趣', 2000, allow_empty=True)
    terms = _terms(terms, '搜索词')
    excluded = _terms([] if exclude_terms is None else exclude_terms, '排除词', allow_empty=True)
    profile = _interest_settings(profile, ranking_mode)
    if type(top_n) is not int or not 1 <= top_n <= 20:
        raise ValueError('每次推荐数量必须为1～20')
    _schema(store)
    with store.db:
        old = store.db.execute('SELECT * FROM topic_subscriptions WHERE name_key=?', (_key(name),)).fetchone()
        if old:
            previous = _subscription(old)
            if ({_key(x) for x in previous['terms']} != {_key(x) for x in terms}
                    or {_key(x) for x in previous['exclude_terms']} != {_key(x) for x in excluded}
                    or previous['top_n'] != top_n or previous['profile'] != profile
                    or previous['ranking_mode'] != ranking_mode):
                raise ValueError('同名订阅已存在且设置不同，请使用新的订阅名称，原订阅未修改')
            return {**previous, 'created': False}
        cursor = store.db.execute('''INSERT INTO topic_subscriptions
            (name,name_key,description,terms,exclude_terms,top_n,created_at,profile,ranking_mode)
            VALUES(?,?,?,?,?,?,?,?,?)''', (name, _key(name), description, json.dumps(terms, ensure_ascii=False),
                                      json.dumps(excluded, ensure_ascii=False), top_n, now(),
                                      json.dumps(profile, ensure_ascii=False) if profile else None, ranking_mode))
        subscription_id = cursor.lastrowid
        _record_profile_trace(store, subscription_id, profile_trace)
    return {**_get_subscription(store, subscription_id), 'created': True}


def revise_subscription(store, subscription_id, *, profile=None, ranking_mode=None, terms=None,
                        exclude_terms=None, top_n=None, description=None, profile_trace=None):
    """Explicit changes retain history and invalidate old interest judgments."""
    _schema(store)
    old = _get_subscription(store, subscription_id)
    new = dict(old)
    for key, value in [('profile', profile), ('ranking_mode', ranking_mode), ('terms', terms),
                       ('exclude_terms', exclude_terms), ('top_n', top_n), ('description', description)]:
        if value is not None:
            new[key] = value
    new['profile'] = _interest_settings(new['profile'], new['ranking_mode'])
    new['terms'] = _terms(new['terms'], '搜索词')
    new['exclude_terms'] = _terms(new['exclude_terms'], '严格关键词排除', allow_empty=True)
    new['description'] = _text(new['description'], '研究兴趣', 2000, allow_empty=True)
    if type(new['top_n']) is not int or not 1 <= new['top_n'] <= 20:
        raise ValueError('每次推荐数量必须为1～20')
    if new == old:
        return {**old, 'changed': False}
    with store.db:
        store.db.execute('''UPDATE topic_subscriptions SET description=?,terms=?,exclude_terms=?,top_n=?,
                         profile=?,ranking_mode=? WHERE id=?''', (
            new['description'], json.dumps(new['terms'], ensure_ascii=False),
            json.dumps(new['exclude_terms'], ensure_ascii=False), new['top_n'],
            json.dumps(new['profile'], ensure_ascii=False) if new['profile'] else None,
            new['ranking_mode'], subscription_id))
        store.db.execute('INSERT INTO topic_subscription_revisions(subscription_id,at,before_config,after_config) VALUES(?,?,?,?)',
                         (subscription_id, now(), json.dumps(old, ensure_ascii=False), json.dumps(new, ensure_ascii=False)))
        store.db.execute("UPDATE paper_inbox SET assessment=NULL,bucket='pending',reason=? WHERE subscription_id=?",
                         ('订阅条件已修改，等待按新兴趣重新筛选；旧阅读任务保留。', subscription_id))
        _record_profile_trace(store, subscription_id, profile_trace)
    return {**_get_subscription(store, subscription_id), 'changed': True}


def _get_subscription(store, subscription_id):
    _positive(subscription_id, '订阅编号')
    row = store.db.execute('SELECT * FROM topic_subscriptions WHERE id=?', (subscription_id,)).fetchone()
    if row is None:
        raise ValueError('没有这个订阅，请先查看订阅列表')
    return _subscription(row)


def list_subscriptions(store):
    _schema(store)
    return [_subscription(row) for row in store.db.execute('SELECT * FROM topic_subscriptions ORDER BY id')]


def _inbox(row):
    result = dict(row)
    result['paper'] = json.loads(result['paper'])
    result['matched_terms'] = json.loads(result['matched_terms'])
    result['assessment'] = json.loads(result['assessment']) if result.get('assessment') else None
    result.pop('base_id', None)
    return result


def list_inbox(store, limit=50, subscription_id=None):
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError('收件箱展示数量必须为1～200')
    _schema(store)
    values, where = [], "WHERE i.bucket!='rejected'"
    if subscription_id is not None:
        _get_subscription(store, subscription_id)
        where += ' AND i.subscription_id=?'
        values.append(subscription_id)
    return [_inbox(row) for row in store.db.execute('''SELECT i.*,s.name AS subscription_name
        FROM paper_inbox i JOIN topic_subscriptions s ON i.subscription_id=s.id ''' + where +
        ' ORDER BY i.created_at DESC,i.keyword_score DESC,i.id ASC LIMIT ?', (*values, limit))]


def get_inbox(store, item_id):
    _positive(item_id, '收件箱项目编号')
    _schema(store)
    row = store.db.execute('''SELECT i.*,s.name AS subscription_name FROM paper_inbox i
        JOIN topic_subscriptions s ON i.subscription_id=s.id WHERE i.id=?''', (item_id,)).fetchone()
    if row is None:
        raise ValueError('收件箱项目不存在，请重新查看收件箱')
    return _inbox(row)


def mark_opened(store, item_id, task_id):
    item = get_inbox(store, item_id)
    if not isinstance(task_id, str) or not re.fullmatch(r'[0-9a-f]{12}', task_id):
        raise ValueError('打开记录必须关联真实任务ID')
    task = store.get(task_id)
    source_id = task['spec'].get('source', {}).get('id', '')
    expected = item['paper']['id']
    matches = (source_id == expected if re.search(r'v\d+$', expected)
               else re.sub(r'v\d+$', '', source_id) == item['paper']['base_id'])
    if not matches or not store.stage(task_id, 'ingest'):
        raise ValueError('任务与收件箱论文不匹配或尚未解析，未标记已打开')
    with store.db:
        store.db.execute("UPDATE paper_inbox SET status='opened',task_id=?,updated_at=? WHERE id=?",
                         (task_id, now(), item_id))
    return get_inbox(store, item_id)


def set_inbox_view(store, ids):
    if (not isinstance(ids, list) or len(ids) > 200 or any(type(i) is not int for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('收件箱视图必须是最多200项、不重复的项目编号列表')
    for item_id in ids:
        get_inbox(store, item_id)
    _schema(store)
    with store.db:
        store.db.execute('INSERT OR REPLACE INTO paper_inbox_view VALUES(1,?)', (json.dumps(ids),))


def get_inbox_view(store):
    _schema(store)
    row = store.db.execute('SELECT item_ids FROM paper_inbox_view WHERE singleton=1').fetchone()
    if row is None:
        return []
    return [get_inbox(store, item_id) for item_id in json.loads(row['item_ids'])]


def _matches(text, term):
    text, term = _key(text), _key(term)
    # Academic metadata uses both "retrieval-augmented" and "retrieval
    # augmented" for the same phrase. Normalize common dash spellings before
    # matching while retaining word boundaries for short terms such as RAG.
    text = ' '.join(re.sub(r'[-\u2010-\u2015\u2212]', ' ', text).split())
    term = ' '.join(re.sub(r'[-\u2010-\u2015\u2212]', ' ', term).split())
    # English boundaries keep 'rag' from matching 'fragment'. Chinese phrases
    # are intentionally substring matches, because no local tokenizer is used.
    if term.isascii():
        pattern = re.escape(term).replace(r'\ ', r'\s+')
        return bool(re.search(r'(?<!\w)' + pattern + r'(?!\w)', text))
    return term in text


def _score(paper, subscription):
    text = paper['title'] + '\n' + paper['abstract']
    negatives = [term for term in subscription['exclude_terms'] if _matches(text, term)]
    title = [term for term in subscription['terms'] if _matches(paper['title'], term)]
    abstract = [term for term in subscription['terms'] if _matches(paper['abstract'], term)]
    matched = [term for term in subscription['terms'] if term in title or term in abstract]
    score = 2 * len(title) + len(abstract)
    if subscription.get('profile'):
        # Equivalent aliases count once per concept, not once per spelling.
        concepts = subscription['profile']['concepts']
        title_concepts = [c['name'] for c in concepts if any(_matches(paper['title'], a) for a in c['aliases'])]
        abstract_concepts = [c['name'] for c in concepts if any(_matches(paper['abstract'], a) for a in c['aliases'])]
        score = 2 * len(title_concepts) + len(abstract_concepts)
        matched = list(dict.fromkeys(title_concepts + abstract_concepts))
    return {'keyword_score': score, 'matched_terms': matched, 'excluded_terms': negatives,
            'reason': ('标题/摘要匹配：' + '、'.join(matched) + '。仅根据元数据筛选，尚未阅读全文。') if matched else
                      '标题与摘要未匹配订阅词；未入选。'}


def _validate_paper(value):
    if not isinstance(value, dict):
        raise ValueError('论文来源返回了无效条目')
    identifier = value.get('id')
    if not isinstance(identifier, str) or not ID.fullmatch(identifier):
        raise ValueError('论文来源返回了无效arXiv ID')
    base = re.sub(r'v\d+$', '', identifier)
    authors = value.get('authors', [])
    if not isinstance(authors, list) or len(authors) > 1000:
        raise ValueError('论文作者字段无效')
    dates = {}
    for field in ('published', 'updated'):
        raw = _text(value.get(field), '论文日期', 100)
        try:
            parsed = datetime.fromisoformat(raw.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                raise ValueError('timezone missing')
            dates[field] = parsed.astimezone(timezone.utc).isoformat()
        except ValueError:
            raise ValueError('论文来源返回了无效的发布日期或更新日期') from None
    if dates['updated'] < dates['published']:
        raise ValueError('论文更新日期不能早于发布日期')
    return {'id': identifier, 'base_id': base,
            'title': _text(value.get('title'), '论文标题', 2000),
            'abstract': _text(value.get('abstract'), '论文摘要', 100000, allow_empty=True),
            'authors': [_text(a, '作者', 500) for a in authors],
            'published': dates['published'], 'updated': dates['updated'],
            'landing_url': 'https://arxiv.org/abs/' + identifier}


def _revision(paper):
    match = re.search(r'v(\d+)$', paper['id'])
    return (int(match.group(1)) if match else 0, paper['updated'])


def _write(path, data):
    if path.is_symlink():
        raise ValueError('拒绝写入符号链接订阅记录')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.topic-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _lock(store):
    import fcntl
    root = Path(store.root) / 'subscriptions'
    if root.is_symlink():
        raise ValueError('订阅目录不能是符号链接')
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(root / 'update.lock'), os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'r+b') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError('订阅锁不是普通文件')
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('另一个会话正在更新订阅，请稍后重试') from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class UpdateState(TypedDict, total=False):
    phase: str


def _update_one(store, subscription, days, fetcher, model_session=None):
    run_id = uuid.uuid4().hex
    folder = Path(store.root) / 'subscriptions' / 'runs' / run_id
    if folder.parent.is_symlink():
        raise ValueError('订阅运行目录不能是符号链接')
    folder.mkdir(parents=True)
    started = now()
    result = {'id': run_id, 'subscription_id': subscription['id'], 'subscription_name': subscription['name'],
              'status': 'running', 'added': 0, 'duplicates': 0, 'updated': 0, 'fetched': 0,
              'eligible': 0, 'error': None, 'truncated': False, 'report': str(folder / 'result.json'),
              'started_at': started, 'ranking': subscription['ranking_mode'], 'model_calls': 0,
              'ranking_status': 'not_started', 'assessed': 0, 'unevaluated': 0, 'pending': 0,
              'recommended_added': 0, 'pending_added': 0,
              'requested_days': days, 'engine': 'langgraph'}
    with store.db:
        store.db.execute('INSERT INTO topic_runs(id,subscription_id,status,started_at) VALUES(?,?,?,?)',
                         (run_id, subscription['id'], 'running', started))
        store.db.execute("UPDATE topic_subscriptions SET last_run_status='running' WHERE id=?", (subscription['id'],))
    _write(folder / 'subscription.json', {'version': VERSION, **subscription})
    context = {}

    def fetch_node(state):
        if subscription.get('profile'):
            from .topic_recall import fetch_profile
            feed = fetch_profile(subscription['profile'], days=days, max_candidates=MAX_CANDIDATES, fetcher=fetcher)
        else:
            if fetcher is None:
                from .paper_feed import fetch_recent
                feed = fetch_recent(subscription['terms'], days=days, max_candidates=MAX_CANDIDATES)
            else:
                feed = fetcher(subscription['terms'], days=days, max_candidates=MAX_CANDIDATES)
        if not isinstance(feed, dict) or not isinstance(feed.get('papers'), list) or len(feed['papers']) > 1000:
            raise ValueError('论文来源没有返回有效候选列表')
        _write(folder / 'feed.json', feed)
        papers = [_validate_paper(p) for p in feed['papers']]
        context['feed'], context['papers'] = feed, papers
        result.update(fetched=len(papers), truncated=bool(feed.get('truncated')))
        result['source_failures'] = feed.get('source_failures', [])
        result['recall_status'] = feed.get('recall_status', 'completed')
        return {'phase': 'fetched'}

    def rank_node(state):
        ranked = []
        for paper in context['papers']:
            ranked.append({'paper': paper, **_score(paper, subscription), 'assessment': None,
                           'bucket': 'recommended'})
        if subscription['ranking_mode'] == 'model':
            from .paper_ranker import rank_papers, RANKER_VERSION, validate_assessments
            # Alternate lexical rank and source order so a low keyword score
            # cannot permanently exclude a candidate before semantic judgment.
            admissible = [r for r in ranked if not r['excluded_terms']]
            by_keyword = sorted(admissible, key=lambda r: (-r['keyword_score'], r['paper']['id']))
            by_date = sorted(admissible, key=lambda r: (r['paper']['published'], r['paper']['id']), reverse=True)
            pool, seen = [], set()
            for pair in zip(by_keyword, by_date):
                for row in pair:
                    if row['paper']['id'] not in seen:
                        pool.append(row['paper'])
                        seen.add(row['paper']['id'])
            profile = getattr(model_session, 'profile', None) if model_session is not None else None
            keys, known, unknown = {}, [], []
            for paper in pool:
                key = digest({'ranker': RANKER_VERSION, 'profile': subscription['profile'], 'model': profile,
                              'generation': subscription['ranking_generation'],
                              'paper': {k: paper[k] for k in ('id', 'title', 'abstract')}})
                keys[paper['id']] = key
                cached = store.db.execute('SELECT assessment FROM topic_judgments WHERE subscription_id=? AND input_key=?',
                                           (subscription['id'], key)).fetchone() if profile else None
                if cached:
                    try:
                        value = json.loads(cached['assessment'])
                        known.extend(validate_assessments({'assessments': [value]}, [paper], subscription['profile']))
                        continue
                    except (ValueError, KeyError, TypeError):
                        pass
                unknown.append(paper)
            receipt_dir = (Path(store.root) / 'cache' / 'subscription-ranking' / str(subscription['id'])
                           / ('generation-%s' % subscription['ranking_generation']))
            semantic = rank_papers(unknown, subscription['profile'], model_session,
                                   max_papers=30, artifact_dir=receipt_dir)
            semantic['receipt_directory'] = str(receipt_dir)
            newly_assessed = len(semantic['assessments'])
            with store.db:
                for assessment in semantic['assessments']:
                    store.db.execute('INSERT OR REPLACE INTO topic_judgments VALUES(?,?,?,?,?)',
                                     (subscription['id'], keys[assessment['id']], assessment['id'], now(),
                                      json.dumps(assessment, ensure_ascii=False)))
            semantic['assessments'] = known + semantic['assessments']
            semantic['judgment_cache_hits'] = len(known)
            _write(folder / 'semantic-ranking.json', semantic)
            assessments = {a['id']: a for a in semantic['assessments']}
            result.update(ranking_status=semantic['status'], model_calls=semantic['model_calls'],
                          assessed=len(assessments), unevaluated=len(semantic['unevaluated_ids']),
                          newly_assessed=newly_assessed,
                          assessment_cache_hits=semantic.get('cache_hits', 0) + len(known),
                          unevaluated_ids=semantic['unevaluated_ids'], errors=semantic.get('errors', []))
            result['calls'] = semantic['calls']
            for row in ranked:
                a = assessments.get(row['paper']['id'])
                row['assessment'] = a
                if row['excluded_terms']:
                    row['bucket'] = 'rejected'
                elif a is None:
                    row['bucket'] = 'pending'
                    row['reason'] = '尚未完成模型筛选（密钥、预算、接口或覆盖限制）；不能据此判定不相关。'
                elif a['priority'] == 'reject' or a['category'] in ('mention', 'unrelated'):
                    row['bucket'] = 'rejected'
                    row['reason'] = a['reason']
                elif a['priority'] == 'pending' or a['category'] == 'uncertain':
                    row['bucket'] = 'pending'
                    row['reason'] = a['reason']
                else:
                    row['bucket'] = 'recommended'
                    row['reason'] = a['reason']
        else:
            result['ranking_status'] = 'keyword_only'
            for row in ranked:
                if row['excluded_terms'] or row['keyword_score'] <= 0:
                    row['bucket'] = 'rejected'
                elif subscription.get('profile') and subscription['profile']['strict_exclusions']:
                    # Natural-language strict conditions require judgment. Never
                    # pretend keyword matching applied these semantic policies.
                    row['bucket'] = 'pending'
                    row['reason'] += ' 严格语义条件尚未验证，保留待确认。'
        result['pending'] = sum(r['bucket'] == 'pending' and not r['excluded_terms'] for r in ranked)
        _write(folder / 'ranking.json', {'version': VERSION, 'ranking': subscription['ranking_mode'],
                                        'ranking_status': result['ranking_status'], 'model_calls': result['model_calls'],
                                        'notice': '主题相关性判断，不是论文质量；引用存在不等于语义判断正确。', 'candidates': ranked})
        context['ranked'] = ranked
        result['eligible'] = sum(bool(r['bucket'] == 'recommended' and not r['excluded_terms'] and
                                 (r['keyword_score'] > 0 or r['assessment'])) for r in ranked)
        return {'phase': 'ranked'}

    def commit_node(state):
        # Deduplicate the source itself first; every identity occupies one slot.
        unique = {}
        for ranked in context['ranked']:
            base = ranked['paper']['base_id']
            if base not in unique or _revision(ranked['paper']) > _revision(unique[base]['paper']):
                unique[base] = ranked
        added, duplicates, updated = 0, 0, 0
        selected, refreshed, stamp = [], [], now()
        with store.db:
            new_candidates = []
            for base, ranked in unique.items():
                old = store.db.execute('SELECT * FROM paper_inbox WHERE subscription_id=? AND base_id=?',
                                       (subscription['id'], base)).fetchone()
                if old:
                    duplicates += 1
                    old_paper = json.loads(old['paper'])
                    if (_revision(ranked['paper']) > _revision(old_paper)
                            or (_revision(ranked['paper']) == _revision(old_paper) and (
                                ranked['paper'] != old_paper or ranked['assessment'] != (json.loads(old['assessment']) if old['assessment'] else None)
                                or ranked['bucket'] != old['bucket'] or ranked['reason'] != old['reason']))):
                        new_version = _revision(ranked['paper']) > _revision(old_paper)
                        store.db.execute('''UPDATE paper_inbox SET paper=?,updated_at=?,reason=?,
                            matched_terms=?,keyword_score=?,status=?,task_id=?,assessment=?,bucket=? WHERE id=?''',
                            (json.dumps(ranked['paper'], ensure_ascii=False), stamp, ranked['reason'],
                             json.dumps(ranked['matched_terms'], ensure_ascii=False), ranked['keyword_score'],
                             'unread' if new_version else old['status'],
                             None if new_version else old['task_id'],
                             json.dumps(ranked['assessment'], ensure_ascii=False) if ranked['assessment'] else None,
                             ranked['bucket'], old['id']))
                        updated += 1
                        refreshed.append(old['id'])
                    continue
                if not ranked['excluded_terms'] and ranked['bucket'] != 'rejected' and (
                        ranked['keyword_score'] > 0 or subscription['ranking_mode'] == 'model'):
                    new_candidates.append(ranked)
            # Stable tie-breaking: newest publication then ID, score descending.
            new_candidates.sort(key=lambda r: r['paper']['id'])
            new_candidates.sort(key=lambda r: r['paper']['published'], reverse=True)
            new_candidates.sort(key=lambda r: r['keyword_score'], reverse=True)
            if subscription['ranking_mode'] == 'model':
                new_candidates.sort(key=lambda r: (r['assessment'] or {}).get('relevance', 0), reverse=True)
                new_candidates.sort(key=lambda r: {'high': 3, 'normal': 2, 'low': 1}.get(
                    (r['assessment'] or {}).get('priority'), 0), reverse=True)
            recommendations = [r for r in new_candidates if r['bucket'] == 'recommended'][:subscription['top_n']]
            pending = [r for r in new_candidates if r['bucket'] == 'pending'][:min(5, subscription['top_n'])]
            for ranked in recommendations + pending:
                paper = ranked['paper']
                cursor = store.db.execute('''INSERT INTO paper_inbox
                    (subscription_id,base_id,paper,reason,matched_terms,keyword_score,created_at,updated_at,assessment,bucket)
                    VALUES(?,?,?,?,?,?,?,?,?,?)''', (subscription['id'], paper['base_id'], json.dumps(paper, ensure_ascii=False),
                    ranked['reason'], json.dumps(ranked['matched_terms'], ensure_ascii=False), ranked['keyword_score'], stamp, stamp,
                    json.dumps(ranked['assessment'], ensure_ascii=False) if ranked['assessment'] else None, ranked['bucket']))
                selected.append(cursor.lastrowid)
                added += 1
            incomplete = (result['recall_status'] != 'completed' or result['unevaluated'] > 0
                          or result['ranking_status'] in ('partial', 'failed', 'unavailable'))
            status = ('needs_attention' if result['ranking_status'] == 'unavailable' else 'partial') if incomplete else 'completed'
            if status == 'completed':
                store.db.execute("UPDATE topic_subscriptions SET last_success_at=?,last_run_status=? WHERE id=?",
                                 (stamp, status, subscription['id']))
            else:
                store.db.execute("UPDATE topic_subscriptions SET last_run_status=? WHERE id=?", (status, subscription['id']))
        result.update(added=added, duplicates=duplicates, updated=updated,
                      selected_ids=selected, refreshed_ids=refreshed, status=status,
                      recommended_added=len(recommendations), pending_added=len(pending))
        return {'phase': 'committed'}

    graph = StateGraph(UpdateState)
    for name, node in [('fetch', fetch_node), ('rank', rank_node), ('commit', commit_node)]:
        graph.add_node(name, node)
    graph.add_edge(START, 'fetch')
    graph.add_edge('fetch', 'rank')
    graph.add_edge('rank', 'commit')
    graph.add_edge('commit', END)
    try:
        with tracing_context(enabled=False):
            graph.compile().invoke({'phase': 'created'})
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.update(status='failed', error=str(error)[:1000])
        with store.db:
            store.db.execute("UPDATE topic_subscriptions SET last_run_status='failed' WHERE id=?", (subscription['id'],))
    result['ended_at'] = now()
    _write(folder / 'result.json', result)
    with store.db:
        store.db.execute('UPDATE topic_runs SET status=?,ended_at=?,result=? WHERE id=?',
                         (result['status'], result['ended_at'], json.dumps(result, ensure_ascii=False), run_id))
    return result


def update_subscriptions(store, subscription_id=None, days=7, fetcher=None, model_session=None, retry_ranking=False):
    if type(days) is not int or not 1 <= days <= 30:
        raise ValueError('查询范围必须为最近1～30天')
    if type(retry_ranking) is not bool:
        raise ValueError('模型重试选项必须为布尔值')
    _schema(store)
    subscriptions = ([_get_subscription(store, subscription_id)] if subscription_id is not None
                     else list_subscriptions(store))
    summary = {'status': 'no_subscriptions', 'added': 0, 'duplicates': 0, 'updated': 0,
               'total_inbox': store.db.execute("SELECT COUNT(*) FROM paper_inbox WHERE bucket!='rejected'").fetchone()[0],
               'runs': [], 'report': None, 'ranking': 'keyword', 'model_calls': 0,
               'recommended_added': 0, 'pending_added': 0}
    if not subscriptions:
        return summary
    with _lock(store):
        if retry_ranking:
            with store.db:
                for sub in subscriptions:
                    if sub['ranking_mode'] == 'model':
                        before = dict(sub)
                        sub['ranking_generation'] += 1
                        store.db.execute('UPDATE topic_subscriptions SET ranking_generation=? WHERE id=?',
                                         (sub['ranking_generation'], sub['id']))
                        store.db.execute('INSERT INTO topic_subscription_revisions(subscription_id,at,before_config,after_config) VALUES(?,?,?,?)',
                                         (sub['id'], now(), json.dumps(before, ensure_ascii=False), json.dumps(sub, ensure_ascii=False)))
        runs = [_update_one(store, sub, days, fetcher, model_session) for sub in subscriptions]
        failures = sum(r['status'] == 'failed' for r in runs)
        status = ('failed' if failures == len(runs) else 'needs_attention' if all(r['status'] == 'needs_attention' for r in runs)
                  else 'partial' if any(r['status'] != 'completed' for r in runs) else 'completed')
        modes = {r['ranking'] for r in runs}
        summary.update(status=status, runs=runs, ranking=next(iter(modes)) if len(modes) == 1 else 'mixed')
        for key in ('added', 'duplicates', 'updated', 'model_calls', 'recommended_added', 'pending_added'):
            summary[key] = sum(run[key] for run in runs)
        summary['total_inbox'] = store.db.execute("SELECT COUNT(*) FROM paper_inbox WHERE bucket!='rejected'").fetchone()[0]
        path = Path(store.root) / 'subscriptions' / ('update-' + uuid.uuid4().hex + '.json')
        summary['report'] = str(path)
        _write(path, summary)
    return summary
