"""Bounded, balanced title/abstract recall for confirmed concept aliases.

Aliases are separate search routes, not independent relevance votes. Related
directions and reading preferences never silently become broad search queries.
"""
import re
import unicodedata
from datetime import datetime, timedelta, timezone

from .discovery import ID

VERSION = 'concept-alias-recall-v1'


def _timestamp(value, label):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            raise ValueError(label + '必须为带时区的有效时间') from None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(label + '必须为带时区的有效时间')
    return value.astimezone(timezone.utc)


def _text(value, label, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(unicodedata.category(c)[0] == 'C' for c in value)):
        raise ValueError(label + '为空、过长或包含无效控制字符')
    return ' '.join(unicodedata.normalize('NFKC', value).split())


def _route_term(value):
    value = _text(value, '概念别名', 100)
    # This matches the literal phrase normalization used by paper_feed. The
    # hyphenated/full-space spelling uses one route; the acronym remains its own.
    term = ' '.join(re.findall(r'\w+', value, re.UNICODE))
    if not term:
        raise ValueError('概念别名必须包含文字或数字')
    return term


def _paths(profile):
    if not isinstance(profile, dict):
        raise ValueError('订阅条件必须包含已确认的概念列表')
    concepts = profile.get('concepts')
    if not isinstance(concepts, list) or not 1 <= len(concepts) <= 4:
        raise ValueError('订阅概念需要1～4项')
    groups, total = [], 0
    by_term = {}
    for concept in concepts:
        if not isinstance(concept, dict) or set(concept) != {'name', 'aliases'}:
            raise ValueError('概念只能包含名称和别名列表')
        name = _text(concept['name'], '概念名称', 160)
        aliases = concept['aliases']
        if not isinstance(aliases, list) or not aliases:
            raise ValueError('每个概念需要明确的别名列表')
        total += len(aliases)
        if total > 8:
            raise ValueError('概念别名合计最多8项')
        group = []
        for alias in aliases:
            term = _route_term(alias)
            key = term.casefold()
            if key not in by_term:
                route = {'term': term, 'concept': name, 'concepts': [name], 'aliases': [alias]}
                by_term[key] = route
                group.append(route)
            else:
                route = by_term[key]
                if name not in route['concepts']:
                    route['concepts'].append(name)
                if alias not in route['aliases']:
                    route['aliases'].append(alias)
        groups.append(group)
    # One route from each concept precedes any concept's second route. A broad
    # first concept therefore cannot consume the entire limited candidate budget.
    return [group[index] for index in range(max(map(len, groups)))
            for group in groups if index < len(group)]


def _paper(value):
    if not isinstance(value, dict):
        raise ValueError('论文条目无效')
    identifier = value.get('id')
    if not isinstance(identifier, str) or not ID.fullmatch(identifier):
        raise ValueError('论文条目缺少有效arXiv身份')
    base = re.sub(r'v\d+$', '', identifier)
    if value.get('base_id', base) != base:
        raise ValueError('论文身份与版本不匹配')
    for field, maximum in [('title', 2000), ('abstract', 40000)]:
        text = value.get(field)
        if (not isinstance(text, str) or len(text) > maximum or (field == 'title' and not text.strip())
                or any(unicodedata.category(c)[0] == 'C' and c not in '\r\n\t' for c in text)):
            raise ValueError('论文标题或摘要无效')
    published = _timestamp(value.get('published'), '首次提交时间')
    updated = _timestamp(value.get('updated'), '更新时间')
    if updated < published:
        raise ValueError('更新时间不能早于首次提交时间')
    authors = value.get('authors', [])
    if not isinstance(authors, list) or len(authors) > 1000:
        raise ValueError('作者列表无效')
    authors = [_text(author, '作者', 500) for author in authors]
    version = re.search(r'v(\d+)$', identifier)
    return {'id': identifier, 'base_id': base, 'version': int(version.group(1)) if version else None,
            'title': value['title'], 'abstract': value['abstract'], 'authors': authors,
            'published': published.isoformat(), 'updated': updated.isoformat(),
            'landing_url': 'https://arxiv.org/abs/' + identifier}


def _validated_feed(feed, quota):
    if not isinstance(feed, dict) or not isinstance(feed.get('papers'), list) or len(feed['papers']) > quota:
        raise ValueError('别名查询结果无效或超出候选预算')
    papers = [_paper(paper) for paper in feed['papers']]
    start = _timestamp(feed.get('window_start'), '来源窗口开始时间')
    end = _timestamp(feed.get('window_end'), '来源窗口截止时间')
    if start > end:
        raise ValueError('来源时间窗口无效')
    queries = feed.get('queries', [])
    if (not isinstance(queries, list) or len(queries) > 100
            or any(not isinstance(q, str) or len(q) > 10000 for q in queries)):
        raise ValueError('来源查询记录无效')
    return papers, start, end, queries


def fetch_profile(profile, days=7, now=None, max_candidates=60, fetcher=None):
    """Recall confirmed aliases separately, preserving finite per-route coverage.

    The budget is split before requests. No route borrows another route's unused
    quota. Failures preserve successful routes with an explicit partial status;
    an all-failed run raises rather than pretending no relevant papers exist.
    """
    if type(days) is not int or not 1 <= days <= 30:
        raise ValueError('查询范围必须为1～30天')
    if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
        raise ValueError('候选总预算必须为1～100')
    paths = _paths(profile)
    end = _timestamp(now, '查询截止时间') if now is not None else datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    default_fetcher = fetcher is None
    if default_fetcher:
        from .paper_feed import fetch_recent
        fetcher = fetch_recent
    quota, remainder = divmod(max_candidates, len(paths))
    papers, queries, records, failures = {}, [], [], []
    starts, ends = [], []
    completed = 0
    truncated = False
    for index, route in enumerate(paths):
        route.update(query_id='q%d' % (index + 1), quota=quota + (index < remainder),
                     status='not_queried', result_count=0, paper_ids=[], queries=[], truncated=False)
        if not route['quota']:
            route['reason'] = '候选总预算不足，该别名未查询，不能视为不相关或零结果。'
            truncated = True
            continue
        kwargs = {'days': days, 'max_candidates': route['quota']}
        if now is not None or default_fetcher:
            kwargs['now'] = end
        try:
            feed = fetcher([route['term']], **kwargs)
            candidates, actual_start, actual_end, branch_queries = _validated_feed(feed, route['quota'])
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
            # Exception messages may contain upstream bodies or credentials. Only
            # a safe local status and exception kind become persisted diagnostics.
            reason = '别名查询未完成（%s），请检查网络或稍后重试。' % type(error).__name__
            route.update(status='failed', error=reason, truncated=True)
            failures.append({'query_id': route['query_id'], 'term': route['term'], 'error': reason})
            truncated = True
            continue
        completed += 1
        starts.append(actual_start)
        ends.append(actual_end)
        queries.extend(branch_queries)
        route.update(status='completed', result_count=len(candidates),
                     paper_ids=[paper['id'] for paper in candidates], queries=branch_queries,
                     window_start=actual_start.isoformat(), window_end=actual_end.isoformat(),
                     truncated=bool(feed.get('truncated')))
        truncated = truncated or route['truncated']
        for record in feed.get('response_records', []) if isinstance(feed.get('response_records', []), list) else []:
            if isinstance(record, dict):
                records.append({'query_id': route['query_id'], **{k: record[k] for k in
                                ('url', 'sha256', 'entry_count', 'total_results') if k in record}})
        for paper in candidates:
            old = papers.get(paper['base_id'])
            provenance = list(old['recall_paths']) if old else []
            if route['query_id'] not in provenance:
                provenance.append(route['query_id'])
            if old is None or (paper['version'] or 0, paper['updated']) > (old['version'] or 0, old['updated']):
                papers[paper['base_id']] = {**paper, 'recall_paths': provenance}
            else:
                old['recall_paths'] = provenance
    if not completed:
        raise ValueError('全部已执行的别名查询失败，不能判断是否有相关论文；请检查网络后重试。')
    partial = bool(failures) or any(route['status'] == 'not_queried' for route in paths)
    return {'version': VERSION, 'papers': sorted(papers.values(), key=lambda p: (p['published'], p['id']), reverse=True),
            'queries': queries, 'window_start': min(starts).isoformat(), 'window_end': max(ends).isoformat(),
            'requested_window': {'start': start.isoformat(), 'end': end.isoformat()},
            'truncated': truncated, 'source': 'arxiv', 'fetched_at': datetime.now(timezone.utc).isoformat(),
            'response_records': records, 'terms': [route['term'] for route in paths], 'metadata_only': True,
            'query_paths': paths, 'source_failures': failures, 'recall_status': 'partial' if partial else 'completed',
            'candidate_budget': max_candidates, 'raw_candidate_count': sum(route['result_count'] for route in paths)}
