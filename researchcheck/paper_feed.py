"""Bounded arXiv title/abstract discovery for explicit topic subscriptions.

Only descriptive metadata is fetched. This module never downloads papers,
calls a model, or treats an abstract as a full-text reading.
API shape and pacing: https://info.arxiv.org/help/api/user-manual.html
Rate limit: https://info.arxiv.org/help/api/tou.html
"""
import hashlib
import re
import threading
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

from .discovery import ID, fetch

ATOM = '{http://www.w3.org/2005/Atom}'
OPENSEARCH = '{http://a9.com/-/spec/opensearch/1.1/}'
PAGE_SIZE = 20
MAX_BYTES = 2 * 1024 * 1024
REQUEST_INTERVAL = 3.0
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST = None


def _timestamp(value, label):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            raise ValueError(label + '不是有效时间') from None
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(label + '必须带时区')
    return value.astimezone(timezone.utc)


def _text(value, label, limit, empty=False):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(label + '为空或超过长度限制')
    if any(unicodedata.category(c)[0] == 'C' and c not in '\n\r\t' for c in value):
        raise ValueError(label + '包含无效控制字符')
    value = ' '.join(value.split())
    if not value and not empty:
        raise ValueError(label + '不能为空')
    return value


def _terms(values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 8:
        raise ValueError('搜索词需要1～8项，每项不超过100字符')
    cleaned = []
    for value in values:
        value = _text(value, '搜索词', 100)
        # User words are quoted as literal phrases. Never interpolate field
        # names, Boolean operators, quotes or date syntax from user input.
        value = ' '.join(re.findall(r'\w+', value, re.UNICODE))
        if not value:
            raise ValueError('搜索词必须包含文字或数字')
        if value.casefold() not in {v.casefold() for v in cleaned}:
            cleaned.append(value)
    return cleaned


def _query(terms, categories, start, end):
    parts = ['(ti:"%s" OR abs:"%s")' % (term, term) for term in terms]
    query = '(' + ' OR '.join(parts) + ')'
    if categories is not None:
        if not isinstance(categories, (list, tuple)) or not 1 <= len(categories) <= 8:
            raise ValueError('arXiv分类需要1～8项，或不限制分类')
        if any(not isinstance(c, str) or not re.fullmatch(r'[a-z][a-z-]*(?:\.[A-Za-z][A-Za-z-]*)?', c)
               or len(c) > 40 for c in categories):
            raise ValueError('arXiv分类格式无效，例如 cs.AI、cs.CL')
        query += ' AND (' + ' OR '.join('cat:' + c for c in dict.fromkeys(categories)) + ')'
    query += ' AND submittedDate:[%s TO %s]' % (start.strftime('%Y%m%d%H%M'), end.strftime('%Y%m%d%H%M'))
    return query


def _paced_fetch(url):
    """One connection, at least 3 seconds between feed request starts.

    The lock spans the response, so threads cannot make concurrent requests.
    Keeping the clock across calls also paces updates of different topics.
    """
    global _LAST_REQUEST
    with _REQUEST_LOCK:
        clock = time.monotonic()
        if _LAST_REQUEST is not None:
            remaining = REQUEST_INTERVAL - (clock - _LAST_REQUEST)
            if remaining > 0:
                time.sleep(remaining)
        _LAST_REQUEST = time.monotonic()
        return fetch(url, MAX_BYTES)


def _parse_page(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError('arXiv元数据过大或响应类型无效')
    if b'\x00' in raw or b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():
        raise ValueError('arXiv元数据包含不支持的XML实体声明')
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise ValueError('arXiv响应不是有效XML，不能视为没有新论文') from None
    if root.tag != ATOM + 'feed':
        raise ValueError('arXiv未返回论文Atom列表，不能视为没有新论文')
    total_text = root.findtext(OPENSEARCH + 'totalResults')
    total = None
    if total_text is not None:
        if not re.fullmatch(r'\d+', total_text.strip()) or len(total_text.strip()) > 12:
            raise ValueError('arXiv返回的候选总数无效')
        total = int(total_text)
    entries = root.findall(ATOM + 'entry')
    if len(entries) > 100:
        raise ValueError('arXiv单页返回超过候选预算')
    papers = []
    for entry in entries:
        identifier_url = entry.findtext(ATOM + 'id', '')
        url = urllib.parse.urlsplit(identifier_url)
        if (url.scheme not in ('http', 'https') or url.hostname not in ('arxiv.org', 'www.arxiv.org')
                or url.username or url.password or url.query or url.fragment
                or url.port not in (None, 80, 443) or not url.path.startswith('/abs/')):
            raise ValueError('arXiv条目身份无效或返回了API错误')
        identifier = url.path[len('/abs/'):]
        if not ID.fullmatch(identifier):
            raise ValueError('arXiv条目ID格式无效')
        published = _timestamp(entry.findtext(ATOM + 'published', ''), '论文首次提交时间')
        updated = _timestamp(entry.findtext(ATOM + 'updated', ''), '论文更新时间')
        if updated < published:
            raise ValueError('arXiv条目更新时间早于首次提交时间')
        authors = entry.findall(ATOM + 'author')
        if len(authors) > 1000:
            raise ValueError('arXiv作者列表超过长度限制')
        version_match = re.search(r'v(\d+)$', identifier)
        papers.append({'id': identifier, 'base_id': re.sub(r'v\d+$', '', identifier),
                       'version': int(version_match.group(1)) if version_match else None,
                       'title': _text(entry.findtext(ATOM + 'title', ''), '论文标题', 2000),
                       'abstract': _text(entry.findtext(ATOM + 'summary', ''), '论文摘要', 40000),
                       'authors': [_text(a.findtext(ATOM + 'name', ''), '作者姓名', 500) for a in authors],
                       'published': published.isoformat(), 'updated': updated.isoformat(),
                       'landing_url': 'https://arxiv.org/abs/' + identifier})
    return papers, total


def fetch_recent(terms, days=7, now=None, max_candidates=60, categories=None):
    """Get recent title/abstract metadata, bounded to at most 100 candidates.

    ``now`` may be an aware datetime or ISO timestamp, and is injectable for
    reproducible tests. The exact UTC interval is also checked locally because
    API submittedDate query precision is minutes. Failures raise ValueError;
    callers must not advance a successful-update marker on failure.
    """
    terms = _terms(terms)
    if type(days) is not int or not 1 <= days <= 30:
        raise ValueError('查询范围必须为1～30天')
    if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
        raise ValueError('候选数量预算必须为1～100')
    end = _timestamp(now, '查询截止时间') if now is not None else datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    query = _query(terms, categories, start, end)
    queries, records, papers = [], [], {}
    offset, truncated, seen_pages = 0, False, set()
    while offset < max_candidates:
        limit = min(PAGE_SIZE, max_candidates - offset)
        url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode({
            'search_query': query, 'start': offset, 'max_results': limit,
            'sortBy': 'submittedDate', 'sortOrder': 'descending'})
        queries.append(url)
        try:
            raw, final_url = _paced_fetch(url)
            page, total = _parse_page(raw)
        except (OSError, ValueError, TypeError, OverflowError) as error:
            # Do not expose arbitrary upstream response bodies or credentials.
            raise ValueError('主题论文获取失败，请稍后重试；本次不能判断是否有新论文。原因：' + str(error)[:240]) from None
        signature = tuple(p['id'] for p in page)
        if signature and signature in seen_pages:
            raise ValueError('arXiv分页重复，更新未完成；请稍后重试')
        seen_pages.add(signature)
        if len(page) > limit:
            raise ValueError('arXiv返回数量超过本次分页预算，更新未完成')
        records.append({'url': final_url, 'sha256': hashlib.sha256(raw).hexdigest(),
                        'entry_count': len(page), 'total_results': total})
        for paper in page:
            if start <= _timestamp(paper['published'], '论文首次提交时间') <= end:
                prior = papers.get(paper['base_id'])
                if prior is None or (paper['version'] or 0, paper['updated']) > (prior['version'] or 0, prior['updated']):
                    papers[paper['base_id']] = paper
        offset += len(page)
        if not page:
            if total is not None and total > offset:
                truncated = True
            break
        if offset >= max_candidates:
            truncated = total is None or total > offset
            break
        if total is not None and offset >= total:
            break
        if len(page) < limit:
            # A short page with a larger advertised total is incomplete, not a
            # promise of exhaustive discovery.
            truncated = total is not None and total > offset
            break
    selected = sorted(papers.values(), key=lambda p: (p['published'], p['id']), reverse=True)
    return {'papers': selected, 'queries': queries, 'window_start': start.isoformat(),
            'window_end': end.isoformat(), 'truncated': truncated, 'source': 'arxiv',
            'fetched_at': datetime.now(timezone.utc).isoformat(), 'response_records': records,
            'terms': terms, 'metadata_only': True}
