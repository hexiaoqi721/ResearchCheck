"""Persistent repository inspection and explicit smoke plans, not reproduction."""
import ast
from contextlib import contextmanager
import json
import re
from pathlib import Path
import uuid

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .code_sources import snapshot
from .models import digest, now
from .report import write_json

VERSION = 'code-check-v1'
DEFAULT_LIMITS = {'timeout_seconds': 120, 'memory_mb': 2048, 'cpus': 1,
                  'scratch_mb': 128, 'log_bytes': 65536, 'artifact_bytes': 131072}


def _schema(store):
    store.db.execute('''CREATE TABLE IF NOT EXISTS code_checks(
        id TEXT PRIMARY KEY, source TEXT NOT NULL, status TEXT NOT NULL,
        created_at TEXT NOT NULL, payload TEXT NOT NULL)''')
    store.db.commit()


def directory(store, check_id):
    if not isinstance(check_id, str) or not re.fullmatch(r'[a-f0-9]{12}', check_id):
        raise ValueError('代码检查编号无效')
    parent = store.root / 'code-checks'
    if parent.is_symlink():
        raise ValueError('代码检查目录不能是符号链接')
    parent.mkdir(exist_ok=True)
    path = parent / check_id
    if path.is_symlink():
        raise ValueError('代码检查任务不能是符号链接')
    path.mkdir(exist_ok=True)
    return path


@contextmanager
def locked(store, check_id):
    import fcntl
    path = directory(store, check_id) / 'operation.lock'
    if path.is_symlink():
        raise ValueError('锁文件不能是符号链接')
    with path.open('a') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('此检查已有正在执行的操作') from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def get_check(store, check_id):
    _schema(store)
    if not isinstance(check_id, str) or not re.fullmatch(r'[a-f0-9]{12}', check_id):
        raise ValueError('代码检查编号无效')
    row = store.db.execute('SELECT payload FROM code_checks WHERE id=?', (check_id,)).fetchone()
    if row is None:
        raise ValueError('没有这个代码检查编号，请先执行 code-check')
    return json.loads(row[0])


def save_check(store, check):
    path = directory(store, check['id'])
    check = {**check, 'report': str(path / 'report.md')}
    with store.db:
        store.db.execute('INSERT OR REPLACE INTO code_checks VALUES(?,?,?,?,?)',
                         (check['id'], check['source'], check['status'], check['created_at'],
                          json.dumps(check, ensure_ascii=False)))
    write_json(path / 'check.json', check)
    lines = ['# 代码运行检查', '', '检查编号：' + check['id'], '状态：' + check['status'],
             '来源：' + check['source'], '', '**范围：静态检查与明确计划的受限试跑；不证明论文复现。**', '']
    source = check.get('snapshot', {})
    if source:
        lines += ['仓库 commit：' + str(source.get('commit') or '未知'),
                  '实际源码快照哈希：' + source['snapshot_hash'],
                  '快照：%s 个文件，%s 字节；省略 %s 项。省略详情见 check.json。' % (
                      len(source['files']), source['bytes'], len(source['omitted'])), '']
    analysis = check.get('analysis', {})
    lines += ['## 静态观察（不是运行结论）', '']
    for item in analysis.get('observations', []):
        lines += ['- %s：%s（%s:%s）' % (item['kind'], item['text'], item['path'], item['line'])]
    lines += ['', 'Python 源码语法检查：' + str(analysis.get('syntax', {})),
              '扫描到的依赖声明（可能包含可选/测试依赖，不等于当前入口必需）：' + ', '.join(analysis.get('dependencies', [])),
              '', '## 可选试跑计划', '']
    for index, plan in enumerate(check.get('plans', []), 1):
        lines += ['%s. %s' % (index, plan['label']), '   - 验证范围：' + plan['scope'],
                  '   - 依据：' + plan['basis'], '   - 参数：`' + json.dumps(plan['argv'], ensure_ascii=False) + '`']
    if not check.get('plans'):
        lines += ['没有确定的受支持入口；只完成静态分析，不猜测执行命令。']
    lines += ['', '## 实际运行', '']
    for run in check.get('runs', []):
        lines += ['- %s / %s：%s' % (run['id'], run['plan']['label'], run['status']),
                  '  - 命令成功：%s；输出检查通过：%s；论文复现：尚未验证。' % (
                      run.get('command_succeeded', False), run.get('output_validated', False)),
                  '  - 原因：' + str(run.get('failure') or '见运行产物'),
                  '  - 记录：' + run['record_path']]
    if not check.get('runs'):
        lines += ['尚未执行仓库代码。']
    lines += ['', *['- ' + s for s in check.get('warnings', [])]]
    if check.get('error'):
        lines += ['', '检查未完成：' + check['error']]
    (path / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return check


def inspect_source(root, manifest):
    """All findings are source observations. No import, eval or setup execution."""
    observations, dependencies, test_files, scripts = [], [], [], []
    syntax = {'checked': 0, 'errors': [], 'skipped': []}
    readmes = []
    for name in sorted(manifest['files']):
        path = root / name
        text = path.read_text(encoding='utf-8-sig')
        if Path(name).name.lower().startswith(('readme', 'experiments')) and Path(name).suffix.lower() in ('.md', '.rst', '.txt'):
            readmes.append((name, text))
        if Path(name).name in ('pyproject.toml', 'setup.cfg', 'setup.py') or Path(name).name.startswith('requirements'):
            if Path(name).name == 'pyproject.toml':
                match = re.search(r'(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)', text)
                if match:
                    declared = re.search(r'(?ms)^dependencies\s*=\s*\[(.*?)\]', match.group(1))
                    if declared:
                        dependencies.extend(re.findall(r'["\x27]([^"\x27\n]+)["\x27]', declared.group(1)))
            for line_no, line in enumerate(text.splitlines(), 1):
                if re.search(r'requires-python|python_requires|python\s*[=><]', line, re.I):
                    observations.append({'kind': 'Python版本声明', 'text': line.strip()[:300], 'path': name, 'line': line_no})
                if Path(name).name.startswith('requirements') and re.match(r'^[A-Za-z][A-Za-z0-9_.-]*(?:\[.*?\])?(?:[<>=!~].*)?$', line.strip()):
                    dependencies.append(line.strip()[:200])
        if name.endswith('.py'):
            if len(text) > 200000:
                syntax['skipped'].append(name)
                continue
            try:
                tree = ast.parse(text)
                syntax['checked'] += 1
            except (SyntaxError, ValueError, RecursionError) as e:
                syntax['errors'].append({'path': name, 'line': getattr(e, 'lineno', None), 'kind': type(e).__name__})
                continue
            if Path(name).name.startswith('test_') and 'tests' in Path(name).parts:
                test_files.append(name)
            if Path(name).name == 'setup.py':
                for node in ast.walk(tree):
                    if isinstance(node, ast.keyword) and node.arg == 'install_requires':
                        try:
                            declared = ast.literal_eval(node.value)
                            if isinstance(declared, (tuple, list)) and all(isinstance(v, str) for v in declared):
                                dependencies.extend(declared)
                        except (ValueError, TypeError, SyntaxError):
                            pass  # Dynamic setup helpers are never executed.
            if any(isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                   and isinstance(n.test.left, ast.Name) and n.test.left.id == '__name__'
                   and any(isinstance(c, ast.Constant) and c.value == '__main__' for c in n.test.comparators)
                   for n in tree.body):
                scripts.append(name)
    for name, text in readmes:
        for line_no, line in enumerate(text.splitlines(), 1):
            for kind, pattern in [('运行命令', r'\bpython[0-9.]*\s|\bpy\.test\b|\bpytest\b'),
                                  ('GPU/权重相关提及', r'\bcuda\b|\bgpu\b|model weights|checkpoint'),
                                  ('API/密钥相关提及', r'api[_ -]?key|openai|anthropic'),
                                  ('Python版本示例', r'python[= ]3\.\d+')]:
                if re.search(pattern, line, re.I):
                    observations.append({'kind': kind, 'text': line.strip()[:300], 'path': name, 'line': line_no})
            match = re.search(r'\bpython[0-9.]*\s+(?:-u\s+)?(?:\./)?([A-Za-z0-9_./-]+\.py)', line)
            if match and match.group(1) in manifest['files']:
                if match.group(1) not in scripts:
                    scripts.append(match.group(1))
    plans = []
    if 'bm25s/__init__.py' in manifest['files'] and any('bm25s.BM25(' in text for _, text in readmes):
        plans.append({'kind': 'bm25s_mini', 'label': 'BM25S 小型 CPU 检索样例',
                      'argv': ['python', '-B', '/runner/adapters.py', 'bm25s_mini'],
                      'scope': '检查索引与检索接口及结果结构；使用ResearchCheck自建3条语料，不评估论文速度或效果',
                      'basis': 'README 的 BM25/tokenize/index/retrieve 接口及 bm25s 包',
                      'contract': {'type': 'retrieval_json', 'path': 'result.json'}, 'needs': ['numpy', 'scipy', 'tqdm']})
    documented_tests = any(re.search(r'py\.test\s+tests|pytest\s+tests', text) for _, text in readmes)
    for name in test_files[:3]:
        plans.append({'kind': 'pytest', 'label': '仓库测试：' + name,
                      'argv': ['python', '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--maxfail=1', name],
                      'scope': '只运行此测试文件及其夹具；通过不代表完整论文实验正确',
                      'basis': ('README 给出的测试入口；' if documented_tests else '源码中发现测试文件，尚未运行；') + name,
                      'contract': {'type': 'pytest'}, 'needs': ['pytest', '其他依赖以实际运行结果为准']})
    for name in scripts[:3]:
        plans.append({'kind': 'help', 'label': '启动帮助：' + name,
                      'argv': ['python', '-B', name, '--help'],
                      'scope': '仅检查启动与帮助输出；部分脚本可能忽略--help，仍在完整限制内执行',
                      'basis': 'README 命令或 __main__ 入口：' + name,
                      'contract': {'type': 'nonempty_stdout'}, 'needs': ['依赖以实际运行结果为准']})
    return {'observations': observations[:100], 'dependencies': list(dict.fromkeys(dependencies))[:100],
            'syntax': syntax, 'plans': plans,
            'limits': ['静态语法按ResearchCheck当前Python解析，不等于目标Python兼容性结论。',
                       '依赖/GPU/API提及只作为来源观察，不能推断所有入口都必须使用。',
                       '快照排除了大文件、隐藏文件和部分资料；实际试跑范围以快照和计划为准。']}


def check_repository(store, source, ref=None, paper_task_id=None, progress=None):
    _schema(store)
    if not isinstance(source, str) or not source.strip() or len(source) > 2000:
        raise ValueError('请指定GitHub仓库或本地仓库目录')
    if paper_task_id is not None:
        store.get(paper_task_id)
    check_id = uuid.uuid4().hex[:12]
    folder = directory(store, check_id)
    check = {'id': check_id, 'version': VERSION, 'source': source.strip(), 'created_at': now(),
             'status': 'analyzing', 'paper_task_id': paper_task_id,
             'plans': [], 'runs': [], 'warnings': [], 'limits': dict(DEFAULT_LIMITS)}
    save_check(store, check)
    graph = StateGraph(dict)

    def acquire(state):
        if progress:
            progress('正在获取有界源码快照，不安装依赖或执行仓库代码…')
        check['snapshot'] = snapshot(source, folder / 'source', ref, progress)
        save_check(store, check)
        return {'phase': 'acquired'}

    def inspect(state):
        if progress:
            progress('正在检查依赖声明、运行入口和小型测试…')
        analysis = inspect_source(folder / 'source', check['snapshot'])
        check['analysis'] = {k: v for k, v in analysis.items() if k not in ('plans', 'limits')}
        check['plans'], check['warnings'] = analysis['plans'], analysis['limits']
        check['plan_hash'] = digest(check['plans'])
        check['status'] = 'ready' if check['plans'] else 'analysis_only'
        return {'phase': 'inspected'}

    graph.add_node('snapshot', acquire)
    graph.add_node('inspect', inspect)
    graph.add_edge(START, 'snapshot')
    graph.add_edge('snapshot', 'inspect')
    graph.add_edge('inspect', END)
    try:
        with tracing_context(enabled=False):
            graph.compile().invoke({'phase': 'created'})
    except (OSError, ValueError, TypeError, KeyError) as error:
        check.update(status='failed', error=str(error)[:500])
    return save_check(store, check)
