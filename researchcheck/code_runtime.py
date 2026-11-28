"""Bounded external-code smoke runner. No host fallback, no writable host mount."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import uuid

from .code_check import DEFAULT_LIMITS, directory, get_check, locked, save_check
from .code_sources import relative_name, verify_snapshot
from .execution import _bounded_process
from .models import digest, now
from .report import write_json

IMAGE = 'researchcheck-smoke:py311-v1'
DOCKERFILE = '''FROM public.ecr.aws/docker/library/python:3.11-slim
RUN python -m pip install --no-cache-dir --only-binary=:all: numpy==2.2.6 scipy==1.15.3 pytest==8.4.2 Jinja2==3.1.6 tqdm==4.67.1 pydantic==2.12.5
'''
RUNTIME_VERSION = digest({'dockerfile': DOCKERFILE, 'policy': 'tmpfs-no-host-writes-v1'})


def _env():
    # Only trusted Docker CLI gets its configuration location; repo receives
    # none of these host settings and no inherited LLM, AWS or proxy credentials.
    paths = ['/usr/local/bin', '/opt/homebrew/bin', '/usr/bin', '/bin', str(Path.home() / '.docker/bin')]
    docker = docker_binary()
    if docker:
        paths.insert(0, str(Path(docker).resolve().parent))
    return {'PATH': os.pathsep.join(paths), 'HOME': str(Path.home()),
            'LANG': 'C.UTF-8'}


def _control(docker, args):
    return subprocess.run([docker, *args], env=_env(), capture_output=True,
                          timeout=10, check=True).stdout


def docker_binary():
    found = shutil.which('docker')
    if found:
        return found
    for path in (Path('/Applications/Docker.app/Contents/Resources/bin/docker'),
                 Path.home() / 'Applications/Docker.app/Contents/Resources/bin/docker',
                 Path.home() / '.docker/bin/docker'):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def runtime_status():
    docker = docker_binary()
    if not docker:
        return {'available': False, 'reason': '未安装Docker；尚未执行仓库代码。',
                'next': '安装并启动 Docker Desktop：https://docs.docker.com/desktop/setup/install/mac-install/'}
    try:
        endpoint = json.loads(_control(docker, ['context', 'inspect', '--format', '{{json .Endpoints.docker.Host}}']))
        if not isinstance(endpoint, str) or not endpoint.startswith('unix://'):
            return {'available': False, 'reason': '只允许本机Unix socket Docker上下文，拒绝远端执行。'}
        info = json.loads(_control(docker, ['info', '--format', '{{json .OSType}}']))
        if info != 'linux':
            return {'available': False, 'reason': '需要Linux容器引擎。'}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {'available': False, 'reason': 'Docker未启动、上下文不可用或无法访问，请先启动Docker Desktop。'}
    try:
        value = json.loads(_control(docker, ['image', 'inspect', IMAGE, '--format',
                            '{"id":{{json .Id}},"policy":{{json (index .Config.Labels "org.researchcheck.runtime")}}}']))
        if value.get('policy') != RUNTIME_VERSION or not re.fullmatch(r'sha256:[a-f0-9]{64}', value.get('id', '')):
            raise ValueError('runtime policy')
        return {'available': True, 'docker': docker, 'image': IMAGE, 'image_id': value['id'],
                'policy': RUNTIME_VERSION}
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return {'available': False, 'docker_ready': True, 'reason': '受控运行镜像尚未准备或版本已变化。',
                'next': '运行 python -m researchcheck code-env --prepare，或在助手输入“准备代码运行环境”。'}


def prepare_runtime(store):
    status = runtime_status()
    if status.get('available') or not status.get('docker_ready'):
        return status
    docker = docker_binary()
    # Build only this trusted context, never a repository's Dockerfile/setup.py.
    folder = store.root / 'code-runtime'
    if folder.is_symlink():
        raise ValueError('运行环境目录不能是符号链接')
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='trusted-build-', dir=folder) as temporary:
        path = Path(temporary)
        (path / 'Dockerfile').write_text(DOCKERFILE + '\nLABEL org.researchcheck.runtime="' + RUNTIME_VERSION + '"\n')
        result = _bounded_process([docker, 'build', '--memory', '2g', '--tag', IMAGE, str(path)],
                                  path, _env(), folder / 'build.log', 600)
    if result['exit_code'] != 0 or result['failure']:
        return {'available': False, 'reason': '受控镜像准备未完成；查看 code-runtime/build.log。',
                'build_result': result}
    return runtime_status()


def validate_limits(changes=None):
    limits = {**DEFAULT_LIMITS, **(changes or {})}
    if set(limits) != set(DEFAULT_LIMITS):
        raise ValueError('不支持的运行限制字段')
    for key, low, high in [('timeout_seconds', 5, 600), ('memory_mb', 256, 4096),
                           ('scratch_mb', 32, 256), ('log_bytes', 1024, 65536),
                           ('artifact_bytes', 1024, 131072)]:
        if type(limits[key]) is not int or not low <= limits[key] <= high:
            raise ValueError(key + ' 超出支持范围')
    if type(limits['cpus']) not in (int, float) or not math.isfinite(limits['cpus']) or not 0.1 <= limits['cpus'] <= 2:
        raise ValueError('CPU限制必须为0.1～2')
    if limits['scratch_mb'] + 32 + 16 > limits['memory_mb']:
        raise ValueError('内存预算必须覆盖可写工作区与临时目录预算')
    return limits


def validate_plan(plan, manifest):
    argv = plan.get('argv')
    kind = plan.get('kind')
    if kind == 'bm25s_mini':
        expected = ['python', '-B', '/runner/adapters.py', 'bm25s_mini']
        contract = {'type': 'retrieval_json', 'path': 'result.json'}
        if 'bm25s/__init__.py' not in manifest['files']:
            raise ValueError('适配器缺少对应源码')
    elif kind == 'pytest':
        if not isinstance(argv, list) or not argv:
            raise ValueError('测试计划参数无效')
        target = argv[-1]
        relative_name(target)
        if target not in manifest['files'] or target.startswith('-') or not Path(target).name.startswith('test_') or not target.endswith('.py'):
            raise ValueError('测试文件不在源码快照中')
        expected = ['python', '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--maxfail=1', target]
        contract = {'type': 'pytest'}
    elif kind == 'help':
        if not isinstance(argv, list) or len(argv) != 4:
            raise ValueError('帮助入口参数无效')
        target = argv[2]
        relative_name(target)
        if target not in manifest['files'] or not target.endswith('.py') or target.startswith('-'):
            raise ValueError('入口不在源码快照中')
        expected = ['python', '-B', target, '--help']
        contract = {'type': 'nonempty_stdout'}
    else:
        raise ValueError('不支持的执行计划；不执行任意shell命令')
    if argv != expected or plan.get('contract') != contract:
        raise ValueError('计划命令或输出要求被修改，请重新检查')


def docker_command(runtime, name, source, runner, scratch_mb, memory_mb, cpus):
    mounts = [(source, '/input'), (runner, '/runner')]
    for path, _ in mounts:
        if any(c in str(path) for c in (',', '\n', '\r')):
            raise ValueError('运行路径包含不支持的分隔符')
    command = [runtime['docker'], 'run', '--name', name, '--pull=never', '--init',
               '--network', 'none', '--read-only', '--cap-drop', 'ALL',
               '--security-opt', 'no-new-privileges', '--pids-limit', '64',
               '--memory', '%sm' % memory_mb, '--memory-swap', '%sm' % memory_mb,
               '--cpus', str(cpus), '--user', '65534:65534', '--log-driver', 'none',
               '--shm-size', '16m',
               '--ulimit', 'core=0', '--ulimit', 'nofile=128:128',
               '--tmpfs', '/scratch:rw,nosuid,nodev,size=%sm,mode=1777' % scratch_mb,
               '--tmpfs', '/tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777']
    for path, target in mounts:
        command += ['--mount', 'type=bind,src=%s,dst=%s,readonly' % (path, target)]
    return command + [runtime['image_id'], 'python', '-I', '-B', '/runner/worker.py']


def check_output(plan, result, artifact_raw):
    if result.get('exit_code') != 0 or result.get('failure'):
        return False, '执行未正常完成'
    contract = plan['contract']['type']
    if contract == 'nonempty_stdout':
        return bool(result.get('log', '').strip()), '启动帮助需要非空输出；不证明完整运行'
    if contract == 'pytest':
        match = re.search(r'\b([1-9][0-9]*) passed\b', result.get('log', ''))
        return bool(match), '仅根据该仓库测试与pytest结果检查；不是独立科研正确性证明'
    try:
        payload = json.loads(artifact_raw['result.json'])
        ids, scores = payload['retrieved_ids'], payload['scores']
        valid = (payload['adapter'] == 'bm25s_mini' and payload['corpus_size'] == 3
                 and payload['query_count'] == 1 and len(ids) == len(scores) == 1
                 and len(ids[0]) == len(scores[0]) == 2 and len(set(ids[0])) == 2
                 and all(type(i) is int and 0 <= i < 3 for i in ids[0])
                 and ids[0][0] == 0 and all(type(s) in (int, float) and math.isfinite(s) for s in scores[0]))
        return valid, '自建微型语料的接口、形状与首条结果检查；不是论文指标复现'
    except (ValueError, TypeError, KeyError, IndexError):
        return False, '未获得符合约定的result.json'


def failure_reason(result):
    """Classify observed failures; never infer that the entire paper is broken."""
    if result.get('failure') == 'timeout':
        return 'timeout', '超过本次时间预算，未自动重试。'
    if result.get('failure') == 'log_limit':
        return 'log_limit', '日志超过本次上限，已停止此入口。'
    log = result.get('log', '')
    for pattern, kind, reason in [
        (r'ModuleNotFoundError|ImportError', 'dependency', '当前受控镜像缺少依赖或接口不兼容；未自动执行仓库安装脚本。'),
        (r'FileNotFoundError', 'missing_input', '运行入口缺少文件；核查数据路径及快照省略项。'),
        (r'No space left on device', 'storage_limit', '有大小上限的临时空间不足。'),
        (r'CUDA.*(?:error|not|unavailable)|no NVIDIA driver', 'gpu_requirement', '此入口需要当前CPU环境未提供的GPU/CUDA能力。'),
        (r'(?:API.?key|api_key).*(?:missing|required|not set)', 'credentials', '此入口需要API凭证；本版不向仓库提供宿主密钥。'),
        (r'Network is unreachable|Name or service not known|ConnectionError', 'network', '试跑网络被禁用，联网入口尚未验证。'),
    ]:
        if re.search(pattern, log, re.I):
            return kind, reason
    return 'execution', '此入口未正常完成，查看stdout.log；不据此判断整个仓库不可用。'


def run_check(store, check_id, plan_number=1, limits=None, retry=False, progress=None):
    with locked(store, check_id):
        check = get_check(store, check_id)
        if check.get('plan_hash') != digest(check.get('plans')):
            raise ValueError('执行计划身份已变化，请重新检查')
        if type(plan_number) is not int or not 1 <= plan_number <= len(check['plans']):
            raise ValueError('请选择报告中存在的计划编号')
        plan = check['plans'][plan_number - 1]
        validate_plan(plan, check['snapshot'])
        limits = validate_limits(limits)
        folder = directory(store, check_id)
        verify_snapshot(folder / 'source', check['snapshot'])
        runtime = runtime_status()
        identity = digest({'snapshot': check['snapshot']['snapshot_hash'], 'plan': plan,
                           'limits': limits, 'runtime': runtime.get('image_id'), 'policy': RUNTIME_VERSION,
                           'runner': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           'worker': hashlib.sha256(Path(__file__).with_name('code_worker.py').read_bytes()).hexdigest(),
                           'adapters': hashlib.sha256(Path(__file__).with_name('code_adapters.py').read_bytes()).hexdigest()})
        matching = [r for r in check['runs'] if r.get('input_hash') == identity]
        if matching and not retry and matching[-1]['status'] in ('running', 'passed', 'failed'):
            if matching[-1]['status'] == 'passed':
                record = matching[-1]
                for artifact in record.get('artifacts', []):
                    path = Path(artifact['path'])
                    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != artifact['sha256']:
                        raise ValueError('已有运行产物缺失或变化，拒绝复用；可明确重试')
                return {**record, 'cached': True}
            raise ValueError('此前执行失败或中断，不自动重跑；请明确使用 --retry，保留旧记录')
        run_id = uuid.uuid4().hex[:12]
        run_folder = folder / ('run-' + run_id)
        run_folder.mkdir()
        record = {'id': run_id, 'check_id': check_id, 'input_hash': identity, 'plan': plan,
                  'limits': limits, 'started_at': now(), 'status': 'running',
                  'command_succeeded': False, 'output_validated': False, 'sample_passed': False,
                  'paper_reproduced': None, 'paper_reproduction_status': 'not_verified',
                  'failure': None, 'runtime': runtime, 'artifacts': [],
                  'record_path': str(run_folder / 'run.json'), 'usage': {'model_calls': 0, 'api_cost': 0}}
        check['runs'].append(record)
        check['status'] = 'running'
        save_check(store, check)
        name = 'researchcheck-' + run_id
        try:
            if not runtime['available']:
                record.update(status='blocked', failure=runtime['reason'])
                return record
            runner = run_folder / 'runner'
            runner.mkdir()
            for source, target in [('code_worker.py', 'worker.py'), ('code_adapters.py', 'adapters.py')]:
                shutil.copyfile(Path(__file__).with_name(source), runner / target)
            write_json(runner / 'spec.json', {'plan': plan, 'limits': limits})
            command = docker_command(runtime, name, folder / 'source', runner,
                                     limits['scratch_mb'], limits['memory_mb'], limits['cpus'])
            record['command'] = command
            record['environment_scope'] = 'pinned image ID; no host credentials; network disabled; writable storage only bounded tmpfs'
            if progress:
                progress('正在容器中试跑，最长%s秒；源码只读挂载，可写空间有硬上限…' % limits['timeout_seconds'])
            result = _bounded_process(command, run_folder, _env(), run_folder / 'protocol.log', limits['timeout_seconds'] + 15)
            if result['failure'] or result['exit_code'] != 0:
                record.update(status='failed', failure=result['failure'] or '容器启动、运行或资源限制导致退出，见protocol.log',
                              container_exit_code=result['exit_code'])
                return record
            payload = json.loads((run_folder / 'protocol.log').read_text())
            if (not isinstance(payload, dict) or payload.get('worker_version') != 1
                    or type(payload.get('exit_code')) is not int or not isinstance(payload.get('log'), str)
                    or not isinstance(payload.get('artifacts'), dict)):
                raise ValueError('容器未返回有效的受控执行记录')
            (run_folder / 'stdout.log').write_text(payload['log'])
            record['sandbox_verified'] = payload.get('sandbox_verified') is True
            if not record['sandbox_verified']:
                record.update(status='blocked', failure_kind='sandbox_preflight',
                              failure='隔离环境自检未通过，仓库代码未执行；查看stdout.log。')
                return record
            record.update(exit_code=payload['exit_code'], environment=payload.get('environment'),
                          command_succeeded=payload['exit_code'] == 0 and not payload.get('failure'))
            raw_artifacts = {}
            allowed = {plan['contract']['path']} if plan['contract'].get('path') else set()
            if set(payload['artifacts']) - allowed:
                raise ValueError('容器返回了计划之外的文件')
            for path, encoded in payload['artifacts'].items():
                relative_name(path)
                raw = base64.b64decode(encoded, validate=True)
                if len(raw) > limits['artifact_bytes']:
                    raise ValueError('输出文件超过预算')
                output = run_folder / path
                output.write_bytes(raw)
                raw_artifacts[path] = raw
                record['artifacts'].append({'path': str(output), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
            passed, explanation = check_output(plan, payload, raw_artifacts)
            record.update(output_validated=passed, sample_passed=passed, explanation=explanation,
                          status='passed' if passed else 'failed', failure=payload.get('failure') or (None if passed else explanation))
            if not record['command_succeeded']:
                record['failure_kind'], record['failure'] = failure_reason(payload)
            elif not passed:
                record['failure_kind'] = 'output_contract'
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
            record.update(status='failed', failure='运行或输出检查未完成：' + type(error).__name__)
        finally:
            if runtime.get('available'):
                try:
                    _control(runtime['docker'], ['rm', '-f', name])
                except (OSError, subprocess.SubprocessError):
                    record['cleanup_warning'] = '容器清理未确认，请检查 docker ps -a；未自动删除镜像或其他容器。'
            for path in (run_folder / 'stdout.log', run_folder / 'protocol.log'):
                if path.is_file():
                    record['artifacts'].append({'path': str(path), 'bytes': path.stat().st_size,
                                               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            record['ended_at'] = now()
            write_json(run_folder / 'run.json', record)
            check['status'] = record['status']
            save_check(store, check)
        return record
