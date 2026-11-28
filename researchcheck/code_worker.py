"""Trusted container entry point. Standard library only; no host execution path."""
import base64
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import time


def verify_environment(limits):
    """Fail closed before touching repository code if the limits are absent."""
    names = os.listdir('/sys/class/net')
    if os.getuid() == 0 or 'lo' not in names:
        raise ValueError('需要非root用户和禁网网络命名空间')
    for name in names:
        interface = Path('/sys/class/net') / name
        # Linux may expose DOWN tunnel devices and bonding_masters even with
        # --network=none. Only loopback may be UP; capabilities remain zero.
        if name != 'lo' and interface.is_dir() and int((interface / 'flags').read_text().strip(), 16) & 1:
            raise ValueError('出现已启用的非loopback网络接口')
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    if int(status.get('CapEff', '1').strip(), 16) != 0 or status.get('NoNewPrivs', '').strip() != '1':
        raise ValueError('缺少能力移除或no-new-privileges')
    mounts = {parts[1]: parts[3].split(',') for line in Path('/proc/mounts').read_text().splitlines()
              if len(parts := line.split()) >= 4}
    if any('ro' not in mounts.get(path, []) for path in ('/', '/input', '/runner')):
        raise ValueError('根文件系统或输入不是只读挂载')
    for path, maximum in [('/scratch', limits['scratch_mb']), ('/tmp', 32), ('/dev/shm', 16)]:
        fs = os.statvfs(path)
        if fs.f_blocks * fs.f_frsize > maximum * 1024 * 1024:
            raise ValueError('可写空间未受到预期大小限制：' + path)
    # This release deliberately requires cgroup v2 rather than claiming an
    # untested fallback for engines that cannot expose enforced limits.
    cgroup = Path('/sys/fs/cgroup')
    memory = int((cgroup / 'memory.max').read_text())
    if memory <= 0 or memory > limits['memory_mb'] * 1024 * 1024:
        raise ValueError('内存上限未生效')
    if int((cgroup / 'memory.swap.max').read_text()) != 0:
        raise ValueError('swap未禁用')
    pids = int((cgroup / 'pids.max').read_text())
    if not 1 <= pids <= 64:
        raise ValueError('进程数上限未生效')
    quota, period = map(int, (cgroup / 'cpu.max').read_text().split())
    if quota <= 0 or period <= 0 or quota / period > limits['cpus'] + 0.00001:
        raise ValueError('CPU上限未生效')


def execute(argv, cwd, limits):
    env = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': '/scratch/home', 'TMPDIR': '/tmp',
           'LANG': 'C.UTF-8', 'PYTHONPATH': str(cwd) + ':' + str(cwd / 'src'),
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'RESEARCHCHECK_OUTPUT': '/scratch/output'}
    command = [sys.executable, *argv[1:]]
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + limits['timeout_seconds']
    data, failure = bytearray(), None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while selector.get_map():
            if time.monotonic() >= deadline:
                failure = 'timeout'
                break
            for key, _ in selector.select(0.1):
                chunk = os.read(key.fd, 8192)
                if not chunk:
                    selector.unregister(key.fd)
                    continue
                available = limits['log_bytes'] - len(data)
                data.extend(chunk[:max(0, available)])
                if len(chunk) > available:
                    failure = 'log_limit'
                    break
            if failure:
                break
        if not failure:
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                failure = 'timeout'
    finally:
        # Also stop descendants that outlive a nominally successful parent.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)
        selector.close()
        process.stdout.close()
    return {'exit_code': process.returncode, 'failure': failure,
            'log': data.decode('utf-8', errors='replace')}


def artifact(root, relative, maximum):
    path = root
    for part in Path(relative).parts:
        if part in ('..', '/'):
            raise ValueError('output_path')
        path = path / part
        if path.is_symlink():
            raise ValueError('output_symlink')
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
        raise ValueError('output_size_or_type')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as f:
        raw = f.read(maximum + 1)
    if len(raw) > maximum:
        raise ValueError('output_size')
    return base64.b64encode(raw).decode('ascii')


def main():
    spec = json.loads(Path('/runner/spec.json').read_text())
    try:
        verify_environment(spec['limits'])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({'worker_version': 1, 'exit_code': 126, 'failure': 'sandbox_preflight',
                          'log': '隔离环境自检未通过：' + str(error)[:400],
                          'artifacts': {}, 'sandbox_verified': False, 'child_started': False}))
        return
    root = Path('/scratch')
    (root / 'home').mkdir()
    output = root / 'output'
    output.mkdir()
    workspace = root / 'workspace'
    shutil.copytree('/input', workspace, copy_function=shutil.copyfile)
    result = execute(spec['plan']['argv'], workspace, spec['limits'])
    result.update(worker_version=1, sandbox_verified=True, child_started=True,
                  environment={'python': platform.python_version(),
                  'platform': platform.system(), 'packages': {}}, artifacts={})
    for package in ('numpy', 'scipy', 'pytest', 'jinja2', 'tqdm', 'pydantic'):
        try:
            result['environment']['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result['environment']['packages'][package] = None
    contract = spec['plan']['contract']
    if contract.get('path'):
        try:
            result['artifacts'][contract['path']] = artifact(output, contract['path'], spec['limits']['artifact_bytes'])
        except (ValueError, OSError):
            result['artifact_error'] = 'missing_or_invalid_output'
    # Child output is captured, not streamed as trusted worker protocol.
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
