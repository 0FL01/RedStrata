"""Read-only per-case source and networkless CPU worker; no model shell/argv."""

import hashlib
import os
import re
import resource
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .strict import dumps, exact, loads

MAX_FILE = 32768
WORD = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}')
PYTHON = '/usr/bin/python3'
BWRAP = '/usr/bin/bwrap'
CPP = '/usr/bin/g++'

# Trusted code only. Candidate code sees arguments, never expected answers.
_PY_RUN = '''
import importlib, json, sys
sys.path.insert(0, '/work')
entry, = sys.argv[1:]
args = json.load(sys.stdin)
result = importlib.import_module(entry).probe(*args)
print(json.dumps(result, allow_nan=False, separators=(',', ':')))
'''
_SYNTAX = '''
import pathlib, sys
for name in sys.argv[1:]:
    p = pathlib.Path(name)
    compile(p.read_bytes(), name, 'exec')
'''
_CPP_RUN = '''
import subprocess, sys
entry, = sys.argv[1:]
rc = subprocess.call(['/usr/bin/g++', '-std=c++17', '-Wall', '-Wextra', '-pedantic-errors', entry, '-o', '/tmp/probe'])
if rc:
    raise SystemExit(60)
raise SystemExit(subprocess.call(['/tmp/probe']))
'''


class IsolationError(RuntimeError):
    pass


def digest(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


class Workspace:
    def __init__(self, base):
        self.base = dict(base)
        self.temp = None
        self.fd = None

    def __enter__(self):
        self.temp = tempfile.TemporaryDirectory(prefix='agentops-case-')
        self.path = self.temp.name
        self.fd = os.open(self.path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name, value in self.base.items():
                if not WORD.fullmatch(name) or name in ('.', '..'):
                    raise ValueError(f'not a safe fixture path: {name}')
                self._replace(name, value)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.temp.cleanup()

    def _replace(self, name, value):
        data = value.encode('utf-8')
        if len(data) > MAX_FILE or '\x00' in value:
            raise ValueError('invalid source bytes')
        fd, tmp = tempfile.mkstemp(prefix='.write-', dir=self.path)
        temporary = os.path.basename(tmp)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
            os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=self.fd)
            except FileNotFoundError:
                pass

    def read(self, name):
        if name not in self.base:
            raise ValueError('path_not_allowed')
        with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd), 'rb') as f:
            fs = os.fstat(f.fileno())
            if not stat.S_ISREG(fs.st_mode) or fs.st_nlink != 1 or fs.st_size > MAX_FILE:
                raise IsolationError('workspace path is not a bounded regular file')
            data = f.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise IsolationError('workspace file exceeded size limit')
        return data.decode('utf-8')

    def snapshot(self):
        # Btrfs can return the directory's open-time view on the first readdir of
        # an fd opened before fixture creation. Reopen relative to the pinned
        # directory, never by its pathname, to enumerate a fresh view.
        fd = os.open('.', os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.fd)
        try:
            if set(os.listdir(fd)) != self.base.keys():
                raise IsolationError('unexpected workspace paths')
        finally:
            os.close(fd)
        return {k: self.read(k) for k in sorted(self.base)}

    def replace(self, name, value):
        self.read(name)
        self._replace(name, value)

    def edit(self, name, old, new):
        data = self.read(name)
        offset = data.find(old)
        # Also reject overlapping duplicate matches.
        if offset < 0 or data.find(old, offset + 1) >= 0:
            raise ValueError('edit_match_count')
        self._replace(name, data[:offset] + new + data[offset + len(old):])


@dataclass
class Result:
    exit_status: int
    duration_ms: float
    stdout: str
    stderr: str


def _limit_process():
    # The worker is launched serially; no threads in the runner during fork.
    for key, n in ((resource.RLIMIT_AS, 768 << 20), (resource.RLIMIT_FSIZE, 2 << 20),
                   (resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, 5), (resource.RLIMIT_NOFILE, 64),
                   (resource.RLIMIT_NPROC, 8192)):
        _, hard = resource.getrlimit(key)
        n = min(n, hard) if hard != resource.RLIM_INFINITY else n
        resource.setrlimit(key, (n, n))


def worker(work, argv, stdin='', timeout=8):
    cmd = [BWRAP, '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent', '--new-session',
           '--cap-drop', 'ALL', '--ro-bind', '/usr', '/usr', '--dev', '/dev',
           '--size', str(32 << 20), '--tmpfs', '/tmp', '--ro-bind', work.path, '/work', '--chdir', '/work']
    for folder in ('bin', 'lib', 'lib64'):
        p = Path('/') / folder
        if p.is_symlink():
            cmd += ['--symlink', os.readlink(p), str(p)]
        elif p.exists():
            cmd += ['--ro-bind', str(p), str(p)]
    # Some distros redirect the compiler's linker through /etc/alternatives.
    # Recreate just this symlink; never mount the host /etc directory.
    if Path('/usr/bin/ld').is_symlink() and os.readlink('/usr/bin/ld') == '/etc/alternatives/ld':
        linker = Path('/usr/bin/ld').resolve()
        if linker.is_relative_to('/usr'):
            cmd += ['--symlink', str(linker), '/etc/alternatives/ld']
    cmd += ['--', *argv]
    started = time.monotonic()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                              env={'PATH':'/usr/bin:/bin', 'LANG':'C.UTF-8', 'HOME':'/tmp', 'TMPDIR':'/tmp'},
                              start_new_session=True, preexec_fn=_limit_process) as proc:
            try:
                proc.communicate(stdin.encode(), timeout=max(0.01, timeout))
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                rc = 124
        stdout.seek(0)
        stderr.seek(0)
        return Result(rc, (time.monotonic() - started) * 1000,
                      stdout.read(32768).decode('utf-8', errors='replace'),
                      stderr.read(32768).decode('utf-8', errors='replace'))


def probe_isolation(needs_cpp=False):
    if not os.access(BWRAP, os.X_OK) or not os.access(PYTHON, os.X_OK):
        raise IsolationError('requires system Python and Linux bubblewrap; no unconfined fallback')
    if needs_cpp and not os.access(CPP, os.X_OK):
        raise IsolationError('C++ cases require /usr/bin/g++ with C++17 support')
    with Workspace({'marker.py':'# read-only\n'}) as work:
        probe = '''
import os, pathlib, socket
assert os.geteuid() != 0
assert '/work' == os.getcwd()
assert not any(pathlib.Path(p).exists() for p in ['/proc', '/sys', '/home', '/dev/kfd', '/dev/dri'])
assert pathlib.Path('marker.py').read_text() == '# read-only\\n'
try:
    pathlib.Path('marker.py').write_text('unexpected')
except OSError:
    pass
else:
    raise RuntimeError('workspace is writable')
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
    try:
        udp.connect(('192.0.2.1', 9))
    except OSError:
        pass
    else:
        raise RuntimeError('unexpected network route')
'''
        result = worker(work, [PYTHON, '-IB', '-c', probe])
        if result.exit_status:
            raise IsolationError(f'bubblewrap confinement probe failed: {result.stderr[-600:]}')


def run_checks(task, work, checks, deadline=None, *, diagnostics=False):
    """Use a fresh worker per assertion. Compare typed output in trusted parent."""
    started = time.monotonic()

    def run(argv, inp=''):
        left = 8 if deadline is None else min(8, deadline - time.monotonic())
        if left <= 0:
            return Result(124, 0, '', 'case deadline')
        r = worker(work, argv, inp, left)
        if r.stderr.startswith('bwrap:') and r.exit_status != 0:
            raise IsolationError(r.stderr[:500])
        return r

    cpp = task.entry.endswith('.cpp')
    syntax = None if cpp else run([PYTHON, '-IB', '-c', _SYNTAX, *sorted(work.base)])
    syntax_ok = syntax is None or syntax.exit_status == 0
    rows = []
    for check in checks:
        if syntax is not None and not syntax_ok:
            result = syntax
        elif cpp:
            samples, width = check.args
            inp = ' '.join(map(str, [len(samples), width, *samples])) + '\n'
            result = run([PYTHON, '-IB', '-c', _CPP_RUN, task.entry], inp)
            if result.exit_status == 60:
                syntax_ok = False
        else:
            result = run([PYTHON, '-IB', '-c', _PY_RUN, task.entry[:-3]], dumps(check.args))
        actual = None
        ok = False
        if result.exit_status == 0:
            try:
                actual = [int(n) for n in result.stdout.split()] if cpp else loads(result.stdout)
                ok = exact(actual, check.expected)
            except ValueError:
                pass
        row = {'id':check.id, 'pass':ok, 'exit_status':result.exit_status, 'duration_ms':result.duration_ms}
        if diagnostics and not ok:
            row['args'] = check.args
            row['expected'] = check.expected
            row['output'] = (result.stdout + result.stderr)[:1200]
        rows.append(row)
    work.snapshot()
    return {'syntax_ok':syntax_ok, 'exit_status':0 if syntax_ok and all(row['pass'] for row in rows) else 1,
            'duration_ms':(time.monotonic() - started) * 1000, 'checks':rows}
