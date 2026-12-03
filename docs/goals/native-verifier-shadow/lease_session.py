"""Check DSpark restart after a rejected window, or price a shared DSpark SAVE at depth."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'rdna2-rnd/kvq-v3'))
from worker import Worker, read_ids


class TimedWorker(Worker):
    def gen(self, *args, **kwargs):
        self.started = time.monotonic()
        self.first = None
        ids, meta = super().gen(*args, **kwargs)
        meta['ttft_s'] = self.first
        return ids, meta

    def _line(self):
        line = super()._line()
        if line.startswith('T ') and self.first is None:
            self.first = time.monotonic() - self.started
        return line


@contextmanager
def worker(config, home, profile, frozen=False):
    home.mkdir()
    cmd = [config['exe'], *config['args'], '--serve', '--eos-ids', '200006']
    if frozen:
        cmd += ['--expert-swaps', '0']
    i = cmd.index('--expert-profile') + 1
    cmd[i] = str(home / 'profile')
    shutil.copyfile(profile, cmd[i])
    env = {k:v for k,v in os.environ.items() if not k.startswith(('STRATA_', 'LAB_'))}
    env.update(config['env'], HOME=str(home), LD_LIBRARY_PATH=':'.join(config['lib_dirs']))
    if frozen:
        env['STRATA_FREEZE_EXPERTS'] = '1'
    w = TimedWorker.__new__(TimedWorker)
    w.home = home
    with (home/'engine.log').open('w') as w.err, (home/'wire.jsonl').open('w') as w.log:
        w.p = subprocess.Popen(cmd, cwd=home, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=w.err, text=True, bufsize=1)
        try:
            while not w._line().startswith('READY '):
                pass
            yield w
        finally:
            if w.close() != 0:
                raise RuntimeError(f'worker failed: {home}')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('prefix_csv', type=Path)
    p.add_argument('tape', type=Path, help='Polaris schedule with code and logic or records prompt IDs')
    p.add_argument('--depth', type=int, default=990)
    p.add_argument('--tokens', type=int, default=96, help='output limit on the restored measurement')
    p.add_argument('--tail', type=Path, help='another schedule to find the append prompt (default: same tape)')
    p.add_argument('--case', default='code')
    p.add_argument('--restore', type=Path, help='time from an existing shared save; do not write another')
    p.add_argument('--restart-check', action='store_true', help='compare uninterrupted and restored under fixed placement')
    a = p.parse_args()
    if a.restart_check and a.restore:
        p.error('fixed placement check writes and compares an independent save')
    os.umask(0o077)
    out = a.out.resolve()
    out.mkdir()
    cfg = json.loads(a.config.read_text())
    profile = Path(cfg['args'][cfg['args'].index('--expert-profile')+1])
    prefix = read_ids(a.prefix_csv)[:a.depth]
    if len(prefix) != a.depth:
        raise ValueError('prefix shorter than requested depth')
    case = json.loads((a.tail or a.tape).read_text())['cases'][a.case]
    report = {}
    save = out/'seed.save'
    if a.restore:
        save = a.restore.resolve(strict=True)
        ids = prefix
    else:
        with worker(cfg, out/'writer', profile, frozen=a.restart_check) as w:
            ids = prefix
            if a.restart_check:
                ids = prefix + json.loads(a.tape.read_text())['cases']['code']['prompt_ids']
                emitted, meta = w.gen(ids, 96, seed=42)
                accepted, offered = map(int, meta['done'].split()[6:8])
                if not 0 < accepted < offered or len(ids) + len(emitted) - 1 <= 1030:
                    raise ValueError('test did not reject in a continuation reaching the SWA wrap')
                ids = ids + emitted[:-1]
                report['seed_decode'] = meta
            else:
                w.gen(ids, 1, seed=42)
            report['saved'] = w.save(save)
            if report['saved']['pos'] != len(ids):
                raise ValueError('save position differs from the committed prefix')
            if a.restart_check:
                # Only one decode row after the prompt. Adaptation is intentionally schedule-dependent;
                # variable W1/Wn arithmetic would not be a disk-state comparison.
                direct, meta = w.gen(ids + case['prompt_ids'], 2, seed=42)
                if meta['resume'] != len(ids):
                    raise ValueError('uninterrupted worker did not reuse the committed prefix')
                w.save(out/'direct.save')
                report.update(direct=direct, direct_meta=meta)

    if a.restore or a.restart_check:
        with worker(cfg, out/'reader', profile, frozen=a.restart_check) as w:
            report['restored'] = w.restore(save)
            if report['restored']['pos'] != len(ids):
                raise ValueError('restore position differs from the committed prefix')
            if a.restart_check:
                w.save(out/'roundtrip.save')
                report.update(seed_sha256=sha(save), roundtrip_sha256=sha(out/'roundtrip.save'))
            start = time.monotonic()
            continuation, meta = w.gen(ids + case['prompt_ids'], 2 if a.restart_check else a.tokens, seed=42)
            report.update(restored_ids=continuation, restored_meta=meta, request_s=time.monotonic()-start)
            if not len(ids)-1 <= meta['resume'] <= len(ids):
                raise ValueError('restored worker did not reuse the prefix')
            if a.restart_check:
                w.save(out/'restarted.save')
                report.update(direct_sha256=sha(out/'direct.save'), restored_sha256=sha(out/'restarted.save'))

    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    if a.restart_check and (report['seed_sha256'] != report['roundtrip_sha256'] or direct != continuation or
                            report['direct_sha256'] != report['restored_sha256']):
        raise ValueError('restart did not reproduce output IDs and committed SAVE under matched placement')


if __name__ == '__main__':
    main()
