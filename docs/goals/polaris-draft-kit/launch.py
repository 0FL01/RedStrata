"""Run the patched Polaris server on loopback. Use run_guarded.py from the repo root."""

import argparse
import json
import os
from pathlib import Path

from compare import (LAB_PROFILES, LOOPBACK, add_polaris_options, check_polaris_options,
                     clean_env, polaris_cmd, polaris_settings, ranked_hot, write_receipt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('name', help='new output directory name under RUN')
    ap.add_argument('--profile', choices=LAB_PROFILES, default='lab')
    add_polaris_options(ap)
    a = ap.parse_args()
    check_polaris_options(ap, a)
    if a.seed_profile and a.profile != 'structured':
        ap.error('--seed-profile needs --profile structured')
    if not a.name or a.name in {'.', '..'} or Path(a.name).name != a.name:
        ap.error('name must be a single directory name')

    try:
        cfg = json.loads(a.config.read_text())
        args = cfg['args']
        model = Path(args[args.index('--model') + 1]).expanduser().resolve()
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        ap.error('could not read --model from the installed config')
    if not model.is_file():
        ap.error(f'target GGUF is not a local file: {model}')

    run = a.run.resolve()
    exe = run / 'lab-build/bin/llama-server'
    if not exe.is_file() or not os.access(exe, os.X_OK):
        ap.error(f'build the separate lab binary first: {exe}')
    os.umask(0o077)
    out = run / a.name
    out.mkdir()
    cmd = polaris_cmd(run, True, model, a.port, a.cache_mib, profile=a.profile, draft_k=a.draft_k,
                      hot=ranked_hot(cfg, out) if a.seed_profile else None)
    cmd += ['--alias', 'polaris-lab', '--jinja', '--no-ui']
    settings = polaris_settings(a.profile)
    env = clean_env() | settings
    write_receipt(out, cmd, settings)
    print(f'{a.profile}: http://{LOOPBACK}:{a.port} (startup and requests: {out / "engine.log"})', flush=True)
    os.chdir(out)
    with (out / 'engine.log').open('w') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.execve(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
