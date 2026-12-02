#!/usr/bin/env bash
# Phoenix only, inside the shared GPU lock and the recovery-aware guard. Rollout tests rollback once.
set -euo pipefail
umask 077
mode=${1:?rollout or rollback required}
[[ $mode == rollout || $mode == rollback ]]
step=${2:-swa}
case "$step" in
    swa) checkpoint=swa-compaction; switches=(STRATA_INKLING_COMPACT_SWA) ;;
    pack) checkpoint=packed-state; switches=(STRATA_INKLING_STATE_PACK STRATA_POLY_DIRECT_STAGE) ;;
    *) exit 2 ;;
esac
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
backup=$cfg.before-$checkpoint-cf7071304157
engine=$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly
sha=287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9
py=${PYTHON:-python3}
systemctl --user is-active --quiet strata
printf '%s  %s\n' "$sha" "$engine" | sha256sum -c -

verify() {
    local setting=$1 cg pid
    systemctl --user restart strata || return 1
    "$py" -B - <<'PY' || return 1
import json
import time
from urllib.request import urlopen

deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    try:
        with urlopen('http://127.0.0.1:8080/health', timeout=2) as res:
            data = json.load(res)
        if data['loaded'] and data['model'] == 'inkling-2-mini':
            print(json.dumps(data))
            break
    except (OSError, KeyError, ValueError):
        pass
    time.sleep(0.5)
else:
    raise SystemExit('service did not finish loading')
PY
    cg=$(systemctl --user show strata -p ControlGroup --value) || return 1
    [[ $cg == /* && $cg != / ]] || return 1
    pid=$(while read -r p; do
        if [[ $(readlink "/proc/$p/exe" || :) == "$engine" ]]; then printf '%s\n' "$p"; fi
    done < "/sys/fs/cgroup$cg/cgroup.procs") || return 1
    [[ $pid =~ ^[0-9]+$ ]] || return 1
    printf '%s  %s\n' "$sha" "/proc/$pid/exe" | sha256sum -c - || return 1
    "$py" -B - "$pid" "$setting" "$step" "${switches[@]}" <<'PY' || return 1
from pathlib import Path
import sys

env = dict(s.split(b'=', 1) for s in (Path('/proc') / sys.argv[1] / 'environ').read_bytes().split(b'\0') if s)
for key in sys.argv[4:]:
    assert env.get(key.encode(), b'0') == sys.argv[2].encode(), key
for key in ('STRATA_INKLING_FLASH', 'STRATA_INKLING_FLASH_H2', 'STRATA_RDNA3_MMQ_IQ_SIGNS', 'STRATA_RDNA3_H2_PRESTAGE'):
    assert env[key.encode()] == b'1', key
if sys.argv[3] == 'pack':
    assert env[b'STRATA_INKLING_COMPACT_SWA'] == env[b'STRATA_RDNA3_UMA_EXPERTS'] == b'1'
print(f'worker={sys.argv[1]} ' + ' '.join(f'{key}={sys.argv[2]}' for key in sys.argv[4:]))
PY
    ss -H -ltn 'sport = :8080' | awk '$4 == "127.0.0.1:8080" {n++} END {exit (n != 1 || NR != 1)}'
}

restore_config() {
    cp --reflink=always -a -- "$backup" "$cfg.rollback" || return 1
    mv -f -- "$cfg.rollback" "$cfg"
}
if [[ $mode == rollback ]]; then
    restore_config
    verify 0
    exit 0
fi

test ! -e "$backup"
cp --reflink=always -a -- "$cfg" "$backup"
on_failure() {
    local status=$?
    if (( status != 0 )); then
        restore_config && verify 0 || echo 'Rollback verification failed' >&2
    fi
    return "$status"
}
trap on_failure EXIT
trap 'exit 143' HUP TERM INT

activate() {
    cmp "$cfg" "$backup"
    "$py" -B - "$cfg" "$engine" "$step" "${switches[@]}" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

p = Path(sys.argv[1])
j = json.loads(p.read_bytes())
assert j['exe'] == sys.argv[2] and j['host'] == '127.0.0.1'
env = j['env']
if sys.argv[3] == 'pack':
    assert env['STRATA_INKLING_COMPACT_SWA'] == env['STRATA_RDNA3_UMA_EXPERTS'] == '1'
for key in sys.argv[4:]:
    assert env.get(key, '0') == '0', key
    env[key] = '1'
with tempfile.NamedTemporaryFile(mode='w', dir=p.parent, prefix=p.name + '.', delete=False) as t:
    os.fchmod(t.fileno(), p.stat().st_mode & 0o777)
    json.dump(j, t, ensure_ascii=False, indent=2)
    t.write('\n'); t.flush(); os.fsync(t.fileno())
os.replace(t.name, p)
PY
    verify 1
}

activate
restore_config
verify 0
activate
"$py" -B "${PHOENIX_HTTP_CHECK:?set to rdna3-phase2/http-check.py}" "${PHOENIX_HTTP_DOC:?public prompt source}" 4096
trap - EXIT
printf 'Rollback config: %s\n' "$backup"
