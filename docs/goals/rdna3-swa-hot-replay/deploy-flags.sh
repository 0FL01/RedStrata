#!/usr/bin/env bash
# Phoenix only, inside the shared GPU lock and the recovery-aware guard. Rollout tests rollback once.
set -euo pipefail
umask 077
mode=${1:?rollout, rollback or restore-config required}
[[ $mode == rollout || $mode == rollback || $mode == restore-config ]]
step=${2:-swa}
case "$step" in
    swa) checkpoint=swa-compaction; switches=(STRATA_INKLING_COMPACT_SWA) ;;
    pack) checkpoint=packed-state; switches=(STRATA_INKLING_STATE_PACK STRATA_POLY_DIRECT_STAGE) ;;
    hot) checkpoint=hot-cache; switches=() ;;
    elf) checkpoint=final-elf; switches=() ;;
    *) exit 2 ;;
esac
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
engine=$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly
sha=287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9
backup=$cfg.before-$checkpoint-cf7071304157
candidate=$engine candidate_sha=$sha
if [[ $step == elf ]]; then
    candidate_sha=${PHOENIX_FINAL_SHA:?qualified SHA required}
    [[ $candidate_sha =~ ^[0-9a-f]{64}$ && $candidate_sha != "$sha" ]]
    backup+=-${candidate_sha:0:12}
    if [[ $mode == rollout ]]; then
        candidate=$(realpath "${PHOENIX_FINAL_ELF:?installed final ELF required}")
        [[ $candidate != "$engine" ]]
        printf '%s  %s\n' "$candidate_sha" "$candidate" | sha256sum -c -
        parity=${PHOENIX_FINAL_PARITY:?guarded parity receipts required}
        test -s "$parity/parity-sha256"
        awk -v sha="$candidate_sha" '$1 == sha {yes=1} END {exit !yes}' "$parity/input-sha256"
        for g in attend old new; do test "$(tr -d '[:space:]' < "$parity/$g.guard/stop-reasons.json")" = '[]'; done
        for f in gen.ids short1.ids short2.ids return.ids save.sve return.sve; do
            cmp "$parity/old/$f" "$parity/new/$f"
        done
    fi
fi
py=${PYTHON:-python3}
if [[ $mode == rollout ]]; then systemctl --user is-active --quiet strata; fi
printf '%s  %s\n' "$sha" "$engine" | sha256sum -c -

verify() {
    local setting=$1 cg pid expected=$engine hash=$sha
    if [[ $step == elf && $setting == 1 ]]; then expected=$candidate hash=$candidate_sha; fi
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
        if [[ $(readlink "/proc/$p/exe" || :) == "$expected" ]]; then printf '%s\n' "$p"; fi
    done < "/sys/fs/cgroup$cg/cgroup.procs") || return 1
    [[ $pid =~ ^[0-9]+$ ]] || return 1
    printf '%s  %s\n' "$hash" "/proc/$pid/exe" | sha256sum -c - || return 1
    "$py" -B - "$pid" "$setting" "$step" "${switches[@]}" <<'PY' || return 1
from pathlib import Path
import sys

env = dict(s.split(b'=', 1) for s in (Path('/proc') / sys.argv[1] / 'environ').read_bytes().split(b'\0') if s)
for key in sys.argv[4:]:
    assert env.get(key.encode(), b'0') == sys.argv[2].encode(), key
for key in ('STRATA_INKLING_FLASH', 'STRATA_INKLING_FLASH_H2', 'STRATA_RDNA3_MMQ_IQ_SIGNS', 'STRATA_RDNA3_H2_PRESTAGE'):
    assert env[key.encode()] == b'1', key
if sys.argv[3] in ('pack', 'hot', 'elf'):
    assert env[b'STRATA_INKLING_COMPACT_SWA'] == env[b'STRATA_RDNA3_UMA_EXPERTS'] == b'1'
if sys.argv[3] in ('hot', 'elf'):
    assert env[b'STRATA_INKLING_STATE_PACK'] == env[b'STRATA_POLY_DIRECT_STAGE'] == b'1'
    args = (Path('/proc') / sys.argv[1] / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    want = sys.argv[3] == 'elf' or sys.argv[2] == '1'
    assert ('--hot-cache' in args) == want
    policies = {'--conversation-cache-mib': '4096' if want else '0'}
    if want:
        policies.update({'--conversation-cache-slots': '4', '--conversation-cache-l2-mib': '2048',
                         '--conversation-cache-min-free-mib': '3584', '--swa-delta-every': '256',
                         '--prompt-cache': '8'})
    for key, value in policies.items():
        assert args.count(key) == 1 and args[args.index(key)+1] == value, key
    print(f'worker={sys.argv[1]} hot={want} ' + str(policies))
print(f'worker={sys.argv[1]} ' + ' '.join(f'{key}={sys.argv[2]}' for key in sys.argv[4:]))
PY
    ss -H -ltn 'sport = :8080' | awk '$4 == "127.0.0.1:8080" {n++} END {exit (n != 1 || NR != 1)}'
}

restore_config() {
    cp --reflink=always -a -- "$backup" "$cfg.rollback" || return 1
    mv -f -- "$cfg.rollback" "$cfg"
}
if [[ $mode == rollback || $mode == restore-config ]]; then
    restore_config
    if [[ $mode == rollback ]]; then verify 0; fi
    exit 0
fi

test ! -e "$backup"
cp --reflink=always -a -- "$cfg" "$backup"
on_failure() {
    local status=$?
    if (( status != 0 )); then
        if [[ $step == elf ]]; then
            systemctl --user stop strata || echo 'Failed to stop candidate service' >&2
            restore_config || echo 'Rollback config restore failed' >&2
        else
            restore_config && verify 0 || echo 'Rollback verification failed' >&2
        fi
    fi
    return "$status"
}
trap on_failure EXIT
trap 'exit 143' HUP TERM INT

activate() {
    cmp "$cfg" "$backup"
    "$py" -B - "$cfg" "$engine" "$candidate" "$step" "${switches[@]}" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

p = Path(sys.argv[1])
j = json.loads(p.read_bytes())
assert j['exe'] == sys.argv[2] and j['host'] == '127.0.0.1'
env = j['env']
if sys.argv[4] in ('pack', 'hot', 'elf'):
    assert env['STRATA_INKLING_COMPACT_SWA'] == env['STRATA_RDNA3_UMA_EXPERTS'] == '1'
if sys.argv[4] in ('hot', 'elf'):
    assert env['STRATA_INKLING_STATE_PACK'] == env['STRATA_POLY_DIRECT_STAGE'] == '1'
if sys.argv[4] == 'elf':
    assert '--hot-cache' in j['args']
    j['exe'] = sys.argv[3]
if sys.argv[4] == 'hot':
    args = j['args']
    assert '--hot-cache' not in args and '--no-hot-cache' not in args
    assert args.count('--conversation-cache-mib') == 1 and args[args.index('--conversation-cache-mib')+1] == '0'
    args[args.index('--conversation-cache-mib')+1] = '4096'
    for key, value in {'--conversation-cache-slots': '4', '--conversation-cache-l2-mib': '2048',
                       '--conversation-cache-min-free-mib': '3584', '--swa-delta-every': '256',
                       '--prompt-cache': '8'}.items():
        assert key not in args, key
        args += [key, value]
    args.append('--hot-cache')
for key in sys.argv[5:]:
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
if [[ $step == hot || $step == elf ]]; then
    receipt=${PHOENIX_HOT_RECEIPT:?receipt filename required}
    [[ ! -e $receipt ]]
    engine_log=$("$py" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"])' "$cfg")
    tail -n 150 "$engine_log" | grep -F 'hot session cache enabled (forced): parking 4096 MiB, L2 2048 MiB, decode delta every 256 tokens'
    "$py" -B "${PHOENIX_HOT_CHECK:?set to http-workload.py}" --base-url http://127.0.0.1:8080 \
        --sizes 4K --label production --require-success | tee "$receipt"
    "$py" -B - "$receipt" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
latest = {r.get('step'): r for r in rows}
assert latest[None]['task_passed'], latest[None]
for step in ('A.return', 'A.rollback', 'B.return'):
    assert latest[step]['reused_tokens'] >= 4000, latest[step]
PY
else
    "$py" -B "${PHOENIX_HTTP_CHECK:?set to rdna3-phase2/http-check.py}" "${PHOENIX_HTTP_DOC:?public prompt source}" 4096
fi
trap - EXIT
printf 'Rollback config: %s\n' "$backup"
