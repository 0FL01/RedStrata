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
    alias) checkpoint=scratch-headroom; switches=(STRATA_INKLING_SCRATCH_ALIAS) ;;
    browser) checkpoint=browser-cache; switches=() ;;
    *) exit 2 ;;
esac
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
engine=$HOME/.local/libexec/strata/cf7071304157-gfx1103/strata-poly
sha=287fd03b8c45781e71ee1b71195df7be507e48fde6eb200136f5f6a6012a31d9
backup=$cfg.before-$checkpoint-cf7071304157
candidate=$engine candidate_sha=$sha
py=${PYTHON:-python3}

wait_ready() {
    "$py" -B - <<'PY'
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
}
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
if [[ $step == alias ]]; then
    engine=$(realpath "${PHOENIX_FINAL_ELF:?installed final ELF required}")
    sha=${PHOENIX_FINAL_SHA:?qualified SHA required}
    [[ $sha =~ ^[0-9a-f]{64}$ ]]
    candidate=$engine candidate_sha=$sha
    backup=$cfg.before-$checkpoint-${sha:0:12}
    if [[ $mode == rollout ]]; then
        parity=${PHOENIX_FINAL_PARITY:?guarded headroom receipts required}
        [[ $(cat "$parity/qualified") == headroom-v1 ]]
        awk -v sha="$sha" '$1 == sha {yes=1} END {exit !yes}' "$parity/input-sha256"
        for g in A B; do test "$(tr -d '[:space:]' < "$parity/$g.guard/stop-reasons.json")" = '[]'; done
        cmp "$parity/A/gen.ids" "$parity/B/gen.ids"
        cmp "$parity/A/save.sve" "$parity/B/save.sve"
        sha256sum -c "$parity/input-sha256"
        systemctl --user is-active --quiet strata
        # A previous guarded benchmark may just have started the unit (Type=simple).
        wait_ready
        live_cg=$(systemctl --user show strata -p ControlGroup --value)
        [[ $live_cg == /* && $live_cg != / ]]
        live_pid=$(while read -r p; do
            if [[ $(readlink "/proc/$p/exe" || :) == "$engine" ]]; then printf '%s\n' "$p"; fi
        done < "/sys/fs/cgroup$live_cg/cgroup.procs")
        [[ $live_pid =~ ^[0-9]+$ ]] || { echo 'Expected one live rebuilt worker in the unit' >&2; exit 1; }
        printf '%s  %s\n' "$sha" "/proc/$live_pid/exe" | sha256sum -c -
        "${PYTHON:-python3}" -B - "$parity" "$cfg" "$engine" "$live_pid" "$sha" <<'PY'
import json
from pathlib import Path
import sys

cfg = json.loads(Path(sys.argv[2]).read_bytes())
assert cfg['exe'] == sys.argv[3], 'qualify and deploy the rebuilt worker before activating scratch alias'
args = cfg['args']
worker = Path('/proc') / sys.argv[4]
live = (worker / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
for source in (args, live):
    for key, value in {'--vram-reserve-mib': '3072', '--conversation-cache-mib': '4096',
                       '--conversation-cache-l2-mib': '2048', '--conversation-cache-slots': '4',
                       '--conversation-cache-min-free-mib': '3584', '--max-context': '200000',
                       '--prompt-cache': '8', '--swa-delta-every': '256', '--prompt-batch': '2048'}.items():
        assert source.count(key) == 1 and source[source.index(key)+1] == value, key
    assert '--hot-cache' in source and '--no-hot-cache' not in source
env = dict(s.split(b'=', 1) for s in (worker / 'environ').read_bytes().split(b'\0') if s)
for key in ('STRATA_INKLING_SCRATCH_ALIAS', 'STRATA_INKLING_FUND_EXPERTS'):
    assert cfg['env'].get(key, '0') == '0', key
    assert env.get(key.encode(), b'0') == b'0', key

parity = Path(sys.argv[1])
inputs = [line.split(maxsplit=1) for line in (parity / 'input-sha256').read_text().splitlines()]
measured_elf, = [name for sha, name in inputs if sha == sys.argv[5]]

def arm(label):
    path = parity / label
    args = json.loads((path / 'argv.json').read_text())
    assert Path(args[0]).resolve() == Path(measured_elf).resolve(), args[0]
    for key, value in {'--vram-reserve-mib': '3072' if label == 'A' else '3474', '--cpu-share': '0',
                       '--max-context': '200000', '--prompt-batch': '2048', '--conversation-cache-mib': '0'}.items():
        # The private driver appends overrides; the last occurrence is the effective worker argument.
        assert [args[i+1] for i, x in enumerate(args) if x == key][-1] == value, key
    assert ('STRATA_INKLING_SCRATCH_ALIAS=1:' in (path / 'stderr').read_text()) == (label == 'B')
    return json.loads((path / 'result.json').read_text())
a, b = map(arm, 'AB')
assert a['info']['context'] == b['info']['context'] == '200000'
assert a['info']['expert_slots'] == b['info']['expert_slots'] == '2670'
assert a['gen']['expert_hits'] == b['gen']['expert_hits']
assert a['gen']['outputs'] == b['gen']['outputs'] == 64
assert a['gen']['fresh'] == b['gen']['fresh'] == 4096
assert a['gen']['reused'] == b['gen']['reused'] == 0

def gtt(r):
    return int(r['gen']['end']['drm'][0]['drm-resident-gtt'].split()[0])
assert gtt(a) - gtt(b) == 402 * 1024
PY
    fi
fi
if [[ $step == browser ]]; then
    engine=$(realpath "${PHOENIX_FINAL_ELF:?installed final ELF required}")
    sha=${PHOENIX_FINAL_SHA:?qualified SHA required}
    [[ $sha =~ ^[0-9a-f]{64}$ ]]
    candidate=$engine candidate_sha=$sha
    backup=$cfg.before-$checkpoint-${sha:0:12}
fi
if [[ $mode == rollout ]]; then systemctl --user is-active --quiet strata; fi
printf '%s  %s\n' "$sha" "$engine" | sha256sum -c -

alias_sample() {
    local setting=$1 phase=$2 receipt=${PHOENIX_HOT_RECEIPT:?receipt filename required} pid=$3
    "$py" -B - "$pid" "$cfg" "$(dirname "$0")/native-probe.py" "$phase" > "$receipt.$setting.$phase.json" <<'PY'
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

cfg = json.loads(Path(sys.argv[2]).read_bytes())
pid = int(sys.argv[1])
assert (Path('/proc') / str(pid) / 'exe').resolve() == Path(cfg['exe'])
spec = importlib.util.spec_from_file_location('probe', sys.argv[3])
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
data = probe.metrics(pid)
if sys.argv[4] == 'after':
    def gtt(sample):
        return [r.get('drm-resident-gtt') for r in sample['drm']]
    # Native DONE precedes trim() and parked-blob release. Record a quiescent sample, not the DONE edge.
    stable = 0
    for _ in range(20):
        time.sleep(0.2)
        previous, data = data, probe.metrics(pid)
        stable = stable + 1 if gtt(previous) == gtt(data) else 0
        if stable == 3:
            break
    data['resident_gtt_settled'] = stable == 3
with open(cfg['log'], 'rb') as log:
    log.seek(max(0, log.seek(0, 2) - 65536))
    suffix = log.read().decode(errors='replace')
load = list(re.finditer(r'loaded in .*?; (\d+) of \d+ routed experts in VRAM', suffix))[-1]
data['expert_slots_at_load'] = int(load[1])
changes = re.findall(r'the expert cache \d+ -> (\d+) experts', suffix[load.end():])
data['expert_slots_last_logged'] = int(changes[-1]) if changes else data['expert_slots_at_load']
print(json.dumps(data))
PY
}

verify() {
    local setting=$1 cg pid expected=$engine hash=$sha
    if [[ $step == elf && $setting == 1 ]]; then expected=$candidate hash=$candidate_sha; fi
    if [[ ${2:-restart} == restart ]]; then systemctl --user restart strata || return 1; fi
    wait_ready || return 1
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
if sys.argv[3] in ('pack', 'hot', 'elf', 'alias', 'browser'):
    assert env[b'STRATA_INKLING_COMPACT_SWA'] == env[b'STRATA_RDNA3_UMA_EXPERTS'] == b'1'
if sys.argv[3] in ('hot', 'elf', 'alias', 'browser'):
    assert env[b'STRATA_INKLING_STATE_PACK'] == env[b'STRATA_POLY_DIRECT_STAGE'] == b'1'
    args = (Path('/proc') / sys.argv[1] / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    want = sys.argv[3] in ('elf', 'alias', 'browser') or sys.argv[2] == '1'
    assert ('--hot-cache' in args) == want
    policies = {'--conversation-cache-mib': '4096' if want else '0'}
    if want:
        policies.update({'--conversation-cache-slots': '4', '--conversation-cache-l2-mib': '2048',
                         '--conversation-cache-min-free-mib': '3584', '--swa-delta-every': '256',
                         '--prompt-cache': '8'})
    if sys.argv[3] == 'alias':
        assert env.get(b'STRATA_INKLING_FUND_EXPERTS', b'0') == b'0'
        policies.update({'--vram-reserve-mib': '3474' if sys.argv[2] == '1' else '3072',
                         '--max-context': '200000', '--prompt-batch': '2048'})
    if sys.argv[3] == 'browser':
        assert env[b'STRATA_INKLING_SCRATCH_ALIAS'] == b'1' and env.get(b'STRATA_INKLING_FUND_EXPERTS', b'0') == b'0'
        assert env.get(b'STRATA_NO_SPILL', b'0') == b'0'
        policies.update({'--vram-reserve-mib': '3474', '--max-context': '200000', '--prompt-batch': '2048'})
        if sys.argv[2] == '1':
            policies.update({'--conversation-cache-slots': '6', '--conversation-cache-l2-mib': '1536',
                             '--conversation-cache-min-free-mib': '6144'})
    for key, value in policies.items():
        assert args.count(key) == 1 and args[args.index(key)+1] == value, key
    print(f'worker={sys.argv[1]} hot={want} ' + str(policies))
print(f'worker={sys.argv[1]} ' + ' '.join(f'{key}={sys.argv[2]}' for key in sys.argv[4:]))
PY
    if [[ $step == alias && $mode == rollout ]]; then
        printf '%s\n' "$pid" > "$PHOENIX_HOT_RECEIPT.$setting.pid"
        alias_sample "$setting" ready "$pid" || return 1
    fi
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

if [[ $step == browser ]]; then verify 0 current; fi
test ! -e "$backup"
cp --reflink=always -a -- "$cfg" "$backup"
on_failure() {
    local status=$?
    if (( status != 0 )); then
        if [[ $step == elf || $step == alias || $step == browser ]]; then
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
if sys.argv[4] in ('pack', 'hot', 'elf', 'alias', 'browser'):
    assert env['STRATA_INKLING_COMPACT_SWA'] == env['STRATA_RDNA3_UMA_EXPERTS'] == '1'
if sys.argv[4] in ('hot', 'elf', 'alias', 'browser'):
    assert env['STRATA_INKLING_STATE_PACK'] == env['STRATA_POLY_DIRECT_STAGE'] == '1'
if sys.argv[4] == 'elf':
    assert '--hot-cache' in j['args']
    j['exe'] = sys.argv[3]
if sys.argv[4] == 'alias':
    args = j['args']
    assert '--hot-cache' in args and env.get('STRATA_INKLING_FUND_EXPERTS', '0') == '0'
    i = args.index('--vram-reserve-mib')
    assert args.count('--vram-reserve-mib') == 1 and args[i+1] == '3072'
    args[i+1] = '3474'
if sys.argv[4] == 'browser':
    args = j['args']
    assert '--hot-cache' in args and '--no-hot-cache' not in args
    assert env['STRATA_INKLING_SCRATCH_ALIAS'] == '1' and env.get('STRATA_INKLING_FUND_EXPERTS', '0') == '0'
    assert env.get('STRATA_NO_SPILL', '0') == '0'
    for key, old, new in (('--conversation-cache-slots', '4', '6'),
                          ('--conversation-cache-l2-mib', '2048', '1536'),
                          ('--conversation-cache-min-free-mib', '3584', '6144')):
        i = args.index(key)
        assert args.count(key) == 1 and args[i+1] == old, key
        args[i+1] = new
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

check_hot() {
    local out=$1 engine_log l2=2048 size=4K
    if [[ $step == browser ]]; then l2=1536 size=8K; fi
    [[ ! -e $out ]]
    engine_log=$("$py" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"])' "$cfg")
    tail -n 150 "$engine_log" | grep -F "hot session cache enabled (forced): parking 4096 MiB, L2 $l2 MiB, decode delta every 256 tokens"
    "$py" -B "${PHOENIX_HOT_CHECK:?set to http-workload.py}" --base-url http://127.0.0.1:8080 \
        --sizes "$size" --label production --require-success > "$out"
    "$py" -B - "$out" "$step" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
latest = {r.get('step'): r for r in rows}
assert latest[None]['task_passed'], latest[None]
for step in ('A.return', 'A.rollback', 'B.return'):
    assert latest[step]['reused_tokens'] >= 4000, latest[step]
if sys.argv[2] == 'browser':
    assert latest['B.return']['fresh_tokens'] <= 64, latest['B.return']
print(json.dumps(latest[None]))
PY
}

activate
restore_config
verify 0
if [[ $step == alias ]]; then
    receipt=${PHOENIX_HOT_RECEIPT:?receipt filename required}
    check_hot "$receipt.before-alias"
    alias_sample 0 after "$(cat "$receipt.0.pid")"
fi
activate
if [[ $step == hot || $step == elf || $step == alias || $step == browser ]]; then
    receipt=${PHOENIX_HOT_RECEIPT:?receipt filename required}
    check_hot "$receipt"
    if [[ $step == alias ]]; then
        alias_sample 1 after "$(cat "$receipt.1.pid")"
        "$py" -B - "$receipt" <<'PY'
import json
from pathlib import Path
import sys

base = sys.argv[1]

def sample(arm, where):
    r = json.loads(Path(f'{base}.{arm}.{where}.json').read_text())
    assert len(r['drm']) == 1, r['drm']
    return (r['expert_slots_at_load'], r['expert_slots_last_logged'],
            int(r['drm'][0]['drm-resident-gtt'].split()[0]), r.get('resident_gtt_settled', True))

def shape(file):
    rows = (json.loads(s) for s in Path(file).read_text().splitlines())
    return [tuple(r[k] for k in ('step', 'prompt_tokens', 'reused_tokens', 'fresh_tokens', 'output_tokens'))
            for r in rows if r.get('step')]

for where in ('ready', 'after'):
    a, b = [sample(arm, where) for arm in (0, 1)]
    saved_mib = (a[2] - b[2]) / 1024
    if where == 'ready':
        assert a[0] == b[0] == 2670 and a[1] == b[1] and saved_mib >= 375, (where, a, b)
        print(f'alias ready: {a[0]} resident at load, {saved_mib:.1f} MiB lower resident GTT')
    elif a[3] and b[3] and a[1] == b[1] and shape(base + '.before-alias') == shape(base):
        print(f'alias after (matched receipt shapes): {a[1]} experts last logged, {saved_mib:.1f} MiB lower resident GTT')
    else:
        print(f'alias after: independent live GTT samples {a[2]/1024:.1f}/{b[2]/1024:.1f} MiB; '
              'not a paired memory claim (use native fixed tape)')
PY
    fi
else
    "$py" -B "${PHOENIX_HTTP_CHECK:?set to rdna3-phase2/http-check.py}" "${PHOENIX_HTTP_DOC:?public prompt source}" 4096
fi
trap - EXIT
printf 'Rollback config: %s\n' "$backup"
