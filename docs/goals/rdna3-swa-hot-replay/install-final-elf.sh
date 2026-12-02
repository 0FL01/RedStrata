#!/usr/bin/env bash
# Usage: install-final-elf.sh UNIQUE_RECEIPT RELEASE_DIR PARITY_OR_BROWSER_DIR [elf|alias|browser]
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$r/rdna3-swa-hot/${1:?unique output name required}
release=$(realpath "${2:?clean build directory required}")
parity=$(realpath "${3:?parity directory required}")
step=${4:-elf}
[[ $step == elf || $step == alias || $step == browser ]]
guard=$release/source/rdna2-rnd/scripts/run_guarded.py
mkdir -- "$out"
cp -- "$0" "$here/"{deploy-flags.sh,http-workload.py,native-probe.py} "$out/"

rev=$(cat "$release/source-revision")
[[ $rev =~ ^[0-9a-f]{40}$ ]]
read -r sha _ < "$release/elf.sha256"
[[ $sha =~ ^[0-9a-f]{64}$ ]]
test "$(cat "$parity/service-restored")" = active
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
if [[ $step == elf ]]; then
    test -s "$parity/parity-sha256"
    for g in attend old new; do test "$(tr -d '[:space:]' < "$parity/$g.guard/stop-reasons.json")" = '[]'; done
    backup=$cfg.before-final-elf-cf7071304157-${sha:0:12}
elif [[ $step == alias ]]; then
    backup=$cfg.before-scratch-headroom-${sha:0:12}
else
    backup=$cfg.before-browser-cache-${sha:0:12}
    "$py" -B - "$parity" "$sha" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

base = Path(sys.argv[1])
label = 'ram-4g-l2-1.5g'
p = base / label
assert json.loads((base / (label + '.guard/stop-reasons.json')).read_text()) == []
cfg = json.loads((p / 'worker.json').read_text())
with open(cfg['exe'], 'rb') as exe:
    assert sha256(exe.read()).hexdigest() == sys.argv[2]
# This receipt qualifies an independent cache-policy screen, not matched alias-on physical RSS.
assert cfg['env'].get('STRATA_NO_SPILL', '0') == '0'
args = cfg['args']
for key, value in {'--conversation-cache-slots': '6', '--conversation-cache-l2-mib': '1536',
                   '--conversation-cache-mib': '4096', '--conversation-cache-min-free-mib': '6144',
                   '--swa-delta-every': '256'}.items():
    assert args.count(key) == 1 and args[args.index(key)+1] == value, key
assert json.loads((p / 'background.json').read_text())['requested_mib'] == 2048
rows = [json.loads(s) for s in (p / 'workload.jsonl').read_text().splitlines()]
summary = next(r for r in rows if r['type'] == 'summary')
assert summary['target_tokens'] == 32768 and summary['task_passed'] and summary['totals']['passed'] == 11
assert summary['totals']['reused_tokens'] >= 229785
samples = (json.loads(s) for s in (p / 'samples.jsonl').open())
first, last = next(samples), next(samples)
for last in samples:
    pass
assert 0 <= last['write_bytes'] - first['write_bytes'] <= 1024**2
PY
fi
destination=$HOME/.local/libexec/strata/${rev:0:12}-gfx1103/strata-poly
export PHOENIX_FINAL_ELF=$destination PHOENIX_FINAL_SHA=$sha PHOENIX_FINAL_PARITY=$parity
export POLYSTRATA_HIPCC="$rocm/bin/hipcc" PYTHON="$py" PHOENIX_HOT_CHECK="$out/http-workload.py"
size=4k
if [[ $step == browser ]]; then size=8k; fi
export PHOENIX_HOT_RECEIPT="$out/production-$size.jsonl"

exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
test ! -e "$backup"
printf '%s  %s\n' "$sha" "$release/build/strata-poly" | sha256sum -c -
if [[ $step == elf && ! -e $destination ]]; then
    mkdir -p "$(dirname "$destination")"
    install -m 0755 "$release/build/strata-poly" "$destination.next"
    mv -T -- "$destination.next" "$destination"
fi
if "$py" -B "$guard" --output "$out/rollout.guard" -- bash "$out/deploy-flags.sh" rollout "$step"; then
    grep -E 'OK$|hot=|hot session cache enabled|^\{"type": "summary"|^alias |Rollback config' "$out/rollout.guard/command.log"
elif [[ -e $backup ]]; then
    # A final guard failure can occur after the inner rollout command has exited successfully.
    # Restore the config even if the device is not healthy enough to restart immediately.
    systemctl --user stop strata || echo 'Failed to stop candidate service' >&2
    bash "$out/deploy-flags.sh" restore-config "$step"
    "$py" -B "$guard" --output "$out/recovery.guard" -- bash "$out/deploy-flags.sh" rollback "$step" || \
        printf 'Old config restored; service restart needs a passing GPU guard.\n' >&2
    exit 1
else
    exit 1
fi
