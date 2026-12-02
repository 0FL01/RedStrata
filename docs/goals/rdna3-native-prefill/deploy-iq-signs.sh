#!/usr/bin/env bash
# Phoenix only. Run after the release ELF passes the guarded qualification.
set -euo pipefail
code=${1:?verified main commit required}
sha=${2:?qualified binary SHA256 required}
binary=${3:?qualified strata-poly path required}
[[ $code =~ ^[0-9a-f]{40}$ && $sha =~ ^[0-9a-f]{64}$ ]]
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
tag=${code:0:12}
dst=$HOME/.local/libexec/strata/$tag-gfx1103/strata-poly
backup=$cfg.before-prefill-iq-signs-$tag
receipt=$r/rdna3-native-prefill/deploy-$tag
mkdir -- "$receipt"
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8

worker() {
    local cg p pid=''
    cg=$(systemctl --user show strata -p ControlGroup --value) || return 1
    [[ $cg == /* && $cg != / ]] || return 1
    for p in $(pgrep -U "$UID" -x strata-poly); do
        if awk -F: -v group="$cg" '$3 == group || index($3, group "/") == 1 { found = 1 } END { exit !found }' \
            "/proc/$p/cgroup"; then
            test -z "$pid" || return 1
            pid=$p
        fi
    done
    test -n "$pid" || return 1
    printf '%s\n' "$pid"
}
health() {
    "$py" -B - <<'PY'
import json
import time
from urllib.request import urlopen

for _ in range(60):
    try:
        with urlopen('http://127.0.0.1:8080/health', timeout=2) as res:
            data = json.load(res)
        if data['loaded'] and data['model'] == 'inkling-2-mini':
            print(json.dumps(data))
            break
    except (OSError, KeyError, ValueError):
        pass
    time.sleep(1)
else:
    raise SystemExit('service did not finish loading')
PY
}

systemctl --user is-active --quiet strata
health > "$receipt/prior-health.json"
prior_pid=$(worker)
prior_path=$(readlink "/proc/$prior_pid/exe")
prior_sha=$(sha256sum "/proc/$prior_pid/exe" | cut -d' ' -f1)
printf '%s  %s\n' "$prior_sha" "$prior_path" > "$receipt/prior.sha256"
printf '%s  %s\n' "$sha" "$binary" | sha256sum -c -
test ! -e "$backup"
cp --reflink=always -a -- "$cfg" "$backup"
mkdir -p "$(dirname -- "$dst")"
if [[ ! -e "$dst" ]]; then cp --reflink=always -p -- "$binary" "$dst"; fi
printf '%s  %s\n' "$sha" "$dst" | sha256sum -c -
rollback() {
    local status=$? old_pid
    if (( status != 0 )) && ! cmp -s "$backup" "$cfg"; then
        cp --reflink=always -a -- "$backup" "$cfg.rollback" && mv -f -- "$cfg.rollback" "$cfg" &&
            systemctl --user restart strata && health > "$receipt/rollback-health.json" && old_pid=$(worker) &&
            printf '%s  %s\n' "$prior_sha" "/proc/$old_pid/exe" | sha256sum -c - || {
                printf 'Rollback recovery check failed: %s\n' "$backup" >&2
                return "$status"
            }
        echo "Qualification failed; restored and verified $backup" >&2
    fi
    return "$status"
}
trap rollback EXIT
trap 'exit 143' HUP TERM INT

"$py" -B - "$cfg" "$prior_path" "$dst" <<'PY'
import json
import os
from pathlib import Path
import stat
import sys
import tempfile

p = Path(sys.argv[1])
j = json.loads(p.read_bytes())
assert Path(j['exe']).resolve() == Path(sys.argv[2]).resolve()
assert not any(s in j['args'] for s in ('--dflash2-model', '--draft-model', '--lookup-epoch'))
j['exe'] = sys.argv[3]
j.setdefault('env', {})['STRATA_RDNA3_MMQ_IQ_SIGNS'] = '1'
with tempfile.NamedTemporaryFile(mode='w', dir=p.parent, prefix=p.name + '.', delete=False) as t:
    os.fchmod(t.fileno(), stat.S_IMODE(p.stat().st_mode))
    json.dump(j, t, ensure_ascii=False, indent=2)
    t.write('\n'); t.flush(); os.fsync(t.fileno())
os.replace(t.name, p)
PY
systemctl --user restart strata
health | tee "$receipt/health.json"
pid=$(worker)
cmp "$dst" "/proc/$pid/exe"
printf '%s  %s\n' "$sha" "/proc/$pid/exe" | sha256sum -c -
readlink "/proc/$pid/exe" | tee "$receipt/live-exe"
sha256sum "/proc/$pid/exe" | tee "$receipt/live.sha256"
tr '\0' '\n' < "/proc/$pid/environ" | grep -Fx 'STRATA_RDNA3_MMQ_IQ_SIGNS=1' > "$receipt/flag"
here=$(cd "$(dirname "$0")" && pwd)
check=${PREFILL_HTTP_CHECK:-$here/../rdna3-phase2/http-check.py}
"$py" -B "$check" "$repo/docs/DETAILS.md" 4096 | tee "$receipt/http-4k.jsonl"
test "$(worker)" = "$pid"
systemctl --user is-active --quiet strata
trap - EXIT
printf 'Rollback config: %s\n' "$backup" | tee "$receipt/rollback-config"
