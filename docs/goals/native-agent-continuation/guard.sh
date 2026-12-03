#!/usr/bin/env bash
# On phoenix-nxm: bash guard.sh NEW-RECEIPT command [args ...]. Never persist private service config.
set -euo pipefail
umask 077
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$R/rdna3-780m/paths.sh"
export R rocm model POLYSTRATA_HIPCC="$rocm/bin/hipcc"
out=${1:?}; shift; mkdir "$out"
exec 8>"$R/rdna3-prefill-next/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
pid=$(pgrep -P "$(pgrep -of '^.venv/bin/python serve/server.py --engine strata')" -x strata-poly)
export PHX_ARGV=$("$py" -c 'import json,sys; print(json.dumps(open(sys.argv[1],"rb").read().decode().rstrip("\0").split("\0")))' "/proc/$pid/cmdline")
sha256sum "/proc/$pid/exe" > "$out/live.sha"
while IFS= read -rd '' v; do if [[ $v == STRATA_* || $v == DEBUG_HIP_DYNAMIC_QUEUES=* ]]; then export "$v"; fi; done < "/proc/$pid/environ"
restore() { rc=$?; trap - EXIT; systemctl --user start strata; "$py" -B "$R/rdna3-uma-recon/ready.py"; exit "$rc"; }
trap restore EXIT; trap 'exit 143' HUP TERM INT
systemctl --user stop strata
"$py" -B "$R/phoenix-uma-native/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/guard" -- "$@"
