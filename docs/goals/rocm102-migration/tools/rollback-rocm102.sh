#!/usr/bin/env bash
# rollback-rocm102.sh OUT: restore the 7.13 production config that install-rocm102.py saved, restart, check the SHA.
set -euo pipefail
out=$(realpath "${1:?}"); cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
exec 8>"$R/rdna3-prefill-next/gpu.lock"; flock -x 8
install -m 600 "$out/original.json" "$cfg.rollback-next" && mv "$cfg.rollback-next" "$cfg"
systemctl --user restart strata
"$HOME/ai/agent-frameworks/RedStrata/.venv/bin/python" -B "$R/rdna3-uma-recon/ready.py"
cg=$(systemctl --user show -p ControlGroup --value strata)
while read -r p; do exe=$(readlink "/proc/$p/exe" || :); [[ $exe == */strata-poly ]] && sha256sum "$exe"; done < "/sys/fs/cgroup$cg/cgroup.procs"
