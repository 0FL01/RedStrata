#!/usr/bin/env bash
set -euo pipefail; umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; g=$r/phoenix-uma-native
source "$r/rdna3-780m/paths.sh"; export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
out=$g/${1:?unique receipt}; elf=$(realpath "${2:?qualified binary}"); mkdir "$out"
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8; systemctl --user is-active --quiet strata
rollback(){ rc=$?; trap - EXIT; if (( rc )) && [[ -f $out/original.json ]] && ! cmp -s "$out/original.json" "$cfg"; then
    cp -p "$out/original.json" "$cfg.rollback"; mv -T "$cfg.rollback" "$cfg"; systemctl --user restart strata; "$py" "$r/rdna3-uma-recon/ready.py"
fi; exit "$rc"; }; trap rollback EXIT; trap 'exit 143' HUP TERM INT
"$py" "$g/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/deploy.guard" -- "$py" -B "$g/promote.py" "$g" "$elf" "$out"
