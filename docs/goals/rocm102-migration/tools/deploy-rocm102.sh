#!/usr/bin/env bash
# deploy-rocm102.sh OUT: guarded production rollout of the qualified ROCm 10.2 worker on phoenix-nxm.
# Holds the common GPU lock; session check on 7.13 (pre), install-rocm102.py (rolls back on its own failures),
# session check on 10.2 (post: RESTORE of the 7.13-made session, equal turn, warm continuation); rolls back to the
# saved 7.13 config if post fails. Existing sessions and caches are not touched; the check adds one new slot file.
set -euo pipefail
out=$(realpath -m "${1:?}"); mkdir "$out"
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; M=$R/rocm102-migration
py=$HOME/ai/agent-frameworks/RedStrata/.venv/bin/python
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
name=rocm102-check-$(date +%Y%m%d-%H%M%S).sve
exec 8>"$R/rdna3-prefill-next/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata || { systemctl --user start strata; "$py" -B "$R/rdna3-uma-recon/ready.py"; }
"$py" -B "$M/tools/http_session.py" pre "$out/session" "$name" > "$out/pre.log" 2>&1
# run_guarded's HIP health probe needs the guard's own environment (guard-v2.sh sources paths.sh: 7.13 hipcc and its
# LD_LIBRARY_PATH). Only the monitor and installer see it; the service gets its environment from systemd and lib_dirs.
( source "$R/rdna3-780m/paths.sh"; export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
  "$py" -B "$R/phoenix-uma-native/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/guard" -- \
    "$py" -B "$M/tools/install-rocm102.py" "$M" "$out/install" ) > "$out/install.log" 2>&1
if ! "$py" -B "$M/tools/http_session.py" post "$out/session" "$name" > "$out/post.log" 2>&1 \
   || ! grep -q '"restored_turn2_equal": true' "$out/post.log"; then
    echo "post-deploy session check failed: rolling back to 7.13" | tee "$out/ROLLED_BACK"
    install -m 600 "$out/install/original.json" "$cfg.rollback-next" && mv "$cfg.rollback-next" "$cfg"
    systemctl --user restart strata; "$py" -B "$R/rdna3-uma-recon/ready.py"
    exit 1
fi
cg=$(systemctl --user show -p ControlGroup --value strata)
while read -r p; do exe=$(readlink "/proc/$p/exe" || :); [[ $exe == */strata-poly ]] && {
    sha256sum "$exe" > "$out/live.sha256"; grep -oE '/[^ ]*\.so[^ ]*' "/proc/$p/maps" | grep -E 'rocm|hip|hsa' | sort -u > "$out/live.maps"
    tr '\0' '\n' < "/proc/$p/environ" | grep -E '^STRATA_PHOENIX' | sort > "$out/live.flags"; }; done < "/sys/fs/cgroup$cg/cgroup.procs"
echo DEPLOYED > "$out/DONE"
