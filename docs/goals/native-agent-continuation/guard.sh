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
worker() {
    local cg p exe; cg=$(systemctl --user show -p ControlGroup --value strata)
    while read -r p; do exe=$(readlink "/proc/$p/exe" || :); [[ $exe != */strata-poly ]] || echo "$p"; done <"/sys/fs/cgroup$cg/cgroup.procs"
}
pid=$(worker); [[ $pid =~ ^[0-9]+$ ]]
export PHX_ARGV=$("$py" -c 'import json,sys; print(json.dumps(open(sys.argv[1],"rb").read().decode().rstrip("\0").split("\0")))' "/proc/$pid/cmdline")
sha256sum "/proc/$pid/exe" > "$out/live.sha"
while IFS= read -rd '' v; do if [[ ($v == STRATA_* && $v != STRATA_API_KEY=*) || $v == DEBUG_HIP_DYNAMIC_QUEUES=* ]]; then export "$v"; fi; done < "/proc/$pid/environ"
guard=$R/phoenix-uma-native/source/rdna2-rnd/scripts/run_guarded.py
restore() { rc=$?; trap - EXIT; systemctl --user start strata; "$py" -B "$R/rdna3-uma-recon/ready.py";
    sha256sum "/proc/$(worker)/exe" > "$out/restored.sha"; cmp <(cut -d' ' -f1 "$out/live.sha") <(cut -d' ' -f1 "$out/restored.sha"); exit "$rc"; }
trap restore EXIT; trap 'exit 143' HUP TERM INT
systemctl --user stop strata
"$py" -B "$guard" --output "$out/guard" -- timeout --kill-after=20s "${PHX_DEADLINE:-3600}s" "$@"
