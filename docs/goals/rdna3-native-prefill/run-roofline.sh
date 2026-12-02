#!/usr/bin/env bash
set -euo pipefail
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
old=$r/rdna3-prefill-next
out=$r/rdna3-native-prefill/${1:?unique output name required}
here=$(cd "$(dirname "$0")" && pwd)
w=$r/zen4-cooperative
mkdir -- "$out"
cp --reflink=always "$here/roofline.hip" "$out/"
"$rocm/llvm/bin/clang++" -x hip -O3 -std=c++20 --offload-arch=gfx1103 "$out/roofline.hip" -o "$out/probe"
sha256sum "$out/probe" "$out/roofline.hip" > "$out/input-sha256"
export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
exec 8>"$old/gpu.lock"; flock -x 8
systemctl --user is-active --quiet strata
restore_service() {
    local status=$?
    systemctl --user start strata || return 1
    systemctl --user is-active strata > "$out/service-restored"
    return "$status"
}
trap restore_service EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
cat /sys/firmware/acpi/platform_profile > "$out/platform-profile"
tuned-adm active >> "$out/platform-profile"
guard=$w/source/rdna2-rnd/scripts/run_guarded.py
"$py" -B "$guard" --output "$out/roofline.guard" -- timeout --kill-after=15s 90s "$out/probe"
cat "$out/roofline.guard/command.log"
