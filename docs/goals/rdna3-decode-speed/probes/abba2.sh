#!/usr/bin/env bash
# Generic ABBA: abba2.sh TAG PROMPT N BIN_A BIN_B [extra args]; env EA / EB for per-arm env (space-separated K=V)
set -euo pipefail
cd ~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-decode-speed
TAG=$1 P=$2 N=$3 BA=$4 BB=$5; shift 5
run() { local leg=$1 bin=$2 envs=$3; shift 3; env $envs bash tools/decode.sh "$TAG-$P-$leg" "$bin" "$P" "$N" "$@" >/dev/null; }
run A1 "$BA" "${EA:-}" "$@"; run B1 "$BB" "${EB:-}" "$@"; run B2 "$BB" "${EB:-}" "$@"; run A2 "$BA" "${EA:-}" "$@"
for r in A1 B1 B2 A2; do d=runs/$TAG-$P-$r; printf "%s %s | %s | IDs=%s\n" "$r" "$(grep -m1 '^token timing' $d/stderr.txt | sed 's/token timing: first [0-9.]* ms, //')" "$(grep -m1 'routed experts in VRAM' $d/stderr.txt | grep -oE '[0-9]+ of 3072')" "$(sha256sum < $d/ids.txt | cut -c1-12)"; done
