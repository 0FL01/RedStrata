#!/usr/bin/env bash
# abba.sh TAG PLEN NEW SDK_A BIN_A SDK_B BIN_B [engine args]; EA / EB = per-arm env (K=V ...), XA / XB = per-arm engine args.
set -euo pipefail
M=$HOME/.cache/opencode-tmp/opencode/polystrata-runs/rocm102-migration
TAG=$1 P=$2 N=$3 SA=$4 BA=$5 SB=$6 BB=$7; shift 7
run() { local leg=$1 sdk=$2 bin=$3 envs=$4 xa=$5; shift 5; env $envs bash "$M/tools/run.sh" "$TAG-$P-$leg" "$sdk" "$bin" "$P" "$N" "$@" $xa > /dev/null; }
run A1 "$SA" "$BA" "${EA:-}" "${XA:-}" "$@"; run B1 "$SB" "$BB" "${EB:-}" "${XB:-}" "$@"; run B2 "$SB" "$BB" "${EB:-}" "${XB:-}" "$@"; run A2 "$SA" "$BA" "${EA:-}" "${XA:-}" "$@"
for r in A1 B1 B2 A2; do d=$M/runs/$TAG-$P-$r/e
  printf "%s %s | %s | %s | %s | IDs=%s | libs=%s | bin=%s\n" "$r" \
    "$(grep -m1 '^token timing' $d/stderr.txt | sed 's/token timing: //')" \
    "$(grep -m1 '^prompt ' $d/stderr.txt | grep -oE 'prompt [0-9]+ tokens [0-9.]+ tok/s')" \
    "$(grep -oE '[0-9]+ of 3072' $d/stderr.txt | head -1)" \
    "$(grep -E '^decode' $d/energy.txt | grep -oE '[0-9.]+ J/token')" \
    "$(sha256sum < $d/ids.txt | cut -c1-12)" \
    "$(grep -E 'libamdhip64|libhsa-runtime|librocblas' $d/maps.txt | grep -oE 'rocm(713|102)' | sort -u | tr '\n' ',')" \
    "$(cut -c1-16 $M/runs/$TAG-$P-$r/bin.sha256 2>/dev/null)"
done
