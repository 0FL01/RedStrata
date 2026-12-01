#!/usr/bin/env bash
# On phoenix-nxm, after the Phase 2 service checks end.
set -euo pipefail
source ~/.cache/opencode-tmp/opencode/polystrata-runs/rdna3-780m/paths.sh
run=${scratch%/*}/rdna3-dflash2-followup
build=$run/gfx1103
probe=$build/strata-poly
prompt=${scratch%/*}/redstrata-recon/prompt-4096.ids
df=$model_dir/DFlash2/Inkling-2-Mini-DFlash2-Q4_K-mixed.gguf
leg=$run/${1:-run1}
mkdir "$leg"
export DEBUG_HIP_DYNAMIC_QUEUES=0 STRATA_INKLING_FLASH=1 STRATA_INKLING_DECODE=1
export STRATA_INKLING_NORM_Q8=1 STRATA_INKLING_TAIL_MOE=1 STRATA_INKLING_ROUTE_DUAL=1 STRATA_RDNA3_UMA_EXPERTS=1
export STRATA_RDNA3_Q2_0_MMQ=1 STRATA_RDNA3_MMQ_ADAPTIVE=1
systemctl --user is-active --quiet strata
trap 'systemctl --user start strata' EXIT
trap 'exit 143' HUP TERM INT
systemctl --user stop strata
for k in 0 1; do
    DIV_AT=4096 DIV_TAPE="$leg/k$k.dvt1" \
        "$py" "$scratch/gpu_guard.py" "$leg/k$k.guard" timeout --kill-after=15s 4m "$probe" \
        --model "$model" --dflash2-model "$df" --window 4 --draft-max "$k" \
        --max-context 200000 --prompt-batch 2048 --vram-reserve-mib 3072 --expert-swaps 0 --threads 8 --kv q8_0 \
        --temperature 0 --lookup 0 --tokens - --max-new 8 --top-probs 8 \
        --follow 16,13,20,198517,13,198,12,197033 < "$prompt"
done
