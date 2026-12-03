#!/usr/bin/env bash
# On Phoenix: bash run.sh NEW_DIR CANDIDATE_ELF switch|chat|append|fresh|profile [legs...]
# A = original installed, O = candidate flag off, D = lifecycle, P = prefill pilot.
set -euo pipefail; umask 077
R=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
G=$R/phoenix-uma-native; D=$R/rdna3-uma-recon; source "$R/rdna3-780m/paths.sh"
out=$G/${1:?}; candidate=$(realpath "${2:?}"); kind=${3:?}; shift 3
stock=$(cat "$D/production.path"); sha256sum -c "$D/production.sha"; mkdir "$out"
sha256sum "$stock" "$candidate" > "$out/binaries.sha"
while IFS= read -r v; do export "$v"; done < "$D/live.env"
export STRATA_HIP_SMALL_GEMM_2X2=1 POLYSTRATA_HIPCC="$rocm/bin/hipcc" PYTHONPATH="$G/source"
guard=$G/source/rdna2-rnd/scripts/run_guarded.py; p=$R/rdna3-780m/prompt-65536.ids; sve=$R/rdna3-exact-engine/whole2/long/prefix.sve
exec 8>"$R/rdna3-prefill-next/gpu.lock"; flock -x 8; systemctl --user is-active --quiet strata
restore(){ rc=$?; trap - EXIT; systemctl --user start strata; "$py" -B "$D/ready.py"; systemctl --user is-active strata > "$out/service-restored"; exit "$rc"; }; trap restore EXIT; trap 'exit 143' HUP TERM INT
systemctl --user stop strata
for leg do
    bin=$candidate; export STRATA_RDNA3_UMA_LIFECYCLE=0 PHOENIX_UMA_PREFILL=0 PHOENIX_UMA_PREFILL_TRACE=0 PHOENIX_UMA_PACK=0
    case $leg in A*) bin=$stock;; O*) :;; B*) export PHOENIX_UMA_PACK=1;; D*|M*) export STRATA_RDNA3_UMA_LIFECYCLE=1;; P*|T*) export STRATA_RDNA3_UMA_LIFECYCLE=1 PHOENIX_UMA_PREFILL=1;; S*) export STRATA_RDNA3_UMA_LIFECYCLE=1 PHOENIX_UMA_PREFILL=staged;; K*|H*) export STRATA_RDNA3_UMA_LIFECYCLE=1 PHOENIX_UMA_PACK=1;; *) exit 2;; esac
    export STRATA_RDNA3_UMA_PACK=$PHOENIX_UMA_PACK
    export STRATA_INKLING_UMA_ELASTIC_L2=0
    if [[ $leg == *elastic* ]]; then export STRATA_INKLING_UMA_ELASTIC_L2=1; fi
    if [[ $leg == T* ]]; then export PHOENIX_UMA_PREFILL_TRACE=1; fi
    extra=(--vram-reserve-mib 3474 --cpu-share 0); probe=("$py" -B "$D/native-probe.py" "$bin" "$model" "$p" "$out/$leg" --sample-ms 200)
    # Negative control: no resident slots, W1 can use the entire registered file but MMQ still stages.
    if [[ $leg == M* || $leg == K* ]]; then extra=(--vram-reserve-mib 16384 --cpu-share 0 --ram-experts-mib -1); fi
    if [[ ${PHOENIX_W1:-0} == 1 ]]; then extra+=(--window 1); fi
    export PHOENIX_W1_HOT_MIB=0
    unset PHOENIX_GOAL_PROFILE_PATH
    case $leg in P1024*|P2048*)
        export PHOENIX_W1_HOT_MIB=${leg:1:4}
        export PHOENIX_GOAL_PROFILE_PATH="$out/$leg.counts"
        cp --reflink=always "$G/hot-train-01/counts" "$PHOENIX_GOAL_PROFILE_PATH"; extra+=(--expert-profile "$PHOENIX_GOAL_PROFILE_PATH");;
    esac
    seconds=360
    case $kind in
        train)
            "$py" - "$R/rdna3-swa-hot/p3-opencode-32k-01/opencode/native-ids.jsonl" "$out/train.ids" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]; p,=[x['prompt'] for x in rows if len(x['prompt'])==957]; Path(sys.argv[2]).write_text(','.join(map(str,p)))
PY
            cmd=("$py" -B "$D/native-probe.py" "$bin" "$model" "$out/train.ids" "$out/$leg" --context 200000 --outputs 32 --engine-extra "${extra[@]}" --expert-profile "$out/counts");;
        deep64|deep128|deep198) case $kind in deep64) depth=64k;; deep128) depth=128k;; deep198) depth=near198k;; esac; seconds=3600
            cmd=("$py" -B "$G/deep.py" "$G" "$bin" "$model" "$out/$leg" "$depth");;
        live64|chat128|live128|chat198|live198|split198) depth=128k; size=131072; prep=$G/deep-128-receipt/A
            case $kind in live64) depth=64k; size=65536; prep=$G/deep-64-receipt/A;; *198) depth=near198k; size=198000; prep=$G/deep-198-receipt/A;; esac
            cp --reflink=always "$D/native-probe.py" "$out/native-probe.py"; sed "s/31000 < len(prefix) < 34000/len(prefix) == $size/" "$D/agent-chat.py" > "$out/deep-chat.py"
            if [[ $kind == live* ]]; then sed -i "s/,'--cpu-share','0'//" "$out/deep-chat.py"; fi
            if [[ $kind == split198 ]]; then
                # The adaptive controller starts at 1/4 of eligible nonresident experts, not 1/4 of all rows.
                # Hold that share for a fixed-placement control; only the timing update is removed.
                sed -i "s/'--cpu-share','0'/'--cpu-share','0.25'/" "$out/deep-chat.py"
            fi
            if [[ ${PHOENIX_W1:-0} == 1 ]]; then sed -i "s/'--serve','--disk-sessions'/'--serve','--window','1','--disk-sessions'/" "$out/deep-chat.py"; fi
            if [[ -v PHOENIX_GOAL_PROFILE_PATH ]]; then sed -i '/^(out.*argv.json/i\cmd.extend(["--expert-profile",os.environ["PHOENIX_GOAL_PROFILE_PATH"]])' "$out/deep-chat.py"; fi
            cmd=("$py" -B "$out/deep-chat.py" "$bin" "$model" "$prep/$depth/save.sve" "$prep/$depth.ids" "$out/$leg");;
        verifier)
            # Only the placement changes versus the previous whole-KV experiment. Never bypass verified_width().
            sed "s/'67584', '--kv-whole'/'67584'/;s/'--vram-reserve-mib', '3072'/'--vram-reserve-mib', '3474'/" \
                "$R/rdna3-exact-engine/long-wire.py" > "$out/growing-verifier.py"
            export STRATA_RDNA3_EXACT_MULTI=1 STRATA_RDNA3_RAGGED_MOE=1 STRATA_RDNA3_MULTI_QUERY=1 STRATA_IQ4_GROUP_ROWS=4 STRATA_RDNA3_IQ_GATE_PAIR=1 STRATA_RDNA3_Q5_HEAD=1 STRATA_RDNA3_Q6_WAVE4=1
            cmd=("$py" -B "$out/growing-verifier.py" "$bin" "$model" "$model_dir/DFlash2/Inkling-2-Mini-DFlash2-Q4_K-mixed.gguf" "$p" "$out/$leg" --snapshot "$sve");;
        refusal) cmd=("$py" -B "$G/refusal.py" "$bin" "$model" "$out/$leg");;
        full-refusal) cmd=("$py" -B "$G/refusal.py" "$bin" "$model" "$out/$leg" 1600);;
        chat) agent=$D/agent-chat.py
            if [[ ${PHOENIX_W1:-0} == 1 ]]; then
                cp --reflink=always "$D/native-probe.py" "$out/native-probe.py"; sed "s/'--serve','--disk-sessions'/'--serve','--window','1','--disk-sessions'/" "$agent" > "$out/w1-chat.py"; agent=$out/w1-chat.py
                if [[ -v PHOENIX_GOAL_PROFILE_PATH ]]; then sed -i '/^(out.*argv.json/i\cmd.extend(["--expert-profile",os.environ["PHOENIX_GOAL_PROFILE_PATH"]])' "$agent"; fi
            fi
            cmd=("$py" -B "$agent" "$bin" "$model" "$D/chat-prefix.sve" "$D/chat-prefix.ids" "$out/$leg");;
        switch|switch-stats)
            if [[ $kind == switch-stats ]]; then
                # Same token timestamps as the original wire probe. Nearest-rank p90; one token has no gap.
                sed '/wire_decode_tps=(len(actual)/i\                                decode_p90_ms=sorted(gaps)[(9*len(gaps)-1)//10] if gaps else None,' "$D/native-probe.py" > "$out/gaps.py"
                probe[2]=$out/gaps.py
            fi
            cmd=("${probe[@]}" --context 67584 --restore "$sve" --prefix 63488 --limit 63505 --outputs 32 --park-cycle --engine-extra "${extra[@]}" --hot-cache --conversation-cache-mib 4096 --conversation-cache-slots 6 --conversation-cache-l2-mib 1536 --conversation-cache-min-free-mib 6144 --prompt-cache 8 --swa-delta-every 256);;
        b4-state|b4-state-quarter) # SAVE contains the prompt, not the sampled first output.
            split=(); if [[ $kind == b4-state-quarter ]]; then split=(--cpu-share 0.25); fi
            cmd=("$py" -B "$D/native-probe.py" "$bin" "$model" "$G/b4-inputs-01/cpp.ids" "$out/$leg" --context 200000 --restore "$G/deep-198-receipt/A/near198k/save.sve" --prefix 198000 --outputs 1 --save --engine-extra "${split[@]}" --vram-reserve-mib 3474 --eos-ids 200006 --hot-cache --conversation-cache-mib 4096 --conversation-cache-slots 6 --conversation-cache-l2-mib 1536 --conversation-cache-min-free-mib 6144 --prompt-cache 8 --swa-delta-every 256);;
        b4-cal) # Independent documentation input, not a held-out tool task or its route/answer tape.
            n=${PHOENIX_CAL_ROWS:?}; [[ $n =~ ^[0-9]+$ ]] && (( n>=32 && n<=256 )) || exit 2
            export STRATA_B4_PREFILL_RECORD="$out/$leg.tsv"; unset STRATA_B4_PREFILL_REPLAY
            if [[ -n ${PHOENIX_CAL_SUFFIX_AT:-} ]]; then
                # Preserve every restored row. Append another excerpt from the independent documentation fixture.
                "$py" - "$p" "$out/cal.ids" "$PHOENIX_CAL_SUFFIX_AT" "$n" <<'PY'
import sys
from pathlib import Path
ids=Path(sys.argv[1]).read_text().strip().split(','); start,n=map(int,sys.argv[3:]); assert 0<=start and start+n+1<=63488<=len(ids)
Path(sys.argv[2]).write_text(','.join(ids[:63488]+ids[start:start+n+1]))
PY
                probe[5]=$out/cal.ids
            fi
            cmd=("${probe[@]}" --context 67584 --restore "$sve" --prefix 63488 --limit "$((63488+n+1))" --outputs 1 --engine-extra --vram-reserve-mib 3474);;
        park198|live-park198)
            prep=$G/deep-198-receipt/A; budget=4096; l2=1536
            if [[ $leg == *big* ]]; then budget=6144; l2=4096; fi
            mkdir "$out/spill-$leg"; export TMPDIR="$out/spill-$leg"
            park_probe=$D/native-probe.py
            if [[ $kind == live-park198 ]]; then
                extra=(--vram-reserve-mib 3474) # production adaptive prefill
                park_probe=$out/park-probe.py
                # Read final worker-wide I/O, including the async spill thread, before reaping the child.
                # No per-token sampling or barrier inside the timed park/return cycle.
                sed '/^            assert proc.wait(timeout=45)/i\            import os\n            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)\n            result["final_io"] = (Path("/proc") / str(proc.pid) / "io").read_text()' "$D/native-probe.py" > "$park_probe"
            fi
            "$py" - "$prep/near198k.ids" "$out/tip.ids" <<'PY'
from pathlib import Path
import sys
t=Path(sys.argv[1]).read_text().strip().split(','); assert len(t)==198000; Path(sys.argv[2]).write_text(','.join(t+t[-1024:-1007]))
PY
            cmd=("$py" -B "$park_probe" "$bin" "$model" "$out/tip.ids" "$out/$leg" --sample-ms 200 --context 200000 --restore "$prep/near198k/save.sve" --prefix 198000 --outputs 32 --park-cycle --engine-extra "${extra[@]}" --hot-cache --conversation-cache-mib "$budget" --conversation-cache-slots 6 --conversation-cache-l2-mib "$l2" --conversation-cache-min-free-mib "${PHOENIX_PARK_FLOOR:-6144}" --prompt-cache 8 --swa-delta-every 256);;
        append|profile) opt=(); [[ $kind != profile ]] || opt+=(--rocprof "$rocm/bin/rocprofv3"); cmd=("${probe[@]}" --context 67584 --restore "$sve" --prefix 63488 --limit 65536 --outputs 32 "${opt[@]}" --engine-extra "${extra[@]}");;
        fresh) cmd=("${probe[@]}" --context 200000 --limit 4096 --outputs 32 --engine-extra "${extra[@]}");;
        warm96) cmd=("${probe[@]}" --context 67584 --restore "$sve" --prefix 63488 --limit 63505 --outputs 96 --engine-extra "${extra[@]}");;
        save-fresh) cmd=("${probe[@]}" --context 200000 --limit 4096 --outputs 32 --save --engine-extra "${extra[@]}");;
        save-append) cmd=("${probe[@]}" --context 67584 --restore "$sve" --prefix 63488 --limit 65536 --outputs 32 --save --engine-extra "${extra[@]}");;
        *) exit 2;;
    esac
    if [[ ${PHOENIX_PRESSURE_MIB:-0} != 0 ]]; then cmd=("$py" -B "$G/ram-proxy.py" "$PHOENIX_PRESSURE_MIB" "$out/$leg.proxy" "${cmd[@]}"); fi
    "$py" -B "$guard" --output "$out/$leg.guard" -- timeout --kill-after=15s "${seconds}s" "${cmd[@]}"
done
