#!/bin/bash
# hybtest.sh NAME BIN : 4K follow run on the 10.2 runtime, prints the follow-differ count
R=~/.cache/opencode-tmp/opencode/polystrata-runs/H-qwen4-decode-roofline; L102=$(bash -c "source $R/probes/env102.sh; echo \$LD_LIBRARY_PATH")
rm -rf $R/runs/hyb-$1; cd $R; NOGATE=1 MAXNEW=96 probes/bench.sh $R/runs/hyb-$1 $R/probes/gen4k.txt "x|LD_LIBRARY_PATH=$L102|BIN=$2 --spec-follow $R/probes/follow713-4k.txt" >/dev/null 2>&1
echo "$1: $(sed 's/\x1b\[[0-9;]*m//g' runs/hyb-$1/x.log | grep -a -E '^follow|FAIL' | sed -E 's/ +/ /g')"
