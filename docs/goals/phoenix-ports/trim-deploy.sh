#!/usr/bin/env bash
# Phoenix only: install the measured binary, with the original 200K config as rollback.
set -euo pipefail
umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs
source "$r/rdna3-780m/paths.sh"
cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
step=${3:-trim}
[[ $step == trim || $step == gemm ]]
archive=$r/phoenix-ports/$step
receipt=$archive/${1:?unique receipt directory}
sha=${2:?qualified binary SHA256}
[[ $sha =~ ^[0-9a-f]{64}$ ]]
elf=$archive/release-final/strata-poly
destination=$HOME/.local/libexec/strata/$step-${sha:0:12}-gfx1103/strata-poly
old=$HOME/.local/libexec/strata/48b48d298a16-gfx1103/strata-poly
old_sha=f8dcfebc36a0888375d76f40a00a35ab92b2c543fedf7db5f1911cc8eb013cbf
flag=STRATA_INKLING_BATCH_KV_RELEASE
if [[ $step == gemm ]]; then
    old=$HOME/.local/libexec/strata/trim-894e35a383c0-gfx1103/strata-poly
    old_sha=894e35a383c09bb94c515f4f0912900c39cded78e373e1a8556d6e6eac6c3289
    elf=$archive/release/strata-poly; flag=STRATA_HIP_SMALL_GEMM_2X2
fi
guard=$r/rdna3-swa-hot/public-end-clean-01/source/rdna2-rnd/scripts/run_guarded.py
exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8
if [[ $step == gemm ]]; then
    # Do not switch on an intermediate/pilot build or a kernel-only win.
    "$py" - "$archive" "$sha" <<'PY'
import json,re,sys
from pathlib import Path
root=Path(sys.argv[1])
for name in ('final-ab-4k','final-ab-8k','final-profile-4k','restore-final-01','http-final-01','test-final-01'):
    run=root/name
    for sub in ('guard','recovery.guard'): assert json.loads((run/sub/'stop-reasons.json').read_bytes())==[]
    assert (run/'service-restored').read_text().strip()=='active'
    if name.startswith('final-ab'):
        assert (run/'input-sha256').read_text().split()[0]==sys.argv[2]
        assert len({(run/(k+'.ids')).read_bytes() for k in ('A1','B1','B2','A2','stock')})==1
        rates=dict((k,float(r)) for k,r in re.findall(r'^(A1|B1|B2|A2): ([.\d]+) prefill', (run/'guard/command.log').read_text(),re.M))
        assert rates['B1']>rates['A1'] and rates['B2']>rates['A2'], rates
PY
fi
mkdir "$receipt"
printf '%s  %s\n' "$sha" "$elf" "$old_sha" "$old" | sha256sum -c -
[[ $("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["exe"])' "$cfg") == "$old" ]]
systemctl --user is-active --quiet strata
cp -p "$cfg" "$receipt/original.json"
mkdir -p "$(dirname "$destination")"
if [[ ! -e $destination ]]; then install -m 755 "$elf" "$destination.next"; mv -T "$destination.next" "$destination"; fi
printf '%s  %s\n' "$sha" "$destination" | sha256sum -c -
export cfg receipt destination py r sha flag
restore() {
    rc=$?; trap - EXIT
    if (( rc != 0 )); then
        cp -p "$receipt/original.json" "$cfg.rollback" && mv -T "$cfg.rollback" "$cfg"
        "$py" "$guard" --output "$receipt/recovery.guard" -- bash -ec 'systemctl --user restart strata; "$py" "$r/rdna3-loop-behind/src/ready.py"' || return 1
    fi
    exit "$rc"
}
trap restore EXIT; trap 'exit 143' HUP TERM INT
"$py" "$guard" --output "$receipt/deploy.guard" -- bash -ec '
    "$py" - "$cfg" "$destination" <<"PY"
from pathlib import Path
import json,os,sys
p=Path(sys.argv[1]); cfg=json.loads(p.read_bytes()); cfg["exe"]=sys.argv[2]; cfg["env"][os.environ["flag"]]="1"
n=p.with_name(p.name+".trim-next"); n.write_text(json.dumps(cfg,indent=2)+"\n"); n.replace(p)
PY
    systemctl --user restart strata
    "$py" "$r/rdna3-loop-behind/src/ready.py"
    "$py" - <<"PY"
import hashlib,json,os
from pathlib import Path
from urllib.request import Request,urlopen
dst=Path(os.environ["destination"]); workers=[]
for p in Path("/proc").glob("[0-9]*/exe"):
    try:
        if p.readlink()==dst: workers.append(p.parent)
    except OSError: pass
worker,=workers
env=(worker/"environ").read_bytes().split(b"\0"); assert b"STRATA_INKLING_BATCH_KV_RELEASE=1" in env
assert (os.environ["flag"]+"=1").encode() in env
with (worker/"exe").open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
assert sha==os.environ["sha"]
root="http://127.0.0.1:8080"; health=json.load(urlopen(root+"/health",timeout=5)); assert health["max_context"]==200000 and health["loaded"]
req={"model":"inkling-2-mini","messages":[{"role":"user","content":"What is the capital of Peru? One word."}],"reasoning_effort":"low","reasoning_budget_tokens":16,"temperature":0,"max_tokens":128}
with urlopen(Request(root+"/v1/chat/completions",data=json.dumps(req).encode(),headers={"Content-Type":"application/json"}),timeout=60) as f: result=json.load(f)
answer=result["choices"][0]["message"]["content"]; assert "Lima" in answer, answer
assert (worker/"exe").resolve()==dst
print(json.dumps(dict(sha256=sha,exe=dst.name,flag=os.environ["flag"],model=health["model"],context=health["max_context"],answer=answer)))
PY
    if [[ $flag == STRATA_HIP_SMALL_GEMM_2X2 ]]; then
        PHOENIX_URL=http://127.0.0.1:8080 PHOENIX_DATA_PATH="$receipt" "$py" -B \
          "$r/phoenix-ports/trim/trim-http.py" "$r/rdna3-loop-behind/src/http-workload.py"
    fi
'
