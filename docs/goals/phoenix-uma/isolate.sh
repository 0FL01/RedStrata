#!/usr/bin/env bash
# Keep the measured D2 profile available without serving unqualified 198K workloads by default.
set -euo pipefail; umask 077
r=$HOME/.cache/opencode-tmp/opencode/polystrata-runs; g=$r/phoenix-uma-native
source "$r/rdna3-780m/paths.sh"; export POLYSTRATA_HIPCC="$rocm/bin/hipcc"
out=$g/${1:?unique receipt}; mkdir "$out"; cfg=$HOME/.config/strata/inkling2-mini/strata-inkling-2-mini.json
export r g py out cfg; exec 8>"$r/rdna3-prefill-next/gpu.lock"; flock -x 8; systemctl --user is-active --quiet strata
rollback(){ rc=$?; trap - EXIT; if (( rc )) && [[ -f $out/d2.json ]] && ! cmp -s "$out/d2.json" "$cfg"; then
    cp -p "$out/d2.json" "$cfg.rollback"; mv -T "$cfg.rollback" "$cfg"; systemctl --user restart strata; "$py" -B "$r/rdna3-uma-recon/ready.py"
fi; exit "$rc"; }; trap rollback EXIT; trap 'exit 143' HUP TERM INT
"$py" "$g/source/rdna2-rnd/scripts/run_guarded.py" --output "$out/change.guard" -- bash -ec '
    "$py" -B - <<"PY"
import json,hashlib,os,shutil
from pathlib import Path
g,out,cfg=(Path(os.environ[k]) for k in ("g","out","cfg")); saved=g/"deploy-01/original.json"
old=json.loads(saved.read_bytes()); c=json.loads(cfg.read_bytes()); dst=Path(c["exe"])
with dst.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()=="0984ac4b2a83dd6674c0ccf39cba82aed2d42f8ba110722b7f45f964e93da758"
orig=dict(c,exe=old["exe"],env=dict(c["env"])); assert orig["env"].pop("STRATA_RDNA3_UMA_LIFECYCLE")=="1" and orig==old
slot=Path(old["slot_save_path"]); assert not any(slot.iterdir()), "review persisted state provenance before changing profile"
shutil.copy2(cfg,out/"d2.json"); private=slot.with_name("slots-uma-0984ac4b2a83"); private.mkdir(exist_ok=True,mode=0o700)
c["slot_save_path"]=str(private); profile=dst.with_name("profile.json")
if profile.exists(): assert json.loads(profile.read_bytes())==c
else: profile.write_text(json.dumps(c,indent=2)+"\n")
tmp=cfg.with_name(cfg.name+".stock-next"); shutil.copy2(saved,tmp); tmp.replace(cfg)
PY
    systemctl --user restart strata; "$py" -B "$r/rdna3-uma-recon/ready.py"
    "$py" -B - <<"PY"
import json,hashlib,os
from pathlib import Path
from urllib.request import Request,urlopen
cfg=json.loads(Path(os.environ["cfg"]).read_bytes()); matches=[]
for p in Path("/proc").glob("[0-9]*/exe"):
    try:
        if str(p.readlink())==cfg["exe"]: matches.append(p)
    except OSError: pass
p,=matches
with p.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
assert sha=="93825a2d7811f29a26cd73c8c39cf61e75f2d1b331db3e2515bd1fad03aac425"
env=(p.parent/"environ").read_bytes().split(b"\0"); assert b"STRATA_RDNA3_UMA_LIFECYCLE=1" not in env
root="http://127.0.0.1:8080"; h=json.load(urlopen(root+"/health",timeout=5)); assert h["loaded"] and h["max_context"]==200000
body=dict(model="inkling-2-mini",messages=[dict(role="user",content="Capital city of Peru? One word.")],temperature=0,reasoning_effort="low",reasoning_budget_tokens=16,max_tokens=128)
reply=json.load(urlopen(Request(root+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=90)); answer=reply["choices"][0]["message"]["content"]; assert "Lima" in answer
print(json.dumps(dict(sha256=sha,context=h["max_context"],answer=answer)))
PY
'
