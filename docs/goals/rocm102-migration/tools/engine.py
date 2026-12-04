#!/usr/bin/env python3
"""Run one strata-poly decode with timestamps, loaded-library capture and APU power.

engine.py OUT BIN MODEL NEW PROMPT_IDS [engine args...]
Writes OUT/{ids.txt,stderr.txt,maps.txt,power.csv,energy.txt}. Power is amdgpu hwmon power1_input
(the APU socket PPT, CPU+GPU) sampled every 100 ms. Decode energy integrates power over the last
generated/tok_s seconds before the summary line; prefill energy over the first-token time before that.
"""
import os, re, subprocess, sys, threading, time

out, binp, model, new, prompt = sys.argv[1:6]
extra = sys.argv[6:]
os.makedirs(out, exist_ok=True)
hw = next(f"/sys/class/hwmon/{h}" for h in os.listdir("/sys/class/hwmon")
          if open(f"/sys/class/hwmon/{h}/name").read().strip() == "amdgpu")
samples, cpus, clocks, stop = [], [], [], threading.Event()
child = {"pid": None}

def thread_cpu(pid):
    """utime+stime ticks per thread (name:tid)."""
    out = {}
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                st = open(f"/proc/{pid}/task/{t}/stat").read()
                name = st[st.index("(") + 1:st.rindex(")")]
                f = st[st.rindex(")") + 2:].split()
                out[f"{name}:{t}"] = int(f[11]) + int(f[12])
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    return out

def sampler():
    while not stop.is_set():
        t = time.monotonic()
        try:
            samples.append((t, int(open(f"{hw}/power1_input").read()) / 1e6))
            clocks.append((t, int(open(f"{hw}/freq1_input").read()) / 1e6))
        except OSError:
            pass
        if child["pid"]:
            cpus.append((t, thread_cpu(child["pid"])))
        stop.wait(0.1)

th = threading.Thread(target=sampler, daemon=True); th.start()
prefix = os.environ.get("TRACE_PREFIX", "").split()
args = [*prefix, binp, "--model", model, "--kv", "q8_0", "--max-context", "200000", "--prompt-batch", "2048",
        "--threads", "8", "--vram-reserve-mib", "3474", "--expert-swaps", "0", "--temperature", "0",
        "--lookup", "0", "--no-draft", "--max-new", new, "--tokens", "-", *extra]
lines = []
with open(prompt, "rb") as fin, open(f"{out}/ids.txt", "wb") as fids:
    p = subprocess.Popen(args, stdin=fin, stdout=fids, stderr=subprocess.PIPE, text=True, errors="replace")
    child["pid"] = p.pid
    maps_done = False
    for line in p.stderr:
        t = time.monotonic(); lines.append((t, line))
        if not maps_done and "loaded in" in line:
            if prefix:  # the engine is a grandchild under a profiler: find it by path
                try:
                    real = os.path.realpath(binp)
                    eng = [int(q) for q in os.listdir("/proc") if q.isdigit() and
                           os.path.realpath(f"/proc/{q}/exe") == real]
                    child["pid"] = eng[0] if len(eng) == 1 else p.pid
                except (OSError, ValueError):
                    pass
            try:
                libs = sorted({l.split(None, 5)[5].strip() for l in open(f"/proc/{child['pid']}/maps")
                               if len(l.split(None, 5)) == 6 and ".so" in l})
                open(f"{out}/maps.txt", "w").write("\n".join(libs) + "\n")
            except OSError as e:
                open(f"{out}/maps.txt", "w").write(f"ERROR {e}\n")
            maps_done = True
    rc = p.wait()
stop.set(); th.join()
with open(f"{out}/stderr.txt", "w") as f:
    f.writelines(l for _, l in lines)
with open(f"{out}/stderr.ts", "w") as f:   # monotonic arrival times, to recompute windows from power.csv
    f.writelines(f"{t:.3f} {l}" for t, l in lines)
with open(f"{out}/power.csv", "w") as f:
    f.writelines(f"{t:.3f},{w:.3f}\n" for t, w in samples)

def sclk(t0, t1):
    v = [c for t, c in clocks if t0 <= t <= t1]
    return sum(v) / len(v) if v else float("nan")

def energy(t0, t1):
    pts = [(t, w) for t, w in samples if t0 <= t <= t1]
    if len(pts) < 2:
        return float("nan"), float("nan")
    e = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))
    return e, e / (pts[-1][0] - pts[0][0])

rep = []
for t, l in lines:
    m = re.search(r"prompt (\d+) tokens ([\d.]+) tok/s, generated (\d+) tokens ([\d.]+) tok/s", l)
    if m:
        n_p, n_g, g = int(m.group(1)), int(m.group(3)), float(m.group(4))
        ft = next((float(x.group(1)) / 1e3 for _, x in ((t2, re.search(r"first ([\d.]+) ms", l2)) for t2, l2 in lines) if x), None)
        steps = max(n_g - 1, 1)
        dec = steps / g   # the engine's rate is (N-1) / decode time
        ed, wd = energy(t - dec, t)
        rep.append(f"decode {n_g} tokens {dec:.2f} s {ed:.1f} J {wd:.2f} W {ed / steps:.3f} J/token sclk {sclk(t - dec, t):.0f} MHz")
        win = [(tc, c) for tc, c in cpus if t - dec <= tc <= t]
        if len(win) >= 2:
            (ta, ca), (tb, cb) = win[0], win[-1]
            per = {k: (cb.get(k, 0) - ca.get(k, 0)) / 100 / (tb - ta) for k in cb}
            rep.append(f"decode cpu {sum(per.values()):.2f} cores: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(per.items(), key=lambda x: -x[1]) if v >= 0.02))
        if ft:
            ep, wp = energy(t - dec - ft, t - dec)
            rep.append(f"prefill {n_p} tokens {ft:.2f} s {ep:.1f} J {wp:.2f} W {ep / n_p * 1e3:.2f} mJ/token sclk {sclk(t - dec - ft, t - dec):.0f} MHz")
rep.append(f"rc {rc}")
open(f"{out}/energy.txt", "w").write("\n".join(rep) + "\n")
sys.exit(rc)
