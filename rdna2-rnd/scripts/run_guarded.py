#!/usr/bin/env python3
"""Run an AMD HIP experiment with recovery-aware, fail-closed GPU monitoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from gpu_guard_policy import POLICY, boot_incidents, live_fault, message, receipt

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("gpu_health_probe.cu")
JOURNAL_JSON = ["--no-pager", "-o", "json", "--all",
                "--output-fields=MESSAGE,_COMM,SYSLOG_IDENTIFIER"]
SCOPES = {"kernel": ["-k"], "desktop": ["--user"]}
VRAM_FLOOR_MIB = 1536


def gpu_device():
    """Select an AMD KFD/DRM GPU by stable PCI identity, never cardN."""
    wanted = os.environ.get("POLYSTRATA_GPU_BDF", "").lower()
    devices = set()
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = (card / "device").resolve()
        if ((dev / "vendor").is_file() and (dev / "vendor").read_text().strip() == "0x1002"
                and (dev / "mem_info_vram_total").is_file()
                and (not wanted or dev.name == wanted)):
            devices.add(dev)
    if len(devices) != 1:
        raise RuntimeError("select exactly one AMD GPU with POLYSTRATA_GPU_BDF (PCI domain:bus:device.function)")
    return devices.pop()


def gpu_arch(bdf):
    domain, bus, slot, fn = map(lambda x: int(x, 16), re.split(r"[:.]", bdf))
    location = (bus << 8) | (slot << 3) | fn
    for p in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        props = dict(line.split(maxsplit=1) for line in p.read_text().splitlines() if len(line.split(maxsplit=1)) == 2)
        if (int(props.get("domain", -1)) == domain and int(props.get("location_id", -1)) == location
                and int(props.get("simd_count", 0)) > 0):
            version = int(props["gfx_target_version"])
            return f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
    raise RuntimeError(f"no KFD architecture for {bdf}")


def runtime_dir():
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    if not base.is_dir() or base.stat().st_uid != os.getuid() or base.stat().st_mode & 0o077:
        return None
    path = base / "polystrata-gpu-guard"
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise RuntimeError("GPU guard runtime directory is not private")
    return path


def probe_toolchain():
    """Use the repo's ROCm wheel SDK or the installed ROCm HIP compiler."""
    explicit = os.environ.get("POLYSTRATA_HIPCC")
    if explicit:
        compiler = Path(shutil.which(explicit) or explicit).resolve(strict=True)
        return compiler, []
    roots = sorted(ROOT.glob(".venv/lib/python*/site-packages/_rocm_sdk_devel"))
    if len(roots) > 1:
        raise RuntimeError("multiple ROCm wheel SDKs; select POLYSTRATA_HIPCC")
    if roots:
        sdk = roots[0]
        compiler = sdk / "llvm/bin/clang++"
        bitcode = sdk / "lib/llvm/amdgcn/bitcode"
        lib = sdk / "lib"
        return compiler, [f"--rocm-path={sdk}", f"--rocm-device-lib-path={bitcode}",
                          f"-Wl,-rpath,{lib}", f"-L{lib}"]
    compiler = shutil.which("hipcc") or str(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin/hipcc")
    return Path(compiler).resolve(strict=True), []


def run_health_probe(bdf, directory, cache, *, env=None):
    """Compile once per toolchain/source/arch, execute a fresh checked kernel each admission."""
    compiler, flags = probe_toolchain()
    arch = gpu_arch(bdf)
    st = compiler.stat()
    digest = hashlib.sha256(PROBE.read_bytes() + repr((str(compiler), st.st_mtime_ns, st.st_size,
                                                     flags, arch)).encode()).hexdigest()[:24]
    child_env = dict(os.environ if env is None else env, DEBUG_HIP_DYNAMIC_QUEUES="0")
    with tempfile.TemporaryDirectory(prefix="gpu-probe-", dir=cache) as tmp:
        binary = Path(tmp) / "probe"
        cached = cache / f"probe-{digest}" if cache else None
        log = directory / "health-probe.log"
        with log.open("w") as out:
            if cached is None or not cached.is_file():
                subprocess.run([str(compiler), *flags, "-x", "hip", f"--offload-arch={arch}", "-O2",
                                str(PROBE), "-o", str(binary)], stdout=out, stderr=subprocess.STDOUT,
                               timeout=60, check=True)
                if cached is not None:
                    os.replace(binary, cached)
            subprocess.run([str(cached or binary), bdf], env=child_env, stdout=out,
                           stderr=subprocess.STDOUT, timeout=30, check=True)
        output = log.read_text()
        if not re.search(rf"^HIP probe OK: {re.escape(bdf)} {re.escape(arch)}(?:[:\S]*) 65536 checked uint32 results$",
                         output, re.M | re.I):
            raise RuntimeError("HIP health probe did not verify the selected GPU and result")


def journal(scope, *args):
    p = subprocess.run(["journalctl", "-b", *SCOPES[scope], *args, *JOURNAL_JSON],
                       capture_output=True, text=True, timeout=8, check=True)
    return [json.loads(line) for line in p.stdout.splitlines()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class Guard:
    def __init__(self, directory, *, probe_env=None):
        self.directory = Path(directory)
        self.device = gpu_device()
        self.bdf = self.device.name
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.cache = runtime_dir()
        self.probe_env = probe_env
        self.cursors = {}
        self.warnings = {}
        self.incidents = []
        self.reasons = []
        self.health = "not_required"
        self.stop = threading.Event()
        self.unsafe = threading.Event()
        self.lock = threading.RLock()
        self.proc = None
        self.watcher = None

    def fail(self, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)
        self.unsafe.set()

    def warning(self, entry, phase, *, kind="memory_fault", announce=False):
        data = receipt(entry)
        key = (phase, data["cursor"] or (data["monotonic_us"], data["message"]))
        if key not in self.warnings:
            if announce and not any(w["phase"] == phase for w in self.warnings.values()):
                print(f"warning: fresh AMDGPU memory fault; see {self.directory / 'warnings.json'}",
                      file=sys.stderr, flush=True)
            self.warnings[key] = dict(phase=phase, kind=kind, **data)

    def save(self):
        write_json(self.directory / "stop-reasons.json", self.reasons)
        write_json(self.directory / "warnings.json", list(self.warnings.values()))
        write_json(self.directory / "incidents.json", self.incidents)
        write_json(self.directory / "guard.json",
                   dict(policy=POLICY, boot_id=self.boot_id, gpu_bdf=self.bdf, health_probe=self.health,
                        unsafe=self.unsafe.is_set(), cursors=self.cursors))

    def boot_history(self):
        # Anchor the desktop first. The complete kernel snapshot itself establishes
        # the kernel cursor; a later event is always read by check(), not waived.
        desktop = journal("desktop", "-n", "1")
        self.cursors["desktop"] = desktop[-1]["__CURSOR"] if desktop else None
        entries = journal("kernel")
        if not entries:
            raise RuntimeError("no current-boot kernel journal")
        self.cursors["kernel"] = entries[-1]["__CURSOR"]
        self.incidents = boot_incidents(entries, self.bdf)
        for incident in self.incidents:
            if incident["status"] not in ("recovered", "needs_probe"):
                self.fail(f"unresolved/failed historical {incident['kind']}: "
                          f"{incident['events'][0]['message']}")
            else:
                # Keep full per-run receipts even if the boot warning was already announced.
                for event in incident["events"]:
                    self.warning(dict(MESSAGE=event["message"], __CURSOR=event["cursor"],
                                      __MONOTONIC_TIMESTAMP=event["monotonic_us"],
                                      __REALTIME_TIMESTAMP=event["realtime_us"]),
                                 "boot", kind=incident["kind"])
        if self.unsafe.is_set():
            raise RuntimeError("; ".join(self.reasons))

    def check(self, *, preflight=False):
        with self.lock:
            try:
                total = int((self.device / "mem_info_vram_total").read_text())
                used = int((self.device / "mem_info_vram_used").read_text())
                if total <= 0 or not 0 <= used <= total:
                    raise RuntimeError("invalid GPU VRAM counters")
                free = (total - used) / 1048576
                with (self.directory / "vram.jsonl").open("a") as f:
                    f.write(json.dumps(dict(time=time.time(), free_mib=free, total_mib=total / 1048576)) + "\n")
                if free < VRAM_FLOOR_MIB:
                    self.fail(f"free VRAM below {VRAM_FLOOR_MIB} MiB: {free:.2f}")
                for scope, cursor in self.cursors.items():
                    # Inclusive seek verifies the anchor is still retained; skip it.
                    entries = journal(scope, "--cursor", cursor) if cursor else journal(scope)
                    if cursor:
                        if not entries or entries[0].get("__CURSOR") != cursor:
                            raise RuntimeError(f"{scope} journal cursor lost; cannot certify this run")
                        entries = entries[1:]
                    with (self.directory / f"{scope}.jsonl").open("a") as f:
                        for entry in entries:
                            f.write(json.dumps(entry) + "\n")
                            fault = live_fault(entry, self.bdf, scope)
                            if fault == "memory" and not preflight:
                                self.warning(entry, scope, announce=True)
                            elif fault:
                                self.fail(f"fresh {scope} fault: {message(entry)[:200]}")
                    if entries:
                        self.cursors[scope] = entries[-1]["__CURSOR"]
            except Exception as exc:
                self.fail(f"monitor: {exc}")
            if self.unsafe.is_set():
                raise RuntimeError("; ".join(self.reasons))

    def admit(self):
        self.boot_history()
        self.check(preflight=True)
        if not self.incidents:
            return
        self.health = "failed"
        run_health_probe(self.bdf, self.directory, self.cache, env=self.probe_env)
        self.check(preflight=True)
        self.health = "passed"
        # A cache receipt suppresses console noise, never skips the fresh probe.
        signature = hashlib.sha256(json.dumps([self.boot_id, POLICY, self.bdf, self.incidents],
                                              sort_keys=True).encode()).hexdigest()
        state = self.cache / f"{self.bdf}.json" if self.cache else None
        previous = None
        if state and state.is_file():
            try:
                previous = json.loads(state.read_text()).get("signature")
            except (OSError, ValueError, AttributeError):
                pass
        if previous != signature:
            print(f"GPU guard: {len(self.incidents)} historical incidents; HIP health probe passed "
                  f"on {self.bdf}; continuing (see {self.directory / 'incidents.json'})",
                  file=sys.stderr, flush=True)
            if state:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.cache, delete=False) as f:
                    tmp = Path(f.name)
                    json.dump(dict(signature=signature, boot_id=self.boot_id, policy=POLICY,
                                   gpu_bdf=self.bdf), f)
                try:
                    os.replace(tmp, state)
                finally:
                    tmp.unlink(missing_ok=True)

    def launch(self, command, **kwargs):
        """Close the monitor/launch race; all children own their process group."""
        with self.lock:
            self.check()
            if self.proc is not None:
                raise RuntimeError("previous guarded process not released")
            env = dict(kwargs.pop("env", os.environ), DEBUG_HIP_DYNAMIC_QUEUES="0")
            self.proc = subprocess.Popen(command, env=env, start_new_session=True, **kwargs)
            return self.proc

    def terminate(self):
        with self.lock:
            proc, self.proc = self.proc, None
            if proc is None:
                return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

    def monitor(self):
        while not self.stop.wait(2):
            try:
                self.check()
            except Exception:
                self.terminate()
                return

    def __enter__(self):
        try:
            self.admit()
            self.save()
            self.watcher = threading.Thread(target=self.monitor, name="gpu-guard")
            self.watcher.start()
            return self
        except BaseException as exc:
            self.fail(f"admission: {exc}")
            self.save()
            raise

    def __exit__(self, exc_type, exc, _):
        self.stop.set()
        try:
            self.watcher.join(timeout=40)
            if self.watcher.is_alive():
                self.fail("monitor did not finish")
            self.terminate()
            if not self.watcher.is_alive():
                try:
                    self.check()
                except Exception as error:
                    self.fail(f"final check: {error}")
            if exc is not None and not self.unsafe.is_set():
                self.fail(f"command: {exc}")
        finally:
            self.save()
        if self.unsafe.is_set() and exc is None:
            raise RuntimeError("; ".join(self.reasons))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command or "--no-graphs" in command:
        ap.error("provide a command with graphs enabled")
    os.umask(0o077)
    a.output.mkdir(parents=True, exist_ok=False)
    with Guard(a.output) as guard, (a.output / "command.log").open("w") as log:
        code = guard.launch(command, stdout=log, stderr=log).wait()
        if code:
            guard.fail(f"command exited {code}")
            raise SystemExit(code if code > 0 else 128 - code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
