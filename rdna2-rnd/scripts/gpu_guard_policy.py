"""Classify AMDGPU journal incidents without treating a past recovered ring as wedged."""
import re

POLICY = "recovery-aware-v2"
DEVICE = re.compile(r"amdgpu ([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]):\s*(.*)", re.S)
RING_TIMEOUT = re.compile(r"ring (\S+) timeout\b")
RING_START = re.compile(r"starting (\S+) ring reset\b")
RING_OK = re.compile(r"ring (\S+) reset succeeded\b")
RING_FAILED = re.compile(r"ring (\S+) reset fail")
FULL_START = re.compile(r"gpu reset begin\b")
# "GPU reset succeeded, trying to resume" is intermediate, not completion.
FULL_OK = re.compile(r"gpu reset(?:\(\d+\))? succeeded!?$")
FULL_END = re.compile(r"gpu reset end with ret\s*=\s*(-?\d+)")
MODE_RESET = re.compile(r"(?:gpu (?:smu )?)?mode\d+ reset\b")
WEDGED_NOTICE = "[drm] device wedged, but no recovery needed"
MEMORY = re.compile(r"\b(?:(?:page|gpu|permission|protection|more)[ _]faults?|"
                    r"vm[ _-]?faults?|mapping[ _]errors?)\b")
HARD = re.compile(r"\b(?:resets?|timeouts?|timed?[- ]outs?|wedge[ds]?|hangs?|hanging|hung|"
                  r"recovery failed|out of memory|oom[ -]kill|killed process)\b")
OOM = re.compile(r"out of memory:|oom-kill:|killed process\b")
VM_CONTEXT = re.compile(r"\bvmid:(\d+)\s+pasid:(\d+)")
KERNEL_VMID = re.compile(r"\bvmid:0\b|\bpasid:0\b")


def journal_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(type(x) is int and 0 <= x <= 255 for x in value):
        return bytes(value).decode("utf-8", errors="replace")
    raise TypeError("unexpected journal text field type")


def message(entry):
    return journal_text(entry.get("MESSAGE", "")).lower()


def receipt(entry):
    return dict(cursor=entry.get("__CURSOR"), monotonic_us=entry.get("__MONOTONIC_TIMESTAMP"),
                realtime_us=entry.get("__REALTIME_TIMESTAMP"), message=message(entry))


def device_message(entry, bdf):
    msg = message(entry)
    dev = DEVICE.fullmatch(msg)
    if dev:
        return dev[2] if dev[1] == bdf else None
    # Generic AMDGPU messages cannot safely be attributed to a different device.
    return msg if "amdgpu" in msg else None


def live_fault(entry, bdf, scope):
    """One policy for CLI and imported harnesses. Memory-only diagnostics warn."""
    msg = message(entry)
    if OOM.search(msg):
        return "hard"
    if scope == "desktop":
        source = journal_text(entry.get("_COMM", "")) + journal_text(entry.get("SYSLOG_IDENTIFIER", ""))
        return "hard" if "kwin" in source.lower() and HARD.search(msg.replace("_", " ")) else None
    if msg.startswith("pm: suspend entry"):
        return "hard"
    dev = device_message(entry, bdf)
    if dev is None:
        return None
    if HARD.search(dev.replace("_", " ")) or KERNEL_VMID.search(dev):
        return "hard"
    if MEMORY.search(dev):
        return "memory"
    return None


def boot_incidents(entries, bdf):
    """Replay one boot in journal order. Match a recovery to its own BDF/ring.

    An unresolved or failed reset is never waived by a later unrelated success.
    A complete system suspend may contain mode resets, but no other fault is
    excused just because it occurred while suspending.
    """
    incidents = []
    rings = {}
    full = None
    sleep = None
    suspending = False
    last_ring_ok = None
    memory = None
    memory_context = None

    def new(kind, entry, status="unresolved", **extra):
        item = dict(kind=kind, status=status, events=[receipt(entry)], **extra)
        incidents.append(item)
        return item

    def add(item, entry):
        item["events"].append(receipt(entry))

    for entry in entries:
        msg = message(entry)
        if msg.startswith("pm: suspend entry"):
            if suspending:
                new("overlapping_suspend", entry)
            suspending = True
            sleep = None
            continue
        if msg == "pm: suspend exit":
            if sleep is not None:
                add(sleep, entry)
                sleep["status"] = "recovered"
            suspending = False
            sleep = None
            continue
        dev = device_message(entry, bdf)
        if dev is None:
            continue
        prior_ok, last_ring_ok = last_ring_ok, None
        words = dev.replace("_", " ")
        if RING_TIMEOUT.search(dev):
            memory, memory_context = None, None
            ring = RING_TIMEOUT.search(dev)[1]
            # A second timeout before a matching success leaves the first unresolved.
            rings[ring] = new("ring_timeout", entry, ring=ring)
        elif RING_START.search(dev):
            ring = RING_START.search(dev)[1]
            if ring not in rings:
                rings[ring] = new("ring_reset", entry, ring=ring)
            else:
                add(rings[ring], entry)
        elif RING_FAILED.search(dev):
            ring = RING_FAILED.search(dev)[1]
            item = rings.pop(ring, None)
            if item is None:
                item = new("ring_reset", entry, ring=ring)
            else:
                add(item, entry)
            item["status"] = "failed"
        elif RING_OK.search(dev):
            ring = RING_OK.search(dev)[1]
            item = rings.pop(ring, None)
            if item is None:
                new("unmatched_ring_success", entry, ring=ring)
            else:
                add(item, entry)
                item["status"] = "recovered"
                last_ring_ok = item
        elif dev == WEDGED_NOTICE:
            if prior_ok is None:
                new("unmatched_wedge", entry)
            else:
                add(prior_ok, entry)
        elif FULL_START.search(dev):
            full = new("gpu_reset", entry)
        elif FULL_END.search(dev) or FULL_OK.search(dev):
            end = FULL_END.search(dev)
            status = "failed" if end and int(end[1]) != 0 else "recovered"
            if full is None:
                new("unmatched_gpu_reset_end", entry, "failed" if status == "failed" else "unresolved")
            else:
                add(full, entry)
                full["status"] = status
                full = None
        elif MODE_RESET.fullmatch(dev):
            if suspending:
                if sleep is None:
                    sleep = new("suspend_reset", entry)
                else:
                    add(sleep, entry)
            elif full is not None:
                add(full, entry)
            else:
                new("unmatched_mode_reset", entry)
        elif "gpu reset succeeded, trying to resume" in dev and full is not None:
            add(full, entry)
        elif HARD.search(words) and ("fail" in dev or "error" in dev):
            new("hard_failure", entry, "failed")
        elif HARD.search(words):
            new("hard_failure", entry)
        elif MEMORY.search(dev):
            if KERNEL_VMID.search(dev):
                new("kernel_memory_fault", entry)
            elif "page fault" in dev:
                context = VM_CONTEXT.search(dev)
                context = context.groups() if context else None
                stamp = int(entry.get("__MONOTONIC_TIMESTAMP") or 0)
                previous_stamp = int(memory["events"][-1]["monotonic_us"] or 0) if memory else 0
                if (memory is not None and context is not None and context == memory_context
                        and 0 <= stamp - previous_stamp <= 5_000_000):
                    add(memory, entry)
                else:
                    memory = new("memory_fault", entry, "needs_probe",
                                 vmid=context[0] if context else None, pasid=context[1] if context else None)
                    memory_context = context
            elif memory is None:
                memory = new("memory_fault", entry, "needs_probe")
                memory_context = None
            else:
                add(memory, entry)
        elif memory is not None and re.search(r"process .* pid|in page starting|protection_fault_status|"
                                               r"faulty utcl2|walker_error|\brw:", dev):
            add(memory, entry)
    return incidents
