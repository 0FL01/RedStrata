"""Admission for benchmark comparisons; no engine or service lifecycle side effects.

A contract is captured before a candidate runs: baseline_profile, design and treatment.
Arms hold the resolved profile, raw request receipts and separate timing metrics. Missing
facts stay missing. A partition is observational; it does not establish a causal effect.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import statistics

PROFILE_FIELDS = ("model_identity", "nextn_identity", "hardware", "build_profile", "effective_config",
                  "capacity", "expert_cache", "prefill_chunk", "power_policy", "admission")
ADMISSION_FIELDS = ("route", "outcome", "reason", "admitted_layers", "admitted_role_triples", "admitted_rows")
TIMINGS = ("pp_ms", "tg_ms", "request_wall_ms", "startup_ms")
COUNTERS = ("reused", "read", "accepted", "offered", "chunk", "experts_streamed")
_MISSING = object()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _get(obj, path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return _MISSING
        obj = obj[key]
    return obj


def _unset(obj, path):
    for key in path[:-1]:
        if not isinstance(obj, dict) or key not in obj:
            return
        obj = obj[key]
    if isinstance(obj, dict):
        obj.pop(path[-1], None)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def contract_errors(contract):
    errors = []
    if contract.get("schema_version") != 1:
        errors.append("unsupported comparison contract schema")
    d = contract.get("design") or {}
    kind = d.get("kind")
    if kind == "fixed_replay":
        if not _sha(d.get("input_tape_sha256")):
            errors.append("fixed replay requires an input tape SHA256")
    elif kind == "autonomous_task":
        for field in ("task_sha256", "tools_data_sha256", "outcome_rubric_sha256"):
            if not _sha(d.get(field)):
                errors.append("autonomous task requires " + field)
    else:
        errors.append("design must be fixed_replay or autonomous_task; scripted conversations are descriptive only")
    t = contract.get("treatment") or {}
    if t.get("kind") not in ("same_elf_flag", "source_patch") or not t.get("description"):
        errors.append("declare the treatment kind and description before the candidate runs")
    if t.get("kind") == "source_patch":
        for f in ("control_elf_sha256", "candidate_elf_sha256", "control_source_sha", "candidate_source_sha"):
            if not t.get(f):
                errors.append("source patch requires " + f)
        if not t.get("source_delta"):
            errors.append("source patch requires an explained source delta")
    changes = t.get("changes", [])
    if not isinstance(changes, list):
        return errors + ["treatment changes must be a list"]
    if t.get("kind") == "same_elf_flag" and not changes:
        errors.append("same-ELF comparison requires a declared flag delta")
    seen = []
    for change in changes:
        path = change.get("path", [])
        # Do not let a broad exclusion hide expert placement, model identity or a fallback.
        if (not isinstance(path, list) or not path or not all(isinstance(x, str) for x in path) or
                not ((path[0] == "effective_config" and len(path) >= 2) or path == ["kernel_route"])):
            errors.append("treatment may change an effective-config leaf or kernel_route, not placement/admission")
        if path in seen:
            errors.append("duplicate treatment path")
        seen.append(path)
        if "control" not in change or "candidate" not in change or change.get("control") == change.get("candidate"):
            errors.append("treatment requires distinct control/candidate values")
        if isinstance(change.get("control"), (dict, list)) or isinstance(change.get("candidate"), (dict, list)):
            errors.append("treatment exclusions must be scalar leaves")
    if not isinstance(contract.get("baseline_profile"), dict):
        errors.append("capture a baseline resolved profile before the candidate runs")
    return errors



def _unknown_fact(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("", "unknown", "unavailable", "unrecorded", "not recorded", "not read", "n/a", "?")
    if isinstance(value, dict):
        return any(_unknown_fact(v) for v in value.values())
    if isinstance(value, list):
        return any(_unknown_fact(v) for v in value)
    return False


def _leaves(value):
    if isinstance(value, dict):
        return [(k, v) for key, child in value.items() for k, v in
                (_leaves(child) if isinstance(child, (dict, list)) else [(key, child)])]
    if isinstance(value, list):
        return [(k, v) for child in value for k, v in
                (_leaves(child) if isinstance(child, (dict, list)) else [("", child)])]
    return [("", value)]


def _count(value, positive=False):
    return isinstance(value, int) and not isinstance(value, bool) and value >= (1 if positive else 0)


def profile_errors(profile, contract):
    errors = ["missing " + k for k in PROFILE_FIELDS if profile.get(k) is None]
    for key in PROFILE_FIELDS:
        value = profile.get(key)
        if key in ("admission", "prefill_chunk") or value is None:
            continue
        allowed = (str, dict) if key in ("model_identity", "nextn_identity") else (dict,)
        if not isinstance(value, allowed) or not _leaves(value) or _unknown_fact(value):
            errors.append("incomplete or unknown " + key)
    if not _count(profile.get("prefill_chunk"), positive=True):
        errors.append("prefill_chunk must be a positive integer")
    capacity = profile.get("capacity")
    if not isinstance(capacity, dict) or not _leaves(capacity) or any(not _count(v) for _,v in _leaves(capacity)):
        errors.append("capacity requires finite nonnegative integer limits/counts")
    cache = profile.get("expert_cache")
    cache_counts = [(k,v) for k,v in _leaves(cache) if re.search(r"(?:slots|bytes|mib|gib|count|experts|rows|budget|size)$", k)]
    if not cache_counts or any(not _count(v) for _,v in cache_counts):
        errors.append("expert_cache requires finite nonnegative integer size/slot facts")
    if not _sha(profile.get("elf_sha256")):
        errors.append("missing or invalid ELF SHA256")
    admission = profile.get("admission") or {}
    errors += ["missing admission." + k for k in ADMISSION_FIELDS if admission.get(k) is None]
    for key in ("admitted_layers", "admitted_role_triples", "admitted_rows"):
        if not _count(admission.get(key)):
            errors.append("invalid admission." + key + ": expected a nonnegative integer")
    if (admission.get("outcome") not in ("admitted", "budget_refused", "registration_failed", "ineligible") or
            not isinstance(admission.get("reason"), str) or _unknown_fact(admission.get("reason"))):
        errors.append("admission requires an explicit known outcome and reason")
    for key in ("requested_bytes", "effective_bytes", "reserve_bytes", "required_page_bytes", "available_bytes"):
        if key in admission and not (key == "available_bytes" and admission[key] is None) and not _count(admission[key]):
            errors.append("invalid admission." + key + ": expected a nonnegative integer")
    if (admission.get("route") not in ("mapped", "cpu_vram", "device_resident") or
            ((admission.get("scope") == "registration" or "final_route" in admission) and
             admission.get("final_route") != admission.get("route"))):
        errors.append("final expert admission is unknown")
    if (contract.get("treatment") or {}).get("kind") == "source_patch":
        if not profile.get("compiler") or _unknown_fact(profile.get("compiler")):
            errors.append("source-patch comparison requires the compiler identity")
        if not isinstance(profile.get("source_sha"), str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", profile["source_sha"]):
            errors.append("source-patch comparison requires the source identity")
    return errors


def comparable_profile(profile, contract):
    # Keep every recorded condition except the declared scalar treatment and telemetry.
    p = copy.deepcopy(profile)
    p.pop("observations", None)
    for change in (contract.get("treatment") or {}).get("changes", []):
        path = change.get("path") or []
        if path:
            _unset(p, path)
    if (contract.get("treatment") or {}).get("kind") == "source_patch":
        p.pop("elf_sha256", None)
        p.pop("source_sha", None)
    admission = p.get("admission")
    if isinstance(admission, dict):
        admission.pop("available_bytes", None)       # observed headroom, not the fixed budget policy
        admission.pop("registration_us", None)       # startup timing is reported separately
    return p


def arm_errors(arm, contract):
    errors = profile_errors(arm.get("profile") or {}, contract)
    variant = arm.get("variant")
    if variant not in ("control", "candidate"):
        return errors + ["arm variant must be control or candidate"]
    p = arm.get("profile") or {}
    t = contract.get("treatment") or {}
    for change in t.get("changes", []):
        actual = _get(p, change.get("path") or [])
        expected = change.get(variant, _MISSING)
        # null declares an unset flag, not an arbitrary missing profile.
        if actual is _MISSING and expected is None:
            continue
        if actual != expected:
            errors.append("undeclared treatment value at " + ".".join(change.get("path") or []))
    if t.get("kind") == "source_patch":
        if p.get("elf_sha256") != t.get(variant + "_elf_sha256"):
            errors.append("ELF does not match the declared source-patch arm")
        if p.get("source_sha") != t.get(variant + "_source_sha"):
            errors.append("source does not match the declared patch arm")
    if arm.get("design") != contract.get("design"):
        errors.append("arm design differs from the frozen contract")
    if arm.get("status", "ok") != "ok":
        errors.append("arm did not complete successfully")
    return errors


def admit_candidate(contract, candidate_profile):
    """Preflight: compare a candidate's resolved profile with the frozen baseline, before measurement."""
    errors = contract_errors(contract)
    if errors:
        return {"allowed": False, "reasons": errors}
    baseline = contract["baseline_profile"]
    errors += arm_errors({"profile": baseline, "variant": "control", "design": contract["design"]}, contract)
    errors += arm_errors({"profile": candidate_profile, "variant": "candidate", "design": contract["design"]}, contract)
    if comparable_profile(baseline, contract) != comparable_profile(candidate_profile, contract):
        errors.append("resolved conditions changed beyond the declared treatment; stop matched design or record an observational stratum")
    return {"allowed": not errors, "reasons": sorted(set(errors))}


def _stat(values):
    v = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0]
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)} if v else None


def _request_facts(arm):
    requests = arm.get("requests")
    if not isinstance(requests, list) or not requests:
        return None
    if any(not _sha(r.get("input_sha256")) or not isinstance(r.get("ids"), list) or
           not r["ids"] or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in r["ids"]) or
           not isinstance(r.get("counters"), dict) or
           any(r["counters"].get(k) is None for k in COUNTERS) for r in requests):
        return None
    return [(r["input_sha256"], r["ids"], r["counters"], r.get("state")) for r in requests]


def compare_receipts(contract, arms):
    """Partition by actual non-treatment conditions, then admit aggregation inside each stratum."""
    errors = contract_errors(contract)
    if not arms:
        errors.append("no arms")
    names = [a.get("name") for a in arms]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        errors.append("arms require unique nonempty names")
    if errors:
        return {"pooled_allowed": False, "reasons": errors, "strata": [], "numerical_parity": "not established"}
    buckets = {}
    for arm in arms:
        key = digest(comparable_profile(arm.get("profile") or {}, contract))
        buckets.setdefault(key, []).append(arm)
    strata = []
    baseline_issues = arm_errors({"profile": contract["baseline_profile"], "variant": "control",
                                 "design": contract["design"]}, contract)
    baseline = comparable_profile(contract["baseline_profile"], contract)
    for key, group in buckets.items():
        issues = sorted(set(baseline_issues) | {e for arm in group for e in arm_errors(arm, contract)})
        variants = {v: [a for a in group if a.get("variant") == v] for v in ("control", "candidate")}
        if not all(variants.values()):
            issues.append("stratum lacks a control or candidate")
        facts = [_request_facts(a) for a in group]
        same_inputs = bool(all(facts)) and all([r[0] for r in f] == [r[0] for r in facts[0]] for f in facts)
        ids_equal = same_inputs and all([r[1] for r in f] == [r[1] for r in facts[0]] for f in facts)
        counters_equal = same_inputs and all([r[2] for r in f] == [r[2] for r in facts[0]] for f in facts)
        if contract["design"]["kind"] == "fixed_replay":
            if not same_inputs:
                issues.append("fixed replay needs identical recorded input hashes and raw IDs/counters for every request")
            if same_inputs and not ids_equal:
                issues.append("raw generated IDs differ")
            if same_inputs and not counters_equal:
                issues.append("reuse/draft/streaming or state counters differ")
            if all(facts) and any([r[3] for r in f] != [r[3] for r in facts[0]] for f in facts):
                issues.append("recorded state receipts differ")
        else:
            if not all(facts):
                issues.append("autonomous task must preserve raw IDs and state/counter receipts without requiring trajectory equality")
            if any(a.get("graded_outcome") is None for a in group):
                issues.append("autonomous task requires a graded outcome under the declared rubric")
        same_baseline = comparable_profile(group[0].get("profile") or {}, contract) == baseline
        timing = {k: {v: _stat((a.get("metrics") or {}).get(k) for a in variants[v]) for v in variants} for k in TIMINGS}
        strata.append({"id": key[:12], "route": (group[0].get("profile", {}).get("admission") or {}).get("route", "unknown"),
                       "arms": [a.get("name") for a in group], "counts": {v: len(a) for v, a in variants.items()},
                       "matched": not issues, "matches_baseline": same_baseline, "reasons": issues,
                       "token_ids_equal": ids_equal if same_inputs else None,
                       "output_ids": sum(len(r[1]) for r in facts[0]) if same_inputs and ids_equal else None,
                       "counters_equal": counters_equal if same_inputs else None,
                       "metrics": timing,
                       "outcomes": [a.get("graded_outcome") for a in group] if contract["design"]["kind"] == "autonomous_task" else None,
                       "qualification": "single comparison per variant; descriptive only" if min(map(len, variants.values())) < 2 else
                                        "matched repetitions; no causal claim established by this gate"})
    pooled = len(strata) == 1 and strata[0]["matched"] and strata[0]["matches_baseline"]
    reasons = [] if pooled else (["different resolved profiles: pooled ABBA is not admissible"] if len(strata) > 1 else
                                ["comparison does not match a complete baseline contract"])
    return {"pooled_allowed": pooled, "reasons": reasons, "strata": strata,
            "numerical_parity": "not established; equal raw IDs only establish token agreement on the recorded tape"}


def admission_from_logs(lines):
    """B01 registration receipt plus authoritative final dispatch; old audit receipts stay readable."""
    receipt = None
    mapped = False
    fallback = None
    residency_events = []
    for line in lines:
        marker = "strata: gguf_gpu_admission "
        if marker in line:
            try:
                value = json.loads(line.split(marker, 1)[1])
                if value.get("schema_version") == 1 and value.get("scope") == "registration":
                    receipt = value
                    mapped, fallback = False, None
            except (ValueError, AttributeError):
                continue
        if "prompt experts use Q8_1 MMQ on registered GGUF roles" in line:
            mapped, fallback = True, None
        if "strata verify: layers [" in line and ("have experts out of VRAM" in line or "are 100% VRAM resident again" in line):
            residency_events.append(line.strip())
        if "direct GGUF role fallback to CPU/VRAM" in line:
            mapped = False
            fallback = line.split("direct GGUF role fallback to CPU/VRAM", 1)[1].strip(": ") or "unspecified"
    result = copy.deepcopy(receipt) if receipt else {}
    if residency_events:
        result["residency_events"] = residency_events
    if fallback:
        result.update(route="cpu_vram", final_route="cpu_vram", fallback_reason=fallback)
    elif mapped:
        result.update(route="mapped", final_route="mapped", fallback_reason="none")
    else:
        # Registration by itself does not prove that the verifier/MMQ admitted the final path.
        result["final_route"] = "unknown"
    return result
