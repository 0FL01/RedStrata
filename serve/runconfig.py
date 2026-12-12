"""serve/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from PolyStrata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  Model settings are read again on a switch (#37); server
settings are read only at startup, from the config the server starts with.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from serve.engine_args import EngineArgs, poly_engine

STARTUP_ONLY = {"lazy_load", "api_monitor", "switch_on_request", "open_browser"}
NOTE = ("Restart the server with this config to apply all changes. Switching to this model also applies "
        "model settings, but not settings marked ‘Server startup only’.")

# (key, kind, help).  kind: "bool", "int>=0", "num>=0", ("enum", values), "names", or ("sampling", check) for a key
# of the "sampling" block, ("arg", flag) for an engine option kept in "args".
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"),
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "1..64"), "Default top_k for requests that send none (1-64; 0 = no limit with strata-poly)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Default min_p for requests that send none"),
    ("reasoning_budget_tokens", "int>=0", "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("fit_max_tokens", "bool", "Shorten a max_tokens that does not fit the context instead of answering 400"),
    ("drop_oldest", "bool", "Leave out a conversation's oldest turns when it no longer fits the context, instead of "
                            "answering 400 (the system prompt and the last turn stay)"),
    ("truncate_middle", "bool", "Trim the middle of an oversized text prompt, keeping its beginning and ending"),
    ("preserve_thinking", "bool", "Keep the thinking of earlier turns in the prompt (templates that support it: "
                                  "Qwen3.6, Ornith, Tiel Coder)"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]),
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]),
     "Where a non-default reasoning effort goes: start (the default) or end (can improve prefix reuse)"),
    ("aliases", "names", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("lazy_load", "bool", "Start unloaded; the first request loads the model and any non-elastic vision encoder "
                          "(--lazy also enables this)"),
    ("engine_silence_s", "num>=0", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Keep the last 100 requests' prompts and answers in memory for /api-monitor "
                            "(--api-monitor also enables this)"),
    ("switch_on_request", "bool", "List every installed model in /v1/models and load the one a request names, the "
                                  "loaded one stopped first (--switch-on-request also enables this)"),
    ("open_browser", "bool", "Off blocks --open. On or default allows it but does not open a browser without --open"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"),
     "VRAM in MiB to reserve for other programs (default depends on engine and GPU; replica args can override this)"),
]
SPEC = {k: kind for k, kind, _ in EDITABLE}


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] == "arg":
        v = EngineArgs.from_config(cfg).values.get(kind[1])
        return int(v) if isinstance(v, str) and v.isdecimal() else v
    return cfg.get(key)


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, help_ in EDITABLE:
        if key == "vram_reserve_mib" and cfg.get("arch") == "qwen35moe":
            continue
        k = kind[0] if isinstance(kind, tuple) else kind
        if key in STARTUP_ONLY:
            help_ = "Server startup only: " + help_
        out.append({"key": key, "value": value_of(cfg, key), "help": help_,
                    "kind": "number" if k in ("sampling", "arg", "int>=0", "num>=0") else k,
                    **({"choices": kind[1]} if k == "enum" else {})})
    note = NOTE
    if "--native-mtp" in EngineArgs.from_config(cfg).values:
        note += (" Native MTP (W2) does not use --suffix-draft or legacy checkpoint spacing. "
                 "Native parking uses STRATA_NATIVE_PARK_MIB, not --conversation-cache-mib.")
    return {"file": Path(path).name, "keys": out, "note": note}


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key == "vram_reserve_mib" and cfg.get("arch") == "qwen35moe":
        raise ValueError("Qwen3.6 uses --expert-vram (GiB), not --vram-reserve-mib; set it with setup")
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=0 if poly_engine(cfg) else 1, hi=64)   # strata-poly: 0 is no limit


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "arg":
            flag = kind[1]
            spans = EngineArgs.from_config(new).spans.get(flag, [])
            if (v is None and not spans) or (v is not None and value_of(new, key) == v):
                continue
            # Edit only this scalar, never reserialize the normalized argv. Remove all
            # shadowed values too, so clearing it cannot revive a previous reserve.
            args = new.setdefault("args", [])
            if not isinstance(args, list):
                raise ValueError('"args" must be a list of engine arguments')
            if not spans:
                args.extend([flag, str(v)])
            else:
                i, end = spans[-1]
                args[i:end] = [] if v is None else [flag, str(v)]
                for i, end in reversed(spans[:-1]):
                    del args[i:end]
        elif value_of(new, key) == v:
            continue
        elif isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new["sampling"] = s
            else:
                new.pop("sampling", None)
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
