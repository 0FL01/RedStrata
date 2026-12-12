"""Read run-config engine options without turning the launch argv into a dictionary.

The engines consume values even when they look like flags. Keep the switches (no value)
from generate.cpp, q36_engine.cu and poly/main.cpp here; assume one value for unknown
options so a newer engine's path or prompt is not accidentally split.
"""
from __future__ import annotations

import re
from pathlib import Path


_SWITCHES = set("""
    --help --serve --greedy --vision --no-ple --ple-sync-submit --kv-grow --no-kv-grow
    --stream-token --check-logits --gr-fp32-activations --gr-native-mmvf --native-bf16
    --native-bf16-extra --native-ple-key --native-moe-combine --native-gdn --native-flash-attn-short
    --native-qsa-indexer --native-qsa --native-rope --native-ple-postops --native-router --cpu-oracle-q8-0
    --no-capture --no-pool --sync-every-layer --stage-timing --graph-only --gpu-only-full --no-host-worker
    --no-ple-prefetch --coupled-draft --no-coupled-draft --remote-expert-opt --no-split-rows
    --no-prefill-borrow --vram-elastic --trim-stage-weights --batch-mtp --native-mtp --stop-eos
    --split-skip-if-fits --session-save-reclaim --native-turn-cache --prompt-cache-tail --prompt-cache-spread
    --prefill-head-alias --expert-cache-cpu-order --expert-cache-per-layer --no-hit-poke --gpu-stages
    --mmap-experts --resident-cpu-experts --resident-experts --stats --shared-late --keep-canonical
    --no-token-graph --no-fused-gr --no-fast-attn --no-publish-kernel --no-fused-gdn --no-fast-select
    --no-graph --no-warmup --disk-sessions --vram-pool --no-gpu-experts --any-node --lock-experts
    --no-graphs --kv-whole --lookup-epoch --no-draft --hot-cache --no-hot-cache
""".split())
_OPTION = re.compile(r"(--[A-Za-z0-9][A-Za-z0-9-]*)(?:(?:\s+|=)(\S.*))?")
_ALIASES = {"--slots": "--batch", "--ctx": "--max-context"}


def poly_engine(cfg: dict) -> bool:
    """Installed builds may carry the short commit hash; strata-glm was the name before 10-05."""
    path = Path(str(cfg.get("exe") or ""))
    return path.stem.lower() in ("strata-poly", "strata-glm") or re.fullmatch(
        r"strata-poly-[0-9a-f]{8}(?:[0-9a-f]{4})?(?:\.exe)?", path.name.lower()) is not None


# q36_engine.cu accepts mixed-family launch files. Unknown options there
# consume a following plain value, never the next option.
_Q36_VALUES = set("""
    --model --native --max-new --pool-workers --gpu --max-context --ctx --chunk --prefill
    --tokens --n --force --emb --dump-full-logits --bench-pp --bench-tg --mtp --draft-vocab
    --batch --slots --expert-vram --cpu-threads --expert-slots --hybrid-rows
""".split())


class EngineArgs:
    """Normalized argv, last scalar values across aliases, and original slices for targeted edits."""

    def __init__(self, args: list, *, poly: bool = False, q36: bool = False):
        self.argv = []
        self.joined = []
        self.values = {}
        self.spans = {}
        i = 0
        while i < len(args):
            start, token = i, args[i]
            i += 1
            match = _OPTION.fullmatch(token) if isinstance(token, str) else None
            if not match:
                self.argv.append(token)
                continue
            flag, joined = match.groups()
            self.argv.append("--max-context" if flag == "--ctx" else flag)
            n = 0 if flag in _SWITCHES or (poly and flag == "--dump-layers") else 1
            if q36 and flag not in _Q36_VALUES and i < len(args) and str(args[i]).startswith("--"):
                n = 0
            elif flag == "--control-vector-layer-range":
                n = 2
            if joined is not None:
                self.joined.append(token)
                value = joined.strip()
                self.argv.append(value)
                n = max(0, n - 1)
            else:
                value = args[i] if n and i < len(args) else None
            end = min(len(args), i + n)
            self.argv.extend(args[i:end])
            i = end
            key = _ALIASES.get(flag, flag)
            self.values[key] = value
            self.spans.setdefault(key, []).append((start, i))

    @classmethod
    def from_config(cls, cfg: dict) -> EngineArgs:
        args = cfg.get("args")
        return cls(args if isinstance(args, list) else [], poly=poly_engine(cfg), q36=cfg.get("arch") == "qwen35moe")
