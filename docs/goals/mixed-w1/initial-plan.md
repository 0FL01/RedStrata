# Original plan — 2026-11-28

Frozen before implementation. For measurements, decisions and current status see the [living goal](../2026-11-28-native-mixed-w1.md).

1. Start from `3be84557`, the installed `0db4d974` text worker, production settings and private replay inputs. Trace W1 separately from prefill. Compare moving and fixed placement. Freeze the cache and total expert+KV budget for greedy comparisons.
2. Compare real routing and projection shapes to Strata's dedicated engine. Measure scale domain, memory traffic versus unpack/dot, ISA/resources, and a fused resident producer with unchanged mixed down. Do not assume SF4 and native NVFP4 have the same layout or math.
3. Use the exposed branch to select the next experiment (resident arithmetic, host misses, placement or overlap). Compare a candidate and stock in mirrored order; time without tracing. Repeat on a longer prefix/tool continuation. Use a general agent for independent review.
4. Integrate only a qualified change, gate across the RDNA2 family, rebuild, test and compare IDs, push to main and roll out with a rollback. Reprofile before the next experiment. Preserve GGUF, KV/session formats, other backends and serving auth.
