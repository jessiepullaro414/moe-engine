# Phase 5: llama.cpp already has the expert cache

2026-11-30.

## What I found

Upstream llama.cpp (our pinned `b12865`) already has a GPU cache for MoE
experts kept in host memory: `--moe-cache-mib N`, documented in
`engine/docs/moe-cache.md`, code in `src/llama-moe-cache.cpp` (1,101 lines).
It arrived in PR #29887 and grew from there:

| PR | Change |
|---|---|
| #29887 | GPU cache for MoE experts kept in host memory |
| #30112 | multiple GPUs |
| #30637 | LRU replaced by a 50/50 SLRU |
| #31233 | "LRFU/MQ-like hybrid", ClassLRU |
| #30966 | missed experts can run on the CPU (`--moe-cache-cpu-share`), tuning script |
| #31888, #32157, #32636, #33133 | scheduling, graph and multi-backend fixes |

It keeps recently and repeatedly used experts of host-resident layers in VRAM
for small batches (decoding), uploads misses (or runs a share on the CPU), and
lets large batches upload what they use. `scripts/moe-cache-tune.py` replays
recorded routing (`LLAMA_MOE_CACHE_TRACE`) through a copy of the cache logic,
much like our Phase 4 simulator.

**Phase 1's survey should have found this** before Phases 3 and 4 were built
around a cache that "llama.cpp can't do". The traces, prompt set and
simulator are still useful (below), but the engine work the plan calls Phase 5
is done upstream and maintained there. It has **no prefetching, prediction or
saved profiles**: it reacts to misses only.

## Measured: upstream MoE cache vs the layer split

`tools/bench-moe-cache.sh`: one prompt per family (`benchmarks/bench-prompts.jsonl`,
7 prompts), 512 generated tokens each, greedy, one process so the cache stays
warm across prompts. Experts all in pinned host memory for the cache runs
(`-cmoe -lm none`). Generation speed over all 3,584 tokens; peak VRAM is the
whole GPU, Windows included.

| Setup | Expert VRAM | Generation t/s | Peak VRAM | vs layer split |
|---|---:|---:|---:|---:|
| `-ncmoe 12` (layer split) | 4.74 GiB | 27.9 | 6,921 MiB | |
| `--moe-cache-mib 4854` | 4.74 GiB | **35.7** | 6,937 MiB | **+28%** |
| same + `--moe-cache-cpu-share 0.5` | 4.74 GiB | 35.3 | 6,937 MiB | +27% |
| `-ncmoe 10` (layer split) | 5.53 GiB | 31.4 | 7,731 MiB | |
| `--moe-cache-mib 5663` | 5.53 GiB | **40.9** | 7,739 MiB | **+30%** |
| `--moe-cache-mib 4045` | 3.95 GiB | 29.7 | 6,113 MiB | +22% vs 24.25 (`-ncmoe 14`, sweep) |

The fastest setting on this laptop is now `-cmoe -lm none --moe-cache-mib 5663`:
**40.9 t/s on coding work, against 33.6 for the best layer split**. Sending half
the misses to the CPU didn't help: with pinned experts the upload is fast
enough, as upstream's docs predict.

## How the simulator held up

(Superseded: [phase6-prefetch.md](phase6-prefetch.md) replays upstream's own
cache with its own fitted time model, within 0.4% of these measurements.
Upstream hits 86 / 92 / 95% on this coding work; the Phase 4 simulator's hit
rates were close, its costs were not.)

| | Simulator | Measured |
|---|---:|---:|
| Layer split at 4.74 GiB | 28.1 | 27.9 |
| Layer split at 5.53 GiB | 32.2 | 31.4 |
| LRU cache at 4.74 GiB (CPU computes misses) | 53.1 | 35.7 (upstream ClassLRU, uploads misses) |
| Oracle at 4.74 GiB | 79.0 | |

The layer split matches (the model was fitted to it). The cache doesn't: the
simulator was about 50% too optimistic. Possible reasons, not yet separated:

- Upstream uploads misses (1.02 ms each, on the critical path); the simulator
  charged 0.40 ms per miss on the CPU.
- Upstream's policy (ClassLRU) and hit rate may differ from the simulated LRU;
  its hit rate wasn't in our logs.
- Real costs the simulator leaves out (cache bookkeeping, prefill batches,
  per-layer slot-map copies).

## What this means for the project

- **Phase 5 = adopt upstream's MoE cache.** Don't write our own. The baseline
  to beat is now `--moe-cache-mib`, not `--n-cpu-moe`.
- **Our remaining contribution is Phases 6 and 7 on top of it:** predicting and
  prefetching experts before the router asks (the simulator's gap between LRU
  and the oracle is large), and warm-starting the cache from a saved coding
  profile. Both would be changes to `llama-moe-cache.cpp`, small enough to
  offer upstream.
- **First, calibrate:** record upstream's routing and hit rate on our prompts
  (`LLAMA_MOE_CACHE_TRACE`, its tuning script), add upload-on-miss and
  ClassLRU to the simulator, and check it reproduces 35.7 / 40.9 t/s before
  trusting it to rank prefetch ideas.
