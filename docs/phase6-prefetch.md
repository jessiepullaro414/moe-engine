# Phase 6 (first pass): calibration against upstream's cache, and prefetch

2026-11-30. Builds on [phase5-upstream-cache.md](phase5-upstream-cache.md).

## Calibration: now exact

Upstream's `scripts/moe-cache-tune.py` (`tools/run-tune.sh`) ran `llama-server`
6 times on this laptop and fitted its time model:

> uploads 11.6 GiB/s, CPU 19.9 GiB/s, CPU part 1.17 ms, overlap −9.8 ms/GiB,
> rest **19.59 ms per token**, fit within 1.1%. Recommended
> `--moe-cache-mib 4864 --moe-cache-cpu-share 0` (38.9 t/s on its prose prompt).

`tools/bench-moe-cache-trace.sh` ran our 7 coding prompts with upstream's
routing trace (`LLAMA_MOE_CACHE_TRACE`) and hit statistics (`-lv 4`).
`analysis/upstream_replay.py` imports the tuning script as a library and
replays that routing through its copy of the cache (ClassLRU) with its fitted
model:

| Cache MiB | Measured t/s | Predicted t/s | Error | Hits (cache log) | Hits (replay) |
|---:|---:|---:|---:|---:|---:|
| 4045 | 29.9 | 29.7 | −0.4% | 86.2% | 86.2% |
| 4854 | 35.7 | 35.7 | +0.1% | 91.7% | 91.7% |
| 5663 | 41.0 | 41.0 | −0.0% | 95.3% | 95.3% |

On coding work upstream's ClassLRU hits *more* often than my Phase 4 LRU
(86 / 92 / 95% against 80 / 88 / 93%). The Phase 4 simulator got hits roughly
right but costs badly wrong. That simulator is retired; this replay replaces it.

## Next-layer prefetch: not worth it here

While layer *l* runs, upload the experts most likely in layer *l+1*, given
the experts layer *l* picked, from a co-occurrence table learned on the other
task families only. The prefetched experts enter ClassLRU like a use (they
never evict what layer *l* is using). Prefetch uploads are charged at α × a
demand upload: α = 0 if fully hidden behind compute, 1 if not hidden at all.

Held-out coding families, first 200 generated tokens of each of the 48 prompts
(9,600 tokens):

| Cache MiB | Prefetch | Prefetches useful | t/s α=1 | t/s α=0.5 | t/s α=0 |
|---:|---|---:|---:|---:|---:|
| 4854 | none | | 33.7 | 33.7 | 33.7 |
| 4854 | ≤ 2 per layer, p ≥ 0.10 | 81% | 33.3 | 33.7 | 34.1 |
| 4854 | ≤ 2 per layer, p ≥ 0.05 | 56% | 28.0 | 31.1 | 35.0 |
| 5663 | none | | 38.7 | 38.7 | 38.7 |
| 5663 | ≤ 2 per layer, p ≥ 0.05 | 58% | 34.8 | 37.0 | 39.5 |
| 4045 | none | | 28.3 | 28.3 | 28.3 |
| 4045 | ≤ 2 per layer, p ≥ 0.05 | 55% | 21.4 | 25.1 | 30.4 |

At best +4% (4854 MiB) or +7% (4045 MiB), and only if prefetch copies are
completely hidden. Confident predictions are accurate (80%) but rare; looser
ones waste half their uploads. Upstream's ClassLRU already captures most of
what the next layer will want.

## The real limit: fixed cost per token

The fitted model gives every token **19.6 ms** that no hit rate changes. Even
with every expert in VRAM, the cache setup would top out near **51 t/s**. At
4854 MiB the misses cost about 10 ms per token on top of that.

For comparison, the layer-split fit (baseline sweep) put a token with no CPU
layers at about **8.6 ms**. If both fits are right, routing every layer through
the cache costs roughly **11 ms per token, ~0.45 ms per layer**, much more
than the 0.04 ms an empty GPU↔CPU hop measured. Candidates (not yet tested):

- the per-layer host step: read the selected ids, update the slot map, copy
  it back, before the layer's expert matmuls can start;
- more graph splits per token, which may also stop CUDA graphs from being used;
- bookkeeping in the copy callback.

Removing all of it would take 4854 MiB from 35.7 to about 54 t/s, a far bigger
win than any prefetch. **Next step: profile a cached decode token** (Nsight
Systems, or llama.cpp's own timing) to see where the 11 ms goes.

## The overhead, measured directly

`tools/ab-cache-overhead.sh`, 2 coding prompts, 256 generated tokens each:

| Setup | ms / token | t/s |
|---|---:|---:|
| All experts on the CPU (`-ncmoe 24`, default load) | 61.2 | 16.3 |
| Same, pinned (`-ncmoe 24 -lm none`) | 68.0 | 14.7 |
| Same work through the cache (`-cmoe -lm none --moe-cache-mib 256 --moe-cache-cpu-share 1`) | 81.1 | 12.3 |
| `-ncmoe 12` | 37.3 | 26.8 |
| `-ncmoe 12`, CUDA graphs off | 36.0 | 27.8 |
| `--moe-cache-mib 4854` | 31.1 | 32.2 |
| `--moe-cache-mib 4854`, CUDA graphs off | 35.0 | 28.5 |

- **The cache adds about 13 ms a token (~0.55 ms per layer)** for the same
  CPU work, which confirms the 11 ms inferred above. Its per-layer step
  (`llama_moe_cache::impl::copy` in `src/llama-moe-cache.cpp`) reads the
  selected ids back and calls `ggml_backend_synchronize` on every layer, then
  plans, queues uploads and copies the slot map; that's the prime suspect.
- **CUDA graphs are worth ~4 ms a token to the cache**; the layer split doesn't
  benefit from them.
- **Pinned load costs the CPU-only setup 6.8 ms**, probably because pinned host
  buffers skip the CPU's repacked MXFP4 kernels.
- `GGML_SCHED_DEBUG` split counting didn't work (wrong grep pattern); not needed.
- Not done yet: an Nsight Systems profile of a cached token to split the 13 ms
  between the sync, the host planning and the launches.

Charts of all of this: [charts.html](charts.html) (published privately as an
artifact).

## Where the 13 ms goes: Nsight Systems

`tools/profile-cache.sh` (one coding prompt, 160 generated tokens, `nsys profile
-t cuda,osrt --cuda-graph-trace=node`), broken down by `analysis/profile_token.py`
over the generation window only. Both runs came out at 32.7 ms per token; the
cache's warm-up is short here.

| Per generated token | Layer split (`-ncmoe 12`) | Expert cache (4854 MiB) |
|---|---:|---:|
| Graph splits (scheduler's `sched_reserve` line, `-lv 4`) | 26 | **170** (~7 per layer) |
| Graph nodes | 1,353 | 1,497 |
| `cudaStreamSynchronize` calls | 66 | **246** (~10 per layer) |
| CUDA graph launches | 13.8 | 95.8 |
| `cudaMemcpyAsync` calls | 46 | 255 |
| Kernel time | 8.2 ms | 8.8 ms |
| Expert uploads (host to GPU) | | 126 MiB, 10.5 ms |
| GPU busy | 8.4 ms | 19.7 ms |
| GPU idle | 24.3 ms (the CPU is computing experts) | **13.0 ms**, in ~248 gaps of ~50 µs |
| `-ncmoe 24` for reference | 50 splits | |

**Answer:** the cache cuts each layer's graph into about 7 pieces, against about
1 per CPU layer for the layer split. At each boundary the CPU waits for the
GPU, does a little work (copies, the slot-map lookup, the next launch), and only
then starts the GPU again. That's ~248 idle gaps of ~50 µs a token, **13.0 ms of
idle GPU**, which matches the 13 ms the A/B measured. The cache's own
bookkeeping is cheap; the cost is the stop-and-go. CUDA graphs can't span a
boundary, so they're cut into ~4 small graphs per layer, which also explains why
turning them off hurts only a little.

Second finding: the expert uploads (10.5 ms here) run in line with the
kernels, not beside them. That's inherent to on-miss uploads: a layer can't run
before its missing experts arrive.

**Ideas for upstream** (not tested):
- With `--moe-cache-cpu-share 0` no expert runs on the CPU, yet the graph may
  still carry a CPU branch per layer. Building it only when the share is above 0
  could remove several splits per layer.
- The slot map lives in host memory and is read by a lookup the scheduler treats
  as a host weight, which forces a split. A device-side slot map, updated
  asynchronously, would need only one readback (the selected ids) per layer.
- Overlapping uploads for layer l+1 with layer l's compute needs a prediction,
  and Phase 6 found those weak, so this is the smaller lever.

## The 7 pieces were gpt-oss's expert biases (fixed with one flag)

`GGML_SCHED_DEBUG=2` prints the split listing through ggml's debug log, which
llama.cpp's logger drops; `moe-trace` now forwards it with
`MOE_TRACE_GGML_LOG=1` (`tools/dump-splits.sh`, `analysis/splits_summary.py`).
One layer of a generated token, before:

| Piece | Backend | Nodes |
|---|---|---|
| 1 | GPU | attention, router |
| 2 | GPU | slot-map lookup (host weight: copy callback, sync) + gate `MUL_MAT_ID` |
| 3 | **CPU** | gate bias `ADD_ID` |
| 4 | GPU | up `MUL_MAT_ID` |
| 5 | **CPU** | up bias `ADD_ID` |
| 6 | GPU | `SWIGLU_OAI` + down `MUL_MAT_ID` |
| 7 | **CPU** | down bias `ADD_ID` |

gpt-oss has per-expert biases (`ffn_{gate,up,down}_exps.bias`, 32 × 2880 f32,
368 KB each). `-cmoe`'s override regex moves them to host memory with the
weights, and the cache only caches weights (`llama_moe_cache_layer_experts`),
so the three bias adds run on the CPU: three round trips per layer.

Keeping the biases on the GPU, `-ot 'blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'`
placed **before** `-cmoe` (the first matching override wins), takes a generated
token from 170 splits to 26: one per layer. `tools/bench-bias.sh`, 7 coding
prompts, 512 tokens each:

| Cache MiB | Before | Biases on GPU | Gain | Whole layers, same VRAM |
|---:|---:|---:|---:|---:|
| 4045 | 29.9 | **37.1** | +24% | 24.25 (`-ncmoe 14`) |
| 4854 | 35.7 | **48.6** | +36% | 27.9 (`-ncmoe 12`) |
| 5663 | 41.0 | **56.8** | +38% | 31.4 (`-ncmoe 10`) |

Greedy output identical on 7/7 prompts, cache hit counts identical, peak VRAM
+18 to +32 MiB. Against the layer split at the same VRAM it's now +53 to +81%.

Profile after the fix (one prompt, 160 tokens, cold cache): 23.9 ms per token,
GPU idle 4.6 ms (75 gaps) instead of 13.0, 56 syncs instead of 246, kernels
9.1 ms, expert uploads 10.1 ms. What's left of the stop-and-go is the one
lookup per layer; uploads are now the largest cost.

**For upstream:** the proper fix is in the cache, not a flag: give each cached
layer a device copy of its expert biases (as it already does for weight
scales), or keep `*_exps.bias` off the host when the cache is on. Any MoE model
with expert biases is affected.

**A GPU-side lookup table** would remove the remaining per-layer wait, at most
~4.6 ms a token (~20%) on this profile. But misses then can't be uploaded
before the layer runs without the host, so kernels would have to read missed
experts straight from pinned RAM (zero-copy, measured 12.6 GB/s, about the
same as an upload), with the cache refilled asynchronously. That needs changes
to ggml's CUDA `MUL_MAT_ID` kernels (a per-expert pointer table), not only to
llama.cpp.

## Files

- `tools/run-tune.sh`: upstream tuning script on this machine (`/root/moe-engine/bench/tune`).
- `tools/bench-moe-cache-trace.sh`: coding runs with routing traces and hit stats
  (`/root/moe-engine/bench/moe-cache-trace`).
- `analysis/upstream_replay.py`: calibration and prefetch replay (`--quick` = first
  200 tokens per prompt).
