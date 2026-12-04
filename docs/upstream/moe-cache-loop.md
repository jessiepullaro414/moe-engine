# Upstream: moe-cache : share the slots of looped layers that run the same experts

Not submitted. Branch `up/moe-cache-loop` (one commit on llama.cpp master `59b716523`, 2026-12-03),
patch `patches/master-59b716523/0001-moe-cache-share-the-slots-of-looped-layers-that-run-.patch`.

## Notes for the owner (not for the PR)

- **An open upstream PR does the same thing.** #33130 "moe-cache : deduplicate physical expert banks across
  looped MoE layers" (open, last updated 2026-11-29) aliases looped layers to one physical layer and shares
  its slot maps. An earlier one, #33072, was closed. AGENTS.md says not to open a PR when an open one covers
  the same problem; the usual route is to test and comment on #33130 yourself. Do not submit this branch
  unless #33130 is closed or you can show something it lacks.
- Differences I can see from reading #33130's diff (not tested by me): it shares the slot map tensors of the
  physical layer between passes; this patch gives every pass its own slot map tensor so the scheduler still
  copies a slot map for each lookup, and advances the layer clock once per token, not once per pass. It
  also adds `LLM_ARCH_COHERE2MOE` and a "Host experts ubatch2" case to the test; this patch only adds
  `INKLING2_LOOP` to `host_experts_test`. I did not build #33130.
- Rebase: independent of the bias patch in meaning, but the commit does not apply to master alone: the
  context lines next to the bias patch's `biases` map conflict. I resolved that by hand (dropping the
  bias lines); the resulting change to the file is line-for-line the same as the stacked commit. Both orders
  apply cleanly once the bias patch is in.
- AI disclosure and the one-open-PR limit: see the bias note.

## PR text

Title: `moe-cache : share the slots of looped layers that run the same experts`

```markdown
## Overview

The passes of a looped layer (inkling2_loop) run the same expert tensors, but the MoE cache treated each pass as its own layer: it counted the host experts once per pass, sized its budget for that, and could cache and upload the same expert once per pass. A layer whose experts are the same tensors (on the same device) as an earlier layer's now uses that layer's slots, slot map and LRU keys.

On Inkling-2-Mini UD-Q2_K_XL with `--moe-cache-mib 1536` this doubles the share of experts that fit (about 9% to 20% of the experts per layer), raises the hit rate from 54% to 78% and generation from 13.2 to 21.7 t/s. The output is unchanged.

## Additional information

A pass keeps its own slot map tensor, so the scheduler still copies a slot map for each lookup and the copy callback still plans for each one. The layer clock advances once per token, not once per pass, so ages still compare across layers when choosing victims. `test-llama-archs` now also runs inkling2_loop with host experts and the MoE cache.

<details>
<summary>Measurements</summary>

RTX 3070 Ti Laptop GPU (8 GB), Intel i9-12900H, 24 GB RAM, Linux (WSL2), CUDA build of master 59b716523. Inkling-2-Mini-UD-Q2_K_XL, `-ngl 99 -fa on -c 8192 -ub 256 --no-op-offload -n 512 -cmoe -lm none --moe-cache-mib 1536`, 7 coding prompts x 512 greedy tokens. Order master, patch, patch, master:

| | master | with this change |
|---|---:|---:|
| host experts counted by the cache | 15582 MiB | 7523 MiB |
| slots per layer | 8.6-9.8% | 19.5-20.2% |
| hit rate (ubatch <= 8) | 54.09% | 78.22% |
| uploaded | 1.52 TiB | 0.70 TiB |
| generation | 13.2, 13.1 t/s | 21.7, 21.8 t/s |

The output hash over all 7 prompts is the same on master and with the change. For reference, the run without the cache runs at 8.9 t/s and its output differs from the cached runs (experts on the CPU instead of the GPU).

</details>

<details>
<summary>Tests</summary>

`test-llama-archs` passes with the change (443 of 443, 3 runs with random seeds; the two added cases are inkling2_loop "Host experts" and "MoE cache", NMSE 1.1e-7 and 1.7e-8). It passes on master too (441 of 441); the new cases test correctness, not the saving. `test-backend-sched`, `test-alloc`, `test-opt`, the chat and arg tests pass. Not tested: several GPUs, `--moe-cache-cpu-share` above 0, other looped architectures, perplexity.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. The code, the benchmark scripts and this description were written with Claude (Anthropic) and the benchmarks were run on my machine. [owner: say here what you reviewed yourself]

_Written with Claude Sonnet 5.5_
```

## Measured and not measured

Measured: all table rows (`tools/upstream/loop-ab.sh`, `trace-run.sh`), `uploaded` from the cache's own log
(1,552,702 MiB and 716,522 MiB). Inferred: the description of #33130's design (read, not run).
