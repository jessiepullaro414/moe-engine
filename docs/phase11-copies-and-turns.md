# Phase 11: the expert copies, batch sizes, and conversations

2026-12-01. Target laptop, Inkling 2 Mini UD-IQ4_XS, our native build, after
[phase 10](phase10-prompt-reading.md) (prompts read on the GPU at ~170 t/s). The question was how
to make the expert copies cheaper. The answer turned out to be elsewhere: **a conversation's
later turns were re-reading the whole prompt**. Two checkpoints fix that (31–35 s → 1.4–3.7 s per
turn), and a raised offload threshold keeps short prompts on the CPU.

## Where a prompt batch's time goes

`tools/linuxpc/sched_profile_patch.py` adds `GGML_SCHED_PROFILE` timing to the scheduler (a
measuring build in `~/src/llama.cpp-prof`; it waits for the GPU after each step, so overlap is
removed); `tools/linuxpc/profile-prefill.sh` runs two 4,096-token prompts.

| Setup | Per batch | Expert copies to the GPU | GPU compute | CPU, other copies |
|---|---:|---:|---:|---:|
| Service: `-ub 1024`, looped layers 6, 7 on the GPU (6 batches) | 5.97–6.19 s | 160 copies, 24.36 GB, 4.16–4.24 s = 5.74–5.86 GB/s | 1.71–1.95 s | < 0.03 s |
| `-ub 2048`, layer 6 on the GPU (warm batches) | 8.16–8.96 s | 172 copies, 26.07 GB, 4.33–5.07 s | 3.42–3.85 s | < 0.07 s |

GPU compute is ~1.85 ms per token; the copies are a fixed ~4.2 s per batch.

## Can the copies go faster? No

- **The link.** PCIe 4.0 x8 (phase 10). Pinned copies run at a flat 7.11–7.28 GB/s from 1 MiB to
  64 MiB blocks (16 blocks each, so 16 MiB to 1 GiB of pinned memory touched). If IOMMU
  translation were the limit, bigger footprints would be slower; they aren't, so `iommu=pt` (a
  reboot) isn't worth trying.
- **Pinned staging.** [`tools/cost-bench/staged-bench.cu`](../tools/cost-bench/staged-bench.cu):
  2 GiB of the memory-mapped model file, warm, to the GPU in 512 MiB pieces.

  | Method | GB/s (median of 3) |
  |---|---:|
  | Plain `cudaMemcpyAsync` from the mapping (what llama.cpp does) | 5.87 |
  | Ring of pinned buffers, 4–32 MiB × 2–4, one memcpy thread | 5.54–5.88 |
  | The same, two memcpy threads | 5.13–5.47 |

  Copying into pinned memory costs a pass over RAM of its own; the driver's pageable path already
  does the same. Only data that stays pinned reaches 7.2 GB/s, and 13 GiB of experts can't stay
  pinned in 14 GiB of RAM. Not built.
- **Overlapping copies with compute** would hide up to ~1.9 s a batch, but needs a second expert
  copy (~450 MiB) on the GPU at once, which the 4 GB card doesn't have next to two looped layers.

## Batch sizes and an 8-bit KV cache

The limit of what fits lies between 3,559 MiB of buffers (works) and 3,653 MiB (`-ub 2048` with
layers 6, 7 and a q8_0 KV cache: allocates, then "CUDA error: the resource allocation failed").

`tools/linuxpc/bench-prefill-server.sh`, 1,013- and 4,092-token prompts twice each from an empty
page cache, then the 7-prompt generation benchmark:

| Setup | 4,092 tokens, steady | Generation | First prompts after a cold start |
|---|---:|---:|---:|
| **Service** (`-ub 1024`, layers 6, 7) | 169.8, 171.0 t/s | 16.1 t/s | 112.6 t/s, then full speed |
| `-ub 1536`, layers 6, 7, q8_0 KV (3,551 MiB) | 170.3 t/s | 15.9 t/s | 11.2, 21.4, 51.7 t/s |
| `-ub 2048`, layer 6 | 253.1 t/s | 15.4 t/s | 9.6, 21.5, 81.6 t/s |
| `-ub 1024`, layers 6, 7, q8_0 KV | 168.8, 170.3 t/s | 16.0 t/s | 77.0 t/s |

`-ub 2048` with one looped layer is repeatably faster on long prompts (248.4, 252.5, 253.1 t/s in
three sessions) but generates 4–5% slower and starts very slowly from a cold page cache. `-ub 1536`
gained nothing measurable. Why the large-batch setups start so badly from cold isn't understood.

The 8-bit KV cache (`kld-check.sh` with `KVQ8=1`, GPU offload at `-ub 512`, against the CPU path):

| Against the CPU path | Control (CPU, `-ub 256`) | GPU offload | GPU offload, q8_0 KV |
|---|---:|---:|---:|
| Mean KLD | 0.002924 | 0.002866 | 0.003401 ± 0.000294 |
| Same top token | 98.80% | 98.85% | 98.68% |
| Perplexity (reference 1.7932) | 1.7930 | 1.7906 | 1.7980 (+0.27% ± 0.16%) |

A small but measurable loss, for no speed. Not used.

## Conversations re-read everything

A two-turn test against the service showed turn 2 re-reading all 4,383 tokens. The chat template
leaves the model's earlier reasoning out of the next prompt, so the new prompt differs from the
cached one partway through, and Inkling's sliding-window layers can only roll back to a saved
checkpoint; phase 9 had turned checkpoints off (`-ctxcp 0`) to save RAM.

[`tools/linuxpc/bench-multiturn.sh`](../tools/linuxpc/bench-multiturn.sh) +
`bench_multiturn_client.py`: 4 turns over ~14 KB of `ggml-backend.cpp`, earlier answers sent back
without their reasoning, as chat clients do, 800 tokens max per answer.

| Turn | `-ctxcp 0` | `-ctxcp 2` | `-ctxcp 4` |
|---|---|---|---|
| 1 | 5,027 read, 32.6 s | 5,027 read, 32.8 s | 5,027 read, 32.0 s |
| 2 | 5,140 read, 30.9 s | 120 read + 5,023 reused, 5.4 s | the same, 5.4 s |
| 3 | 5,164 read, 34.7 s | 28 read + 5,139 reused, 1.4 s | 28 + 5,139, 1.5 s |
| 4 | 5,190 read, 34.7 s | 30 read + 5,163 reused, 1.3 s | 30 + 5,163, 1.3 s |
| Generation | 15.2–15.3 t/s | 15.3–15.4 t/s | 15.2–15.3 t/s |
| Peak RSS | 13.23 GiB | 13.14 GiB | 12.89 GiB |

Each checkpoint is 163.7 MiB at these lengths. Two are enough for this pattern; the RAM cost
doesn't show in the peak. Restoring a checkpoint restores the exact state, so output is unchanged.

## Short prompts stay on the CPU

Turn 2 took 5.4 s for 120 tokens: any batch of 32 tokens or more (`GGML_OP_OFFLOAD_MIN_BATCH`,
default 32) copies every expert to the GPU. Prompts of 64–512 tokens (`bench-prefill-server.sh`
with `SIZES=64,128,256,512`, warm second runs):

| Prompt | GPU route (default) | CPU route |
|---|---:|---:|
| 64 tokens | 4.7 s | 2.0 s |
| 108 tokens | 4.6 s | 2.8 s |
| 243 tokens | 4.8 s | 6.3 s |
| 495 tokens | 5.1 s | 15.8 s |

Break-even is ~175 tokens; the service sets `GGML_OP_OFFLOAD_MIN_BATCH=192`. The two routes give
the same output (phase 10's KL check).

## The service now

[`tools/linuxpc/llama-inkling.service`](../tools/linuxpc/llama-inkling.service): as phase 10, plus
`-ctxcp 2` and `Environment=GGML_OP_OFFLOAD_MIN_BATCH=192`. The 4-turn conversation against it:

| Turn | Read | Time to read | Generation |
|---|---|---:|---:|
| 1 | 5,027 tokens | 33.7 s | 15.3 t/s |
| 2 | 120 new + 5,023 reused | **3.7 s** | 15.4 t/s |
| 3 | 28 new + 5,139 reused | 1.4 s | 15.5 t/s |
| 4 | 62 new + 5,163 reused | 2.2 s | 15.6 t/s |

Not measured: conversations longer than the 8,192-token context, several clients at once (one
slot), output quality of IQ4 itself.

## 32k context for coding agents

Zed's agent sent 13,238 tokens on its first request (its instructions and tool list), against the
service's 8,192. What fits at `-c 32768` (`probe-buffers.sh` with `CTX=`, `-ub 1024`):

| Setup | VRAM | |
|---|---:|---|
| **q8_0 KV, looped layer 6 on the GPU** | 3,419 MiB | fits |
| f16 KV, no looped layer on the GPU | 3,499 MiB | fits |
| q8_0 KV, layers 6, 7, `-c 24576` | — | CUDA out of memory |
| f16 KV, layer 6, `-c 24576` | 3,741 MiB | too close to the limit |

`bench-prefill-server.sh` with `CTX=32768 SIZES=4096,12000`:

| Setup | 11,987-token prompt | 4,092-token prompt | Generation | NVMe read while generating |
|---|---:|---:|---:|---:|
| **q8_0 KV, layer 6** | 154.4, 154.6 t/s (77.6 s) | 136.4, 159.6 t/s | 15.4 t/s | 178 MB |
| f16 KV, no looped layer | 32.6, 29.8 t/s | 41.0, 25.3 t/s | 9.2 t/s | 42,176 MB |

With every expert on the CPU the IQ4 experts no longer fit in RAM and thrash. The service now runs
`-c 32768 -ctk q8_0 -ctv q8_0` with layer 6 on the GPU: four times the context for 0.7 t/s of
generation and the q8_0 KV cache's +0.27% perplexity (above).
