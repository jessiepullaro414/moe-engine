# Phase 12: generation, and what a coding agent waits for

2026-12-01/02. Target laptop, Inkling 2 Mini UD-IQ4_XS, the 32k service of
[phase 11](phase11-copies-and-turns.md) (q8_0 KV, looped layer 6 on the GPU). The owner's goal: the
4-bit model as fast as possible on this laptop **without losing accuracy**, so everything here either
keeps the arithmetic or was checked against it.

**Result:** a new agent thread with the same instructions and tools now starts in ~1 s instead of
~100 s, also after a service restart (two server patches' worth of checkpoint handling and a slot
saved to disk). Prompt batches after long generation are ~40% faster on average with a read-ahead
patch (likely, not proven). Generation itself is at this laptop's memory limits: ~64 ms a token.

## Threads

`bench-prefill-server.sh` with `GENREPS=2` (a warm-up pass, then the measured one), the 7 coding prompts:

| `-t` | 8 (default) | 12 | 16 |
|---|---:|---:|---:|
| Generation | **14.9 t/s** | 13.8 t/s | 12.7 t/s |

A first round without warm-up also gave 6 threads 14.1 and 4 threads 12.2 t/s. The default stays.

## Where a generated token's time goes

`sched_profile_decode_patch.py` (on top of phase 11's profiling build) averages the scheduler's
timing over 32 tokens; `profile-decode.sh`, 320 tokens after a ~160-token and a ~16,000-token prompt:

| Per token | Short context | 16k context |
|---|---:|---:|
| CPU: the experts of 45 layer runs | 42 ms | 42 ms |
| GPU: attention, routing, layer 6's experts, output | 20.4 ms | 24.2 ms |
| Copies between them (92 splits) | 1.35 ms | 1.33 ms |
| Wall | ~64 ms (15.3 t/s) | ~68 ms (14.5 t/s) |

The CPU reads ~1.65 GB of experts a token (45 × 8 × 4.27 MiB, estimated from the file's sizes) in
42 ms: ~39 GB/s, about what this laptop's dual-channel DDR4 delivers. Long context costs ~4 ms, on the GPU.

Nsight Systems (`profile-kernels.sh`, 64 tokens; the distro's `nsys` can't find its own importer, so
the script converts the `.qdstrm` by hand; `nsys_summary.py`), GPU kernel time per token:

| | ms | |
|---|---:|---|
| `mul_mat_vec_q` on Q8_0 | 7.7 | the dense weights, 48 layer runs |
| `mul_mat_vec_q` on Q6_K | 2.5 | output head and some dense weights |
| `mul_mat_vec_q` on the experts | 0.8 | layer 6, 3 runs |
| `depth_mix`, `loop_ctrl_up`/`down` | 2.9 | Inkling's looped-layer kernels, 8–11 µs a launch |
| `flash_attn_ext_vec` | 0.5 | |
| ~3,000 other small kernels | ~5 | adds, copies, norms, convolutions, quantize |

The matrix products move ~2 GB a token through the A2000's ~192 GB/s: at the limit. CUDA graphs are
in use (45 launches a token). The looped-layer kernels run one block per query per token (`depth_mix`)
or recompute shared sums in every block (`loop_ctrl_down`); tightening them might save 1–2 ms (2–3%).
Not done.

## Things that turned out not to matter

- **Tool definitions.** Same request, with and without 8 tools (`bench_tools_overhead.py`, 4
  alternating repeats): 14.7–15.2 against 15.2–15.4 t/s. With both prompts cached first: 15.30 against
  15.39. The ~3% is page-cache churn from reading the longer prompt on the GPU route, not the tool
  handling. (The lazy-grammar trigger does run a `std::regex` over the whole generated text every
  token, `llama_grammar_trigger_pattern::find`; at these lengths it doesn't show.)
- **Sampling.** Temperature 0.7/top-p 0.95, temperature 1.0, top-k off: 14.1–14.9 t/s against
  14.1–14.5 greedy with the same tools.
- **Speculative decoding from the prompt** (`bench-spec.sh`, no draft model: Inkling has no MTP heads):

  | Task (warm pass) | none | `ngram-simple` | `ngram-mod` |
  |---|---:|---:|---:|
  | Rename a variable in a function | 14.52 | 10.82 (108/573 drafts accepted) | 11.01 |
  | Add comments to a function | 15.06 | 14.67 (279/396) | 13.62 |
  | Two questions | 15.39 | 12.98–14.83 | 14.47–14.93 |

  Slower everywhere: Inkling reasons before it writes, and its reasoning can't be drafted from the
  prompt; a rejected draft still costs the experts of every drafted token. The answers also weren't
  byte-identical (batched verification rounds differently). Not used.

## A new thread re-read the whole preamble

`bench_threads_client.py` / `bench-threads.sh`: two agent threads sharing a ~12.6k-token system
prompt and 8 tools, as Zed's agent sends them.

| Request | `-ctxcp 2` | **`-ctxcp 6`** | `-ctxcp 2 --cache-ram 1536` |
|---|---|---|---|
| A1 (new) | 12,626 read | 12,626 read | 12,626 read |
| A2 | 62 new, 2.6 s | 62 new, 2.6 s | 62 new, 2.7 s |
| **B1 (new thread)** | **12,621 read, 102 s** | **15 new, 0.9 s** | 12,621 read, 122 s |
| A3 | 146 new, 5.6 s | 146 new, 4.7 s | 146 new, 6.3 s |
| **B2** | **12,730 read, 125 s** | **127 new, 4.0 s** | 12,730 read, 109 s |

The server makes a checkpoint where the user's message starts, so the end of the shared preamble is
saved; with two checkpoints it was soon dropped. A checkpoint is 88.7 MiB with the q8_0 KV cache.
The RAM prompt cache doesn't help: restoring Inkling's state still needs a checkpoint.

With 8 turns in thread A before thread B (`ATURNS=8`), B1 read 1,023 tokens (17.5 s): when the list
was full, pruning ("drop checkpoints within `checkpoint_min_step` of an earlier one") kept a
checkpoint 1,028 tokens before the end of A1's prompt and dropped the one at the user message.

[`patches/0001-server-keep-the-context-checkpoint-at-the-first-user.patch`](../patches/0001-server-keep-the-context-checkpoint-at-the-first-user.patch):
a checkpoint made at the first user message is an *anchor*: pruning skips it, and the oldest-first
eviction takes the oldest non-anchor. After 8 turns, B1: **15 new + 12,606 reused, 0.8–0.9 s**, and
every answer of the 11-request run identical with and without the read-ahead patch below.

## Prompt batches after long generation

In the 8-turn runs, the GPU-route batches after the generation turns were slow (B1 17.5–21.7 s for
1,023 tokens, A9 13.9–27.7 s for 345). The profiling build shows why:

| Batch | Expert copies | GPU compute |
|---|---:|---:|
| Ordinary | 5.7–6.0 GB/s | 1.9–2.2 s |
| B1 after 8 generation turns | **1.48 GB/s** (17.6 s) | 2.3 s |
| A9 | **2.19 GB/s** (11.9 s) | 0.9 s |

During generation only the busy experts are read, and the page cache (~12.5 GiB, almost all of it the
model) drops the others; the next GPU-route batch copies every expert and stops at each page fault.
The rest of the RAM is small: the server's own anonymous memory 258 MB, shmem 297 MB, kernel ~300 MB.

[`patches/0001-ggml-backend-read-ahead-the-host-weights-that-the-ne.patch`](../patches/0001-ggml-backend-read-ahead-the-host-weights-that-the-ne.patch):
before a split's weight copies, the scheduler asks the OS (`madvise(MADV_WILLNEED)`, Linux) to start
reading the host weights of the split two ahead; `GGML_SCHED_NO_WEIGHT_PREFETCH` turns it off.

`bench_churn_client.py` (a ~850-token prompt read in full, then 1,500 generated tokens, 4 cycles per
server, two servers each way in the order on, off, off, on), the prompts after a generation phase:

| | Read-ahead on | Read-ahead off |
|---|---|---|
| Server 1, cycles 2–4 | 6.4, 9.9, 6.5 s | 22.6, 8.7, 7.0 s |
| Server 2, cycles 2–4 | 11.5, 8.3, 6.8 s | 12.5, 11.0, 20.7 s |
| Mean / worst | **8.2 / 11.5 s** | 13.8 / 22.6 s |
| Generation | 14.14–15.34 t/s | 14.33–15.24 t/s (and 10.46 after an 81 s cold first prompt) |

30 of the 36 on/off pairs favour read-ahead (Mann–Whitney U = 6, p ≈ 0.07): likely ~40% faster, not
proven. A single 8-turn run before that had gone the other way (A9 20.2 s on, 6.5 s off); A9 has
measured 6.5–27.7 s across four runs. Kept: it only advises the OS, so the output can't change.

## Across restarts

`slot-persist-test.sh`, then the service itself: llama-server's slot save/restore
(`--slot-save-path`) keeps the cache and its checkpoints in a file.

| | |
|---|---:|
| Save (12,925 tokens, 570 MB) | 0.53–0.62 s |
| Restore | 0.55 s |
| New thread B after a restart, restored | 15 new + 12,606 reused, **2.6–2.7 s** |
| The same, without the restore | 12,621 read, 158 s |

The restored B gave the same answer (`9ae86fd51efc`) as B restored from memory in the 8-turn runs. A
fresh server reading B in full gave a different one: its batches split ~1,028 tokens before the end
of *its* prompt, so the preamble's arithmetic order differs, the noise the KL checks measured.

The service now saves on stop and restores after start
([`tools/linuxpc/llama-inkling-slot.sh`](../tools/linuxpc/llama-inkling-slot.sh), `ExecStop`/
`ExecStartPost`): a restart took 10 s, and the next new thread read 15 tokens in 2.6 s.

## The service now

[`tools/linuxpc/llama-inkling.service`](../tools/linuxpc/llama-inkling.service): as phase 11 (32k,
q8_0 KV, layer 6 on the GPU, `-ub 1024`, `GGML_OP_OFFLOAD_MIN_BATCH=192`), plus `-ctxcp 6`,
`--slot-save-path` and the save/restore hooks; built from five patches (`build-native.sh`).

Not done: the looped-layer kernels (~2–3%), keeping the busy experts in RAM against prompt-copy churn
(phase 9's `moe-pin`, now that there is churn), generation at 16k context (+4 ms on the GPU).
