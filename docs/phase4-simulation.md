# Phase 4: cache simulation on held-out coding work

2026-11-30. Traces from [phase3-traces.md](phase3-traces.md) (48 coding prompts,
65,825 generated tokens, gpt-oss-20b). Simulator: `analysis/cachesim.py`.
Output: WSL `/root/moe-engine/traces/coding-v1/cachesim.txt` and `.json`.

## Measured costs

| What | Number | Source |
|---|---:|---|
| One expert (gate + up + down) | 12.64 MiB | GGUF tensor sizes |
| Copy one expert to the GPU, pinned memory | 1.02 ms (12.98 GB/s) | `tools/cost-bench/pcie-bench` |
| Same, ordinary memory | 1.21 ms (10.91 GB/s) | same |
| 4 copies on 4 streams | 4.26 ms (12.44 GB/s): no gain from parallel copies | same |
| One expert for one token on the CPU | 0.40 ms | llama.cpp `test-backend-ops perf`, MUL_MAT_ID mxfp4, n_used 4, n 1: 538.6 µs per matrix × 3 / 4 |
| One expert for one token on the GPU | ~0.06 ms | `tools/cost-bench/expert-bench` |
| Each layer whose experts run on the CPU | 2.25 ms | fit to the baseline `--n-cpu-moe` sweep |
| ...of which round trip (GPU→CPU→GPU, sync, scheduling) | ~0.63 ms | 2.25 − 4 × 0.40 |
| Everything else per token | 8.62 ms | fit to the sweep |

All copies are from WSL2 on the laptop; native Linux may be faster.
`expert-bench`'s own CPU numbers for 2+ experts disagree with llama.cpp's
operator benchmark and the real engine (6 ms vs 1.6 ms for 4 experts). I didn't
track that down, so its CPU numbers aren't used.

## The model

Time per generated token = 8.62 ms + 0.63 ms × (layers with any expert on the
CPU) + 0.40 ms × (experts on the CPU). Copies run beside compute; they only add
time if they take longer than the token. Two other cost splits bracket the
uncertainty in round trip vs expert cost (round trip 0.93 / 0.25 ms; the
columns "hop-heavy" / "hop-light").

## Results

Held out by family: each family is replayed with profiles learned only on the
other six, prompts in order, cache warm across them. Budgets equal the VRAM
llama.cpp's `--n-cpu-moe` split uses.

At **4.74 GiB of experts (= `-ncmoe 12`)**:

| Policy | Expert uses on GPU | Layers with CPU work / token | CPU experts / token | Copies / token | Est. t/s (low – mid – high) |
|---|---:|---:|---:|---:|---:|
| llama.cpp layer split (baseline) | 50.0% | 12.0 | 48.0 | – | 28.1 |
| Static: top 16 per layer | 80.0% | 13.3 | 19.2 | – | 36.7 – **40.4** – 46.4 |
| Static: top 384 anywhere | 80.5% | 13.1 | 18.8 | – | 37.1 – **40.9** – 47.0 |
| LFU | 82.4% | 12.0 | 16.9 | 94 MiB | 39.5 – **43.5** – 49.9 |
| Decayed LFU (half-life 200 tokens) | 86.7% | 9.7 | 12.8 | 86 MiB | 45.8 – **50.3** – 57.4 |
| LRU | 87.5% | 8.5 | 12.0 | 80 MiB | 48.9 – **53.1** – 59.8 |
| Static start, then LRU | 87.7% | 8.5 | 11.8 | 80 MiB | 49.2 – **53.5** – 60.2 |
| Oracle (knows the future, free copies) | 95.6% | 3.7 | 4.2 | – | 74.4 – **79.0** – 85.9 |

The same order holds at the other two budgets:

| Budget | Layer split | Best static | Static + LRU | Oracle |
|---|---:|---:|---:|---:|
| 3.95 GiB (`-ncmoe 14`) | 25.0 t/s, 41.7% | 34.0 t/s, 73.0% | 41.6 t/s, 80.0% | 65.9 t/s, 92.7% |
| 4.74 GiB (`-ncmoe 12`) | 28.1 t/s, 50.0% | 40.9 t/s, 80.5% | 53.5 t/s, 87.7% | 79.0 t/s, 95.6% |
| 5.53 GiB (`-ncmoe 10`) | 32.2 t/s, 58.3% | 49.5 t/s, 86.4% | 67.9 t/s, 93.0% | 91.3 t/s, 97.5% |

(t/s with the measured costs; % = expert uses served from VRAM.)

## What it says

1. **The plan's exit criterion is met on paper.** On held-out coding
   families, at the same VRAM, an LRU expert cache cuts CPU expert work per
   token from 48 to 12. Estimated generation goes from 28 to about 53 t/s
   (1.9x), and still 1.75x with the pessimistic costs.
2. **Recency beats frequency.** LRU > decayed LFU > LFU > static. Coding work
   shifts its experts over a few hundred tokens, and a cache that follows that
   wins.
3. **The coding profile adds little on top of LRU.** Starting from the profile
   gains 0.2-0.4 points once LRU runs. A static profile alone is worth having
   only if copies are off the table: 1.45x with zero PCIe traffic.
4. **There's real room for prediction.** The oracle reaches 95.6% against
   LRU's 87.5% at the same VRAM (79 vs 53 t/s). That gap is what Phase 6
   prefetching would go after.
5. **The round trip is the next bottleneck.** Even at 87.5% hits, 8.5 layers
   per token still have at least one CPU expert. At ~0.63 ms each, that's
   about a quarter of the token's time. Running a layer's CPU and GPU experts
   at the same time, with one cheap hand-off, matters as much as the hit rate.
6. **Copies are affordable.** LRU moves about 80 MiB a token (~6 ms at
   13 GB/s), inside a ~19 ms token, so they can hide behind compute.

## What the simulator doesn't capture

- **The engine can't do this yet.** llama.cpp keeps each layer's 32 experts as
  one tensor on one device. Splitting a layer's experts between GPU and CPU,
  and swapping single experts into VRAM, is the Phase 5 engine work.
- **Copies and CPU experts both read RAM.** Their contention isn't modelled.
- **The time model is linear** and fitted at short context. Attention cost
  grows with context, so absolute t/s is optimistic for long sessions; the
  ratios between policies are the better guide.
- **Prompt reading isn't simulated** (it touches nearly every expert); a
  cache-aware engine would need its own prefill path.
- **The coding workload is narrow:** generated prompts on llama.cpp's own code,
  greedy decoding, mostly gpt-oss reasoning tokens.
- **Cost uncertainty:** the CPU cost per expert was measured while the
  simulator was also running, so it may be slightly high.
