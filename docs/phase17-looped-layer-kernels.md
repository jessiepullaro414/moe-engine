# Phase 17: Inkling's looped-layer GPU kernels

2026-12-04. Dev machine only (WSL, RTX 3070 Ti Laptop GPU 8 GB, Inkling 2 Mini UD-Q2_K_XL). Task 4 of
[next-work.md](next-work.md): [phase 12](phase12-generation.md) put three of llama.cpp's Inkling kernels,
`depth_mix`, `loop_ctrl_down` and `loop_ctrl_up`, at ~2.9 ms of the ~20 ms a generated token spends on the
laptop's GPU. The ask was to make them cheaper without changing a single bit of their output, or to show
there is nothing to gain. The laptop was not touched; its measurement is left to be scheduled.

**Result:** one patch,
[`patches/0001-ggml-cuda-fewer-waits-for-memory-in-the-Inkling-2-de.patch`](../patches/0001-ggml-cuda-fewer-waits-for-memory-in-the-Inkling-2-de.patch),
on top of the five in the service build. On this GPU the three kernels go from 3.2–3.7 to 1.75–1.84 ms
per generated token, almost all of it `depth_mix` (16–19 µs to 4.8–5.2 µs a launch). The output is
bit-identical: 65 op cases and the logits of every sampled position of 7 × 512 greedy tokens. Generation
speed here moves by about +1% (+0.9 to +1.2 ms a token), inside the noise of this machine. Not adopted:
the service build is unchanged until the laptop has been measured.

## Where the time went

`tools/kernels/profile-kernels.sh`: Nsight Systems around `llama-bench -n 64` with the service's
placement (experts on the CPU except layer 6, q8_0 KV, `-ub 1024`, 8 threads), per-kernel sums divided by
the 65 tokens llama-bench generates (one warm-up). A generated token runs 120 `depth_mix` launches (two
mixes per layer run, the message mixes of the second and third passes, the output mix) and 96 of each
loop-controller kernel (12 looped layers × 2 passes × 4 controllers).

| Before, per launch | `depth_mix` | `loop_ctrl_down` | `loop_ctrl_up` |
|---|---:|---:|---:|
| Grid | 1, 3 or 4 blocks of 256 threads (one per query) | 64 blocks of 256 (one per rank row) | 288 blocks of 8 warps (one warp per channel) |
| Data read | 1–4 stack rows (in this model), cur and the query, 2,304 floats each, twice | a 4,608-float weight row, cur and msg | two 64-float weight rows |
| Time on this GPU | 16.0–19.0 µs | 6.6–7.7 µs | 6.3–7.2 µs |
| What it waits on | memory latency: each of a thread's 9 elements is a separate wait, in both passes (the loop was not unrolled) | reading 1.18 MB of weights per launch (113 MB a token, from DRAM) | the same, 1.18 MB per launch |

None of the three is launch-bound in the sense that matters: the cheapest kernels in the same profile
(an `add`, a copy) take 2.2–3.5 µs a launch with CUDA graphs and programmatic dependent launch, and
`depth_mix` took five to eight times that. Its time was the work's latency, and that is what could be cut.
The loop controller is close to bandwidth-bound: 1.18 MB in ~6.5 µs is ~180 GB/s against a few hundred
for this card, and at the laptop's ~192 GB/s the floor would be ~6 µs a launch before any overhead.

## What changed

The rule of the file's comments, kept: every output element gets the same float operations in the same
order as before. Which elements a thread adds up is part of that order (the block size of 256 stays), and
so are the butterfly shuffles and the warp-by-warp sum after them. Only when the loads are issued and how
the code is laid out changed.

- **`depth_mix`**: the number of stack rows is now a template parameter (1–16, a `switch` on the host;
  this model uses 1–4).
  Each thread loads all of its elements (9 per row at 2,304 channels) for all rows and the query first,
  then does the sums in the old order. Before, the guards `if (r < B)` around each row kept the compiler
  from hoisting loads past them, so every element was a round trip to memory, 18 per launch. Now there
  are two, one per pass. The softmax in the middle is the same code with `NB` for `B`. A first try that
  kept the runtime `B` and only predicated the loads still had one wait per row.
- **`loop_ctrl_down`**: the two `block_reduce<SUM>` calls (two barriers) became one, with the same steps
  written out for four values. Loading a thread's elements all first, as in `depth_mix`, made this kernel
  slower (6.6 → 7.6–7.9 µs a launch): it is limited by reading the weights, not by waiting. That version was dropped;
  the load loop is as before.
- **`loop_ctrl_up`**: lane 0 reads its `cur` and `msg` values before the dot products instead of after
  the shuffles, and the two rank elements of a lane are loaded together.

The redundant sums of squares in `loop_ctrl_down` (each of the 64 blocks makes the same two norms) stay:
they cost no extra loads, the block reads cur and msg anyway for its dot products.

## Kernel times, before and after

`tools/kernels/profile-ab.sh 2 64`: base and new in the order A B B A, twice, a fresh process each.
The Q8_0 matrix-vector kernels are not touched by the patch; their time per launch shows the GPU's clock
state (run 1 started at a lower clock).

| Run | Build | `depth_mix` µs | `loop_ctrl_down` µs | `loop_ctrl_up` µs | The three, ms/token | All GPU kernels, ms/token | Q8_0 mat-vec µs (clock) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | base | 19.01 | 7.74 | 7.18 | 3.713 | 19.700 | 18.78 |
| 2 | new | 5.19 | 6.78 | 5.85 | 1.836 | 16.171 | 17.54 |
| 3 | new | 4.87 | 6.54 | 5.69 | 1.758 | 15.405 | 17.14 |
| 4 | base | 17.28 | 6.93 | 6.69 | 3.382 | 17.953 | 17.70 |
| 5 | base | 16.02 | 6.58 | 6.30 | 3.159 | 16.757 | 17.11 |
| 6 | new | 4.99 | 6.62 | 5.74 | 1.786 | 15.678 | 17.27 |
| 7 | new | 4.82 | 6.50 | 5.66 | 1.746 | 15.280 | 17.07 |
| 8 | base | 16.50 | 6.71 | 6.44 | 3.242 | 17.186 | 17.30 |

At matching clocks (runs 5, 7: Q8_0 at 17.1 µs) the three kernels go from 3.16 to 1.75 ms per token,
and all GPU kernels from 16.76 to 15.28 ms: ~1.4 ms a token saved, of which ~1.3 ms is `depth_mix`,
~0.05 ms `loop_ctrl_down` and ~0.06 ms `loop_ctrl_up`.

## The same output

Three checks, base build (the b12865 stack tip, `ee8b00af1`) against new (`b94221fc0`), same machine.

1. **`test-backend-ops -o DEPTH_MIX` and `-o LOOP_CTRL`** (CUDA against the CPU, its own tolerance):
   24 and 6 cases OK on both builds.
2. **`tools/kernels/op-hash`**: the graphs of `test_depth_mix` and `test_loop_ctrl` on the GPU with fixed
   inputs, an FNV-1a hash of the output bytes per case, each case run three times (repeatable on both
   builds). 65 cases: the test-backend-ops shapes, every stack depth from 1 to 9 with 1, 3 and 4 queries,
   16 rows, a 512-token batch, channel counts off the chunk size (100, 256, 2,300, 4,100), the loop
   controller at 1–8 tokens. **65 of 65 hashes equal.** The same with `GGML_CUDA_DISABLE_FUSION=1`
   differs in all 65, so the hashes come from the fused kernels.
3. **`tools/kernels/compare-logits.sh`**: `tools/kernels/logit-hash` runs greedy generation over the 7
   prompts of `benchmarks/bench-prompts.jsonl` (chat template, 512 tokens each, the service's placement,
   q8_0 KV, `-ub 1024`, so prompt batches go through the fused `depth_mix` at T > 1 too) and hashes the
   full 201,024-float logits row of every sampled position, the first one from the prompt batch. Order
   base, new, base.

   | | Prompts identical (tokens and every logits hash) | Logits rows bit-identical | Generated tokens compared |
   |---|---:|---:|---:|
   | base (second run) against base | 7 / 7 | 3,584 / 3,584 | 3,584 |
   | **new against base** | **7 / 7** | **3,584 / 3,584** | 3,584 |

   No prompt ended early (all 512 tokens); the prompts are 145–1,594 tokens. The generation speeds of
   these runs (11.4–11.9 t/s, both builds) are not a measurement, one pass each without a warm-up.

So "identical" here means: the same bytes out of the fused kernels on 65 shapes, and the same 201,024
logits on every one of 3,584 sampled positions of a real generation, prompt batches included.

## Generation speed

`tools/kernels/ab-tps.sh`: llama-bench `-n 128 -r 5`, the same placement, A B B A twice at context 0
and once at 4,096, every sample kept. Of a ~85 ms token here, the CPU (the experts of 45 layer runs)
and the copies take ~80%, so the GPU saving is ~1.6% of a token, and the CPU's own drift is of the same
size: the first sample of every process is 12.9–13.7 t/s and the next four 11.3–12.0, on both builds.

| | Base | New |
|---|---|---|
| Context 0, all 20 samples | 11.33–13.19, median 11.68, mean 11.91 | 11.57–13.57, median 11.75, mean 12.08 |
| Context 0, samples 2–5 of each process (16) | mean 11.61 | mean 11.74 |
| Context 4,096, all 10 samples | 11.59–13.11, median 11.86, mean 12.06 | 11.49–13.67, median 11.82, mean 12.12 |

At context 0, new is ahead by 1.1–1.4% in the means (0.9–1.2 ms a token), about what the kernel times
predict; at 4,096 the one round shows nothing either way. This machine cannot resolve a 1–2% change in
tokens per second with this many samples; the kernel times are the measurement here.

## Upstream

llama.cpp master (`59b716523`, `engine-upstream-base`) has rewritten `depth_mix` since b12865 (#33507):
float4 loads where the sizes allow, 192 threads a block. That changes which elements a thread sums, so its
output is not bit-identical to the b12865 kernel (nor meant to be); the loop-controller kernels are
unchanged there. Its own build (the other agent's, read-only use), profiled the same way next to ours:

| Per launch, µs | b12865 stack (base) | Upstream master | This patch |
|---|---:|---:|---:|
| `depth_mix` | 16.81 | 11.13, 11.18 | 5.14 |
| `loop_ctrl_down` | 6.84 | 6.56, 6.58 | 6.78 |
| `loop_ctrl_up` | 6.55 | 6.26, 6.27 | 5.83 |
| Q8_0 mat-vec (clock) | 17.49 | 17.07, 17.10 | 17.50 |

Upstream's float4 version takes a third off `depth_mix`; this patch takes two thirds off and keeps the
bits. The two ideas would combine on master (float4 loads, all issued before the sums, in master's own
order), not tried. A side observation: master runs 2,261 GPU kernels a generated token against 3,309 on
our stack and spends ~14.0 against ~17.5 ms on them, from fusions elsewhere, not these kernels.

## What the laptop should show (inferred)

On the laptop the three kernels took 2.9 ms of ~20 ms of GPU time a token ([phase 12](phase12-generation.md),
8–11 µs a launch). Taking `depth_mix` there as ~10–12 µs a launch (the loop controller being close to its
bandwidth floor of ~6 µs at 192 GB/s, the rest of the 2.9 ms), the patch should save ~0.7–0.9 ms a token
from `depth_mix` and under 0.1 ms from the loop controller: ~1–1.5% of a ~64 ms token, 15.5 → ~15.7 t/s.
Not measured. The kernel times from Nsight will show it plainly; tokens per second needs many samples,
`tools/kernels/laptop-ab.sh` takes 40 per build in its default two rounds.

To measure it there (the service is stopped and restarted by the script; `~/moe-bench/agent.lock` as usual):

```bash
git -C ~/src/moe-engine pull --ff-only
SRC=~/src-k bash ~/src/moe-engine/tools/linuxpc/build-native.sh     # a second copy: b12865 + the five patches
cd ~/src-k/llama.cpp
git -c user.name=build -c user.email=build@localhost am \
  ~/src/moe-engine/patches/0001-ggml-cuda-fewer-waits-for-memory-in-the-Inkling-2-de.patch
cmake --build build -j 8 --target llama-server llama-bench
bash ~/src/moe-engine/tools/kernels/laptop-ab.sh ~/src/llama.cpp/build/bin ~/src-k/llama.cpp/build/bin 2
```

`compare-logits.sh`'s header has the lines for the same bit-for-bit check there (`logit-hash` built
against both trees, the IQ4_XS file).

## What wasn't measured

- The laptop: nothing ran there. Its kernel times, speed and output with the patch are open.
- Prompt reading speed. `depth_mix` runs in prompt batches too (and is bit-identical there, check 3),
  the loop controller does not (it is fused only up to 8 tokens). Its share of a prompt batch is small.
- The IQ4_XS file (only Q2_K_XL is on this machine). The kernels see the same shapes with either file.
- Splitting `depth_mix`'s second pass over more blocks (each recomputing the first): perhaps
  ~0.5 µs more a launch here, at the cost of extra blocks for prompt batches. Not tried.
- Faster forms that change the order of the sums (more threads per dot product, float4 loads as upstream
  has, tree sums across blocks): left alone, they would change the rounding.

## On the laptop

**Adopted 2026-12-04**: the patch is the sixth in `tools/linuxpc/build-native.sh` and in the service's build. A greedy 200-token answer from the service was the same text before and after the rebuild.

2026-12-04, the 4 GB laptop, Inkling 2 Mini UD-IQ4_XS, the service stopped meanwhile and started again after. The "old" build is the service's (b12865 plus the five patches); the "new" one is the same tree built again in a separate directory with the kernel patch on top (`build-native.sh` with `SRC=` set, then `git am` of the patch, as above). The service build was not touched; `logit-hash` was built in a third place against it. Everything below was measured on this machine in one afternoon; the laptop's speed drifts by a few percent over hours (phase 18), so only the A, B, B, A pairs inside it count.

### The same output

`tools/kernels/compare-logits.sh`, IQ4_XS, the service's placement, the 7 prompts of `benchmarks/bench-prompts.jsonl`, 512 greedy tokens each, order old, new, old:

| | Prompts identical | Logits rows bit-identical | Tokens compared |
|---|---:|---:|---:|
| old against old | 7 / 7 | 3,584 / 3,584 | 3,584 |
| **new against old** | **7 / 7** | **3,584 / 3,584** | 3,584 |

(Measured.) Every one of the 201,024-float logits rows of every sampled position is the same bytes with the patch. The generation speeds in these single passes (13.3-15.5 t/s, no warm-up) are not a measurement.

### Kernel times

`tools/kernels/laptop-ab.sh`: Nsight Systems around `llama-bench -n 64` with the service's placement, old, new, new, old, twice (eight fresh processes). Per launch, and per generated token:

| Mean of 4 runs | `depth_mix` µs | `loop_ctrl_down` µs | `loop_ctrl_up` µs | The three, ms/token | All GPU kernels, ms/token |
|---|---:|---:|---:|---:|---:|
| old | 10.93 (10.88-10.98) | 8.27 | 8.53 | 2.924 (2.917-2.932) | 19.30 (19.28-19.34) |
| new | 3.06 (3.05-3.06) | 8.22 | 8.55 | 1.977 (1.976-1.978) | 18.35 (18.34-18.36) |

(Measured; the Q8_0 mat-vec kernel, which the patch does not touch, took 29.1 µs a launch in all eight runs, so the GPU clock was the same.) `depth_mix` is a third of what it was; the loop controller is unchanged on this card (-0.05 µs and +0.02 µs a launch, below what these runs can tell apart; the dev PC saw -0.1 and -0.7 µs). The patch takes **0.95 ms off a generated token's GPU time**, inside the 0.7-1 ms expected above.

### Generation speed through the server

The service's exact flags (`-c 40960 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -ctxcp 3`, layer 6's experts on the GPU, `-cmoe`, `GGML_OP_OFFLOAD_MIN_BATCH=192`), run by `bench-build-set.sh` (`pf` and `lg` parts, `SIZES=12000`): fresh server each, order old, new, new, old, twice. Short context: the 7-prompt benchmark (3,584 generated tokens), a warm-up pass and a measured pass; the table has both passes of all four runs of each build, as the tool prints them (one decimal). About 34k context: one 33,960-token prompt, then 300 generated tokens, three times (the first time reads the prompt, the next two reuse it).

| | Old | New |
|---|---:|---:|
| Short context, t/s, 8 passes | 15.0-15.4, mean 15.25 (65.6 ms/token) | 15.2-15.6, mean 15.48 (64.6 ms/token) |
| About 34k context, t/s, 12 runs | 13.51-13.81, mean 13.73 (72.8 ms/token) | 13.26-14.09, mean 13.94 (71.7 ms/token) |
| Same, without the two lowest new runs (13.26 on a first run after a cold start, 13.72) | | 13.98-14.09 in the other 10, mean 14.03 (71.3 ms/token) |

(Measured.) The new build is ahead in both: +0.22 t/s (0.95 ms a token) at short context, which is the kernel saving to the hundredth, and +0.2 to +0.3 t/s (1.1-1.4 ms) at 34k. But the ranges overlap at short context (an old pass at 15.4 against a new pass at 15.2), the tool prints one decimal, and the 34k numbers have one low outlier in new. **Whether the server numbers can resolve it: only just.** With four fresh servers per build the new build is ahead in the mean, by the amount the kernel times predict, and we believe it; but a single A/B pair would not show it, and we did not compute a significance test. The kernel times are the sharper measurement. The extra gain at 34k (more than 0.95 ms) is not explained by the kernel times, which were taken at context 0; we did not profile at long context, so it may be noise or a larger `depth_mix` share there. Not measured.

`laptop-ab.sh` also runs llama-bench `-n 128` (5 samples per process, 40 per build): old 9.65-14.91 mean 13.75, new 11.46-15.10 mean 14.28 t/s; dropping the first, slow sample of every process, old 14.36 and new 14.67 (+0.31 t/s). Its placement and thread behaviour differ from the server's (lower absolute numbers), and the first samples are 15-30% low, so we use the server numbers.

### Prompt reading

Same servers, one 12,002-token prompt read twice per server (the first read after a fresh start is cold: the page cache and the first copies, 51-146 t/s, in a different order on every server, old and new alike; the second read is the steady one):

| 12k read, second read, t/s | Old | New |
|---|---|---|
| Four servers each | 155.1, 155.0, 154.7, 153.0 | 154.6, 155.7, 155.2, 155.0 |

(Measured.) Nothing got slower: 153.0-155.1 against 154.6-155.7. The kernel's share of a prompt batch is small, as expected.

### Would we adopt it

Yes, on the evidence: the output is bit-identical on the real file (3,584 of 3,584 rows), it takes 0.95 ms off every generated token (about 1.5% of a 65 ms token, 15.25 to 15.48 t/s in the server, a little more at 34k), prompt reading is unchanged, and it is one small patch to one file on top of the five. The gain is small and the risk is the cost of one more patch to carry: it touches only `ggml/src/ggml-cuda/inkling2.cu`, and the repo's note on master (above) says upstream rewrote `depth_mix` with a different summing order, so it applies to b12865 only. Adopting it means adding the patch to `build-native.sh` and rebuilding the service's tree; that was not done here.

### What wasn't measured on the laptop

- Kernel times at long context, and which kernel gives the extra gain at 34k.
- Anything but the service's flags and the one IQ4_XS file; the Q2 file.
- Slot restore, checkpoints and churn with the new build (the code they use is not touched).
- Whether the gain survives a different driver or the next laptop's clock behaviour: one afternoon, one machine.
