# Phase 16: why the expert cache is slow at long context

2026-12-03/04. Target laptop, Inkling 2 Mini UD-IQ4_XS, the service as measured in
[phase 15](phase15-service-as-it-runs.md). [Phase 14](phase14-ram-headroom.md) found that
`--moe-cache-mib 547 --moe-cache-cpu-share 0.99` (in place of looped layer 6 on the GPU) generates 12%
faster at short context, but at ~13k context its ~950-token prompt steps took 8–16 s against 6.9 s.
We guessed RAM pressure and never checked. This phase checks it, and tests the other explanations.

**Result:** it is RAM, and nothing in software that we tried gets around it. With the cache, layer 6's
experts live in host memory too, so the experts need 13,385 MiB of page cache instead of 12,839, and
that is a few hundred MiB more than this laptop has. Each prompt step copies every expert to the GPU and
finds 200–900 MB of them evicted; the copy then stops for each missing 4 KiB page (90,000–225,000 page
faults a step). The GPU work, the cache's own bookkeeping and its VRAM play no part. Taking 550 MiB of
RAM away from the current setup makes it slow in the same way; with the Q2 file, which leaves plenty of
RAM, the cache's steps are as fast as without it. What does work is a small cache *beside* layer 6 on the
GPU, but only with a smaller context; see the last section.

## What was run

All runs are `LONG=1 bench-churn.sh` (client `bench_longstep_client.py`): a 12.6k-token prefix of code
read once, then four steps that each reuse it, read ~950 new tokens and generate 300. Every run is a
fresh server with the service's flags (`-c 40960 -ctxcp 3 -ub 1024`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, the
desktop off, `vm.watermark_scale_factor` 10, `vm.min_free_kbytes` 67584) and either layer 6 on the GPU
("no cache", the service) or `-cmoe --moe-cache-mib 547 --moe-cache-cpu-share 0.99` ("cache").

New for this phase, the client samples system counters every 0.1 s and reports them separately for the
prompt part of each request and its generation part: bytes read from the NVMe (`/proc/diskstats`), major
page faults, refaults of evicted file pages (`workingset_refault_file`), and iowait. `bench-churn.sh` takes
`BIN`, `MODEL` and `EXTRA` to run other builds, files and flags; `bench-churn-set.sh` runs a list of them
with peak VRAM; `ram-balloon.py` holds locked memory to take RAM away for a test.

## 1. The slow steps are still there

Order no cache, cache, cache, no cache, the service's own build:

| | No cache (2 runs) | Cache 547 MiB, share 0.99 (2 runs) |
|---|---|---|
| ~950-token step | **6.7–6.9 s** (8 of 8) | **11.6–16.0 s** (8 of 8), mean 13.3 s |
| NVMe read during a step | 0–55 MB | 350–655 MB |
| Major page faults during a step | 120–4,330 | 93,974–177,785 |
| Refaulted file pages during a step | 24–10,244 | 46,322–154,978 |
| Generation after each step (300 tokens) | 14.4–14.6 t/s | 14.3–15.7 t/s |
| NVMe read while generating 300 tokens | 0–106 MB | 174–457 MB |
| First read of the 13.7k prompt | 93.4, 93.9 s | 100.0, 103.8 s |
| Peak VRAM | 3,663 MiB | 3,603 MiB |

Phase 14's numbers were 6.8–7.0 s and 8.4–16.1 s; the kernel settings, three checkpoints and the
desktop being off since then did not change the picture. The bytes read divided by the faults is
3.6–4.0 KB: almost every fault reads one page.

## 2. Where a slow step's time goes

The timing build (the service's source plus `sched_profile_patch.py`, which now also applies on top of the
read-ahead patch; it waits after each phase of each split, so the copies and compute don't overlap):

| Prompt batch of ~950 tokens | Weight copies | Copy rate | GPU compute | CPU |
|---|---:|---:|---:|---:|
| No cache, steps 1–4 | 26.07 GB, 4.36–4.47 s | 5.8–6.0 GB/s | 2.10–2.25 s | 3–8 ms |
| Cache, while reading the 13.7k prompt (warm batches) | 27.79 GB, 4.64–4.79 s | 5.8–6.0 GB/s | 1.92–2.27 s | 2–29 ms |
| **Cache, steps 1–4** | 27.79 GB, **8.0–16.4 s** | **1.7–3.5 GB/s** | 2.12–2.25 s | 3–5 ms |

- The cache adds 1.72 GB of copies a batch, layer 6's experts for its three passes: ~0.3 s at the normal
  rate. That is all the cache itself costs a prompt batch.
- GPU compute is the same with and without the cache, so its 444 MiB of VRAM does not push the batch into a
  slower path, and the compute buffer is the same size.
- All the extra time is in the weight copies, which run at a third to a half of their normal rate.
- The cache does not take part in prompt batches at all. Its statistics at the end of each run have only
  the "ubatch <= 8" line (26.4–26.7% hits); no "ubatch > 8" line and no "experts copied from the cache"
  line. Batches over 32 tokens don't use it (`max_batch`), and for Inkling the copy callback that would read
  cached experts is switched off. So it is neither refilled nor invalidated by a prompt step.

## 3. Testing the explanations

Each of these would have come out differently if RAM were not the cause:

| Run (LONG=1, 4 steps each) | Step | NVMe read / faults a step | Generation |
|---|---|---|---|
| No cache (from section 1) | 6.7–6.9 s | 0–55 MB / 120–4,330 | 14.4–14.6 t/s |
| No cache, 550 MiB of RAM held by `ram-balloon.py` | **7.4, 9.5, 9.9, 10.4 s** | 214–473 MB / 33,377–85,521 | 13.6–14.0 t/s |
| Cache (from section 1) | 11.6–16.0 s | 350–655 MB / 93,974–177,785 | 14.3–15.7 t/s |
| Q2_K_XL file, no cache (2 runs) | 4.9–5.1 s | 0–4 MB / 9–227 | 17.0–17.3 t/s |
| Q2_K_XL file, cache 547 MiB 0.99 (2 runs) | **5.0–5.2 s** | 0 MB / 46–247 | **19.2–20.5 t/s** |

- **Less RAM, no cache:** taking away about what layer 6's experts need (547 MiB) turns the service's
  setup into the cache's pattern: tens of thousands of faults and 3–4 s slower steps, and generation 5%
  slower because it now reads from the NVMe too.
- **More RAM, with the cache:** the Q2 file is 9.1 GB, so all its experts stay in RAM. There the cache's
  steps are as fast as without it (5.0–5.2 against 4.9–5.1 s), and generation is 15% faster at 13k
  context (19.2–20.5 against 17.0–17.3 t/s). So the cache has no cost of its own at long context; what
  costs is the RAM its placement needs.
- **The numbers add up.** With the cache, all 24 layers' experts are host experts, 13,385 MiB (the cache
  reports this when it starts); without it, layer 6's ~547 MiB are only on the GPU and the host needs
  12,839 MiB (as the cache reports in a run that keeps layer 6 on the GPU, section 5). `MemAvailable` before
  each step was 13.9–14.0 GB (13,260–13,370 MiB). The no-cache setup
  fits with a few hundred MiB to spare; the cache's does not, by a few hundred MiB, so each step's full
  pass over the experts evicts some of what the next pass needs. (Inferred from those three figures;
  the kernel's exact choice of what to evict was not traced.)
- **Why each miss is so expensive (inferred):** 3.6–4.0 KB per fault means the kernel had stopped reading
  around faults for the model file. It does that when faults on a mapping keep missing the page cache
  (its `mmap_miss` count). A 4 KiB read through LUKS costs ~30–55 µs here (the extra seconds divided by the
  extra faults), so 100,000–200,000 of them are the 4–9 s we see.
- **Fewer checkpoints** (`-ctxcp 1`, the cache) frees ~180 MiB but the server could then no longer reuse
  the 12.6k prefix (every step read 13.6k tokens in ~97 s), so that test says nothing about RAM.
  `-ctxcp 2` was not tried; it frees ~89 MiB, a fraction of what is missing.

## 4. Trying to make the misses cheaper

If each missing page could be read in large requests instead of one at a time, ~500 MB at the NVMe's
2.8 GB/s would cost ~0.2 s, not 5–9 s. Three tries, in an experimental build in `~/src-exp` (the service's
source and patches plus the two experimental patches below, environment switches only), with the cache:

| Experiment | Steps | Faults / NVMe read a step | Generation |
|---|---|---|---|
| Cache, timing build (control) | 11.0–19.4 s | 70,397–225,124 / 271–930 MB | (timing build, slower) |
| `LLAMA_MMAP_ADVICE=sequential` (`madvise(MADV_SEQUENTIAL)` on the model) | 9.7–10.0 s | ~5,800 / ~5.8 GB | **7.5–8.2 t/s**, 39–48 GB read per 300 tokens |
| `GGML_SCHED_WEIGHT_PREFETCH_NOW=1` (also read ahead each split's own weights just before its copy) | 10.5–16.5 s | 67,435–161,698 / 286–626 MB | 14.3–15.6 t/s |
| `LLAMA_MMAP_ADVICE=hugepage` (`madvise(MADV_HUGEPAGE)`) | 9.9–15.4 s | 45,488–164,538 / 209–639 MB | 14.2–14.7 t/s |

- Sequential advice does make each fault read ~1 MB, and the steps get ~3 s faster, but the kernel also
  stops counting accesses through such a mapping as use, so generation's busy experts are evicted like
  any others and every token reads from the NVMe: generation halves. A net loss.
- Reading ahead just before the copy changes nothing measurable: the pages are not there to be found, and
  asking for them again a few milliseconds earlier doesn't help.
- Huge-page advice changed nothing; we did not check whether the kernel used larger folios for the file.

The two patches are kept as experiments, not applied anywhere:
[`patches/0001-llama-mmap-experimental-LLAMA_MMAP_ADVICE-for-the-mo.patch`](../patches/0001-llama-mmap-experimental-LLAMA_MMAP_ADVICE-for-the-mo.patch),
[`patches/0001-ggml-backend-experimental-GGML_SCHED_WEIGHT_PREFETCH.patch`](../patches/0001-ggml-backend-experimental-GGML_SCHED_WEIGHT_PREFETCH.patch).

## 5. What does fit: a small cache beside layer 6

Keeping layer 6 on the GPU keeps the RAM need where it is now, and the cache can still take hot experts
of the other layers, if there is VRAM left for it. VRAM is the limit:

| Placement | `-c` | Peak VRAM | Step | Generation after the steps |
|---|---:|---:|---|---|
| Layer 6 on the GPU (the service) | 40,960 | 3,663 MiB | 6.7–6.9 s | 14.4–14.6 t/s |
| Cache 547 MiB instead of layer 6 | 40,960 | 3,567–3,603 MiB | 11.6–16.0 s | 14.3–15.7 t/s |
| Layer 6 on the GPU + cache 250 MiB, share 0.99 | 32,768 | 3,685 MiB | **6.7–6.9 s** | **15.1–15.5 t/s** |
| Layer 6 on the GPU + cache 96 MiB, share 0.99 | 40,960 | 3,745 MiB | 6.7–6.9 s | 14.3–14.5 t/s |

At 32,768 the cache had 250 MiB to work with; at 40,960 only ~100 MiB is left next to layer 6, and a
96 MiB budget buys 9 slots (77 MiB: the CPU share keeps 8 zero slots per group), a 4.6% hit rate and
no gain, at 25 MiB from the card's limit. With layer 6 on the GPU the host experts are 12,839 MiB (the
cache reports it), and these runs read almost nothing from the NVMe, as without the cache.

So at 32,768 tokens of context, layer 6 plus a 250 MiB cache keeps the prompt steps as they are and
generates 5–6% faster at 13k context, one run. That is the trade on offer: about 8,000 tokens of context
for ~5% generation speed. The owner raised the context to 40,960 because Zed threads filled 32,768, so we
don't recommend it; it is there if generation speed matters more than long threads. The cache's arithmetic
(hits on the GPU, misses on the CPU) was checked at the KL noise floor in phase 14 for the 547 MiB
placement; this smaller one was not checked separately.

## What it says

- The cache's slow long-context steps are RAM, measured three ways: the faults and NVMe reads during the
  slow steps, the no-cache setup turning slow when RAM is taken away, and the cache running at full speed
  when the model fits in RAM.
- Not the other suspects: the cache takes no part in prompt batches (no large-batch statistics, by design
  in the code), its VRAM does not slow the GPU work (same compute time), and the extra copies of layer 6
  cost ~0.3 s.
- Why phase 14's short-context benchmark looked fine: not measured here. Phase 14's `bench-churn.sh` without
  `LONG` sends unrelated prompts with `cache_prompt` off, so the server keeps no checkpoints; at long
  context three checkpoints of ~89 MiB stay in llama-server's memory. That is ~270 MiB less page cache,
  which is in the range that decides whether the experts fit (inferred).
- No software fix on this machine. The full cache wants about 0.5 GB more RAM than there is. The laptop has
  two empty memory slots (phase 14); with more RAM we would expect the cache to behave as it does with the
  Q2 file, but that is an inference, not a measurement, and buying memory is the owner's call.

## Not measured

- The cache at ~34k context (`bench-longgen.sh`): there was no fix to measure there.
- Short-context generation and `bench-threads.sh` for the layer-6-plus-small-cache placement; one LONG run
  each at 32,768 and 40,960 only.
- KL divergence: nothing adopted changes the arithmetic; the small-cache placement was not checked.
- `-ctxcp 2` with the cache; whether the kernel's `mmap_miss` is in fact what turns off read-around (we saw
  only its effect, one page per fault); whether `MADV_HUGEPAGE` took effect.
- The experimental build in `~/src-exp` adds only environment-gated code; we did not check it answers
  byte-for-byte like the service's build (its no-switch runs matched the service build's timings).
