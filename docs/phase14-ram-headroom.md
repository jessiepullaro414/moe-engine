# Phase 14: RAM headroom, and hot experts on the GPU

2026-12-03. Target laptop, Inkling 2 Mini UD-IQ4_XS, the phase 12 service. After
[phase 13](phase13-how-close-is-q4.md) showed the file itself has nothing left to give, we went back to
the 42 ms a token the CPU spends reading experts.

**What changed in the service:** two kernel memory settings and 3 checkpoints instead of 6. NVMe reads
while generating fell from 3–5 GB per benchmark pass to under 1 GB, and prompt steps after generation are
steadier. **What didn't:** llama.cpp's expert cache with misses on the CPU is 12% faster at generation
on short prompts, but slower overall for agent work at long context on this machine, so the service
keeps looped layer 6 on the GPU.

## The RAM is at its limit

[`tools/cost-bench/ram-bench.c`](../tools/cost-bench/ram-bench.c): threads reading expert-sized chunks
(4.27 MiB) at random offsets. Two 8 GB DDR4-3200 modules, dual channel (two of four slots empty).

| Threads | Anonymous, huge pages | Anonymous, 4 KiB pages | The memory-mapped model |
|---|---:|---:|---:|
| 4 | 43.6 GB/s | 43.7 GB/s | 43.3 GB/s |
| 8 | 40.0 GB/s | 40.0 GB/s | 39.3 GB/s |
| 16 | 32.8 GB/s | 32.6 GB/s | 32.3 GB/s |

llama.cpp's ~39 GB/s at 8 threads (phase 12) is the machine's limit at 8 threads. Page size makes no
difference: the kernel already maps 2.8 GB of the model file with huge pages. Four threads get 9% more
bandwidth, but llama.cpp's NVFP4 kernel needs all eight to keep up (12.2 t/s at 4 threads), so a leaner
kernel could gain a few ms at most. Not tried.

## Hot experts instead of a whole layer

From the phase 9 routing profile (41 coding prompts, 8.06 M expert uses; looped layers 6–17 take 75%):

| GPU memory for experts | Whole looped layers | The busiest experts anywhere |
|---|---:|---:|
| 547 MiB | layer 6: 6.2% of uses | 128 experts: 24.7% |
| 1,094 MiB | layers 6, 7: 12.5% | 255 experts: 38.0% |
| 1,641 MiB | layers 6–8: 18.8% | 383 experts: 47.8% |

llama.cpp's MoE cache can do this without a patch: `--moe-cache-cpu-share F` has the CPU compute a
share F of the cache misses from the host experts instead of uploading them. Every earlier cache test
of ours ran at the default 0, where every miss is an upload.

`bench-prefill-server.sh` (`CTX=32768 SIZES=4096 GENREPS=2`, the service's other settings), second
generation pass, `--moe-cache-mib 547` in place of layer 6 on the GPU (95 slots, 444 MiB, NVFP4 layers only):

| Share | Hit rate | Uploaded | Pop's defaults | watermark 10 | + min_free 66 MB | + desktop stopped |
|---|---:|---:|---:|---:|---:|---:|
| Layer 6 on the GPU (no cache) | | | 15.4 t/s, 3.0 GB read | 15.5, 0.7 GB | | 15.5, 1 MB |
| 1.0 | 2.2% | 0.4 GB | 10.7, 34 GB | | | |
| 0.999 | 25.9% | 8.5 GB | | | 16.0, 10 GB | 17.3, 1.1 GB |
| 0.99 | 30.8% | 75 GB | 11.0, 36 GB | 13.2, 21 GB | 15.6, 11 GB | **17.4, 0.3 GB** |
| 0.95 | 33.5% | 358 GB | 9.8, 34 GB | | | |

(640 MiB at 0.99: 113 slots, 33.6% hits, 13.1 t/s at watermark 10.) At 1.0 the cache freezes on the first
experts it sees. The hit rates beat the static estimate because the cache follows recency. What held it
back was RAM: with the cache every expert has to be readable from RAM, and each expert the cache evicts
has to be paged back in. As RAM was freed the cache went from 10–11 to 17.4 t/s, 12% over layer 6.

Accuracy ([`kld-cache.sh`](../tools/linuxpc/kld-cache.sh), llama-perplexity in batches of 8 tokens,
6 chunks × 512 tokens of code, against layer 6 on the GPU): cache 0.99, KLD 0.003685 ± 0.000310, same
top token 98.24 ± 0.34%; the control (the same placement at `-ub 4`) 0.003977 ± 0.000304, 98.76 ± 0.28%.
Noise level.

## Why the service doesn't use it

Agent-style work at ~13k context, desktop stopped, both memory settings low:

| | Layer 6 on the GPU | Cache 547 MiB, share 0.99 |
|---|---|---|
| `bench-threads.sh`, `ATURNS=8`: generation | 14.5–15.0 t/s | 15.4–16.4 t/s (640 MiB: 15.6–16.6) |
| new thread (B1) | 0.7 s | 0.8 s |
| `bench-churn.sh` (short context): ~850-token prompt after 1,500 generated tokens | 6.0–6.5 s | 6.2–6.8 s, one 12.0 s |
| generation there | 15.2–15.4 t/s | 17.0–17.6 t/s |
| `LONG=1 bench-churn.sh` (12.6k-token prefix reused): ~950-token step | **6.8–7.0 s** (8 of 8) | **8.4–16.1 s**, mean 11.7 s |
| 300-token bursts after each step | 14.3–14.5 t/s | 14.7–15.6 t/s |

At long context a read-then-write-300-tokens cycle takes ~27.7 s with layer 6 on the GPU and ~31.6 s with
the cache. The cache wins only where generation dominates at short context. We don't know exactly why its
prompt steps are slow at long context; RAM is the suspect, since each prompt step copies every
host-resident layer and the cache makes all 24 of them host-resident.

## What the exploring left behind: more RAM for experts

Where the RAM went (`free`, `/proc/meminfo`, per-process PSS): the experts need ~12.5 GiB of page cache
and ~12.2 GiB was available.

- **Kernel reserves.** Pop!_OS sets `vm.watermark_scale_factor = 125`, and the kernel raises
  `vm.min_free_kbytes` to 155 MB for huge pages: 340–530 MiB kept free. With the kernel's default 10 and a
  66 MB floor, ~80–90 MiB. [`tools/linuxpc/99-moe-memory.conf`](../tools/linuxpc/99-moe-memory.conf).
  Load it with `sysctl -p FILE`: `sysctl --system` on Pop!_OS also resets `vm.swappiness` to 10 (its
  zram service sets 180 at boot), which we did once and put back.
- **Checkpoints.** Six were ~530 MiB of llama-server's memory. With the anchor patch three behave the
  same in the 8-turn test (new thread 0.7–0.8 s): `-ctxcp 3`.
- **The desktop session** (logged in, idle): its processes are swapped out, but stopping it freed
  ~80 MiB of zram and ~55 MiB of shared memory. Left running; see below.

Layer 6 on the GPU, short-context benchmark: NVMe reads in the second generation pass 3.0 GB → 0.65 GB
(watermark alone) → 1 MB (plus min_free and the desktop stopped); generation 15.4 → 15.5 t/s. Prompt steps
after generation: 6.0–6.5 s in 6 of 6 cycles with everything applied, where phase 12 measured 6.4–22.6 s.

The service as validated (`bench-threads.sh final-cp3`, desktop running, both settings, `-ctxcp 3`):
generation 14.2–14.7 t/s at 13k context, new thread 0.7 s, B2 3.9 s, one 345-token step 12.5 s (5.8 s
with the desktop stopped in another run; that step has ranged 5.8–27.7 s, so one sample each proves
nothing).

Afterwards the owner chose to turn the desktop off: `systemctl set-default multi-user.target` and the
greeter stopped, `free`'s available figure 13,420 → 13,601 MiB. Not re-benchmarked in that state as the
service (the desktop-stopped benchmark rows above are the closest).

Not done: a leaner NVFP4 CPU
kernel, finding why cache prompt steps are slow at long context. Not verified: that `vm.min_free_kbytes`
stays at 67584 after a reboot (the kernel may raise it again when huge pages initialise).

## Context raised to 40,960

A Zed thread filled the 32,768-token context (prompts of ~32,400 tokens, replies cut off after ~380).
Zed compacts threads automatically only for models with at least 80,000 tokens of context, which this
card can't hold. What fits (`probe-buffers.sh` with `CTX=`, then `bench-prefill-server.sh` with a
near-full prompt, the service's settings):

| `-c` | KV + compute buffers | VRAM at idle | Near-full prompt | Generation | Peak VRAM |
|---:|---:|---:|---|---:|---:|
| 32,768 | 714 + 895 MiB | ~3,450 MiB | | | 3,477 MiB |
| **40,960** | 850 + 943 MiB | 3,603 MiB | 38,491 tokens: 126, 147 t/s | 15.4 t/s | 3,665 MiB |
| 43,008 | | | 40,499 tokens: 143, 146 t/s | 15.5 t/s | 3,711 MiB |
| 45,056 | 918 + 967 MiB | 3,695 MiB | not run | | |
| 49,152 | 986 + 991 MiB | out of memory | | | |

The card reports ~3,770 MiB usable. The service runs `-c 40960` (about 105 MiB spare at peak); Zed's
`max_tokens` is set 2,048 lower so a full thread still has room for a reply.
