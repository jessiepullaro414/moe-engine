# Phase 10: reading prompts faster on the 4 GB laptop

2026-12-01. Target laptop (RTX A2000 Laptop GPU 4 GB, i7-11850H, 14 GiB of RAM, Micron 2300 NVMe
under LUKS2 + LVM, Pop!_OS), Inkling 2 Mini UD-IQ4_XS, our native build (b12865 + our patches).
After [phase 9](phase9-ram-tier.md) the laptop generated at 16.7 t/s but read prompts at ~44 t/s:
a 4,000-token file took a minute and a half before the model started thinking, too slow for coding
tools that send whole files.

**Result: ~170 t/s reading prompts (3.9×), 16.2 t/s generating (was 16.7), same output.** The
fix is a patch to llama.cpp's scheduler, then GPU offload for prompt batches, plus a read-ahead
setting.

## Where the time went

With `--no-op-offload` (needed in phase 8 to fit 4 GB), every prompt batch runs its experts on the
CPU. `tools/linuxpc/bench-prefill.sh` (llama-bench, 3 repetitions):

| Setup | 512-token prompt | 2,048-token prompt |
|---|---:|---:|
| Service settings (`-ub 256`, CPU experts, looped layers 6–8 on the GPU) | 38.0 ± 1.3 t/s | 43.6 ± 0.2 t/s |
| All experts on the CPU, `-ub 256` / `512` / `1024` | | 35.4 / 35.8 / 35.5 t/s |

The CPU is compute-bound: bigger batches don't help. The run also read 17.8 GB from the NVMe in
4 minutes: each batch walks all 13 GiB of experts, more than the RAM can keep.

(llama-bench's own GPU buffer grows by ~1.5 MiB per batch token, because it reserves output scores
for every token: 200,058 vocabulary entries × 4 bytes, twice. The server keeps them for one token,
so llama-bench's memory numbers don't apply to the server; its speeds do.)

## Why GPU offload didn't fit, and the patch

Without `--no-op-offload`, llama.cpp copies a CPU-resident layer's experts to the GPU for a big
batch and computes there. For Inkling that needed a 6.8–7.3 GB GPU compute buffer
(`tools/linuxpc/probe-buffers.sh`, IQ4, all experts on the CPU):

| `-ub` | 256 | 1024 | 2048 |
|---|---:|---:|---:|
| CUDA0 compute buffer | 6,773 MiB | 6,962 MiB | 7,337 MiB |

The scheduler (`ggml/src/ggml-backend.cpp`) makes one GPU copy per (weight, backend) for the whole
graph. Inkling runs stored layers 6–17 three times, so a looped layer's copy from the first pass
is kept until the third, and all 12 looped layers' copies are alive at once: 12 × 547 MiB =
6,564 MiB, plus ~200 MiB of activations. Starting a new split for each offloaded weight was meant
to let that memory be reused; with a shared copy it can't be.

[`patches/0001-ggml-backend-give-each-split-its-own-copy-of-an-offl.patch`](../patches/0001-ggml-backend-give-each-split-its-own-copy-of-an-offl.patch):
a weight that an earlier split already copied gets a copy of its own in each split that uses it
(without pipeline parallelism), and each split remembers the copies of its inputs. Q2_K_XL on the
dev laptop, all experts on the CPU, op offload:

| `-ub` | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| Compute buffer before | 4,151 MiB | | | |
| Compute buffer with the patch | 328 MiB | 359 MiB | 494 MiB | 801 MiB |
| Reading a 2,048-token prompt (CPU experts: 25.8 t/s) | 131 t/s | 262 t/s | 426 t/s | 610 t/s |

It changes nothing when no weight is reused or offloaded (`--no-op-offload`, generation).

## On the laptop

What fits in 4 GB with op offload (IQ4, `-c 8192`, total VRAM in use):

| `-ub` | Looped layers' experts on the GPU | VRAM |
|---|---|---:|
| 512 | 6, 7 | 3,537 MiB (6–8 doesn't fit) |
| 1024 | 6, 7 | 3,681 MiB |
| 2048 | 6 | 3,571 MiB (6, 7 doesn't fit) |

`tools/linuxpc/bench-prefill-server.sh`: the server itself, long code prompts cut from
`ggml-backend.cpp` (`bench_prefill_client.py`, prompt cache off so every prompt is read in full,
page cache dropped before each setup), then the 7-prompt generation benchmark.

| Setup | 4,092-token prompt (2 runs) | Generation |
|---|---:|---:|
| Old service (CPU experts, `-ub 256`, layers 6–8 on the GPU) | 43.6, 44.4 t/s | 16.7 t/s |
| GPU offload, `-ub 512`, layers 6, 7 | 100.2, 100.5 t/s | 16.1 t/s |
| **GPU offload, `-ub 1024`, layers 6, 7** | **171.3, 171.3 t/s** | **16.2 t/s** |
| GPU offload, `-ub 2048`, layer 6 | 70.5, 252.5 t/s | 15.6 t/s |
| GPU offload, `-ub 2048`, no layer | 201.5, 203.2 t/s | 9.5 t/s (thrashes) |

`-ub 2048` with one looped layer may be faster still, but its two runs disagree by 3.6× and its
generation is slower; not taken. Each setup's first prompt after the page cache is emptied is much
slower (8–98 t/s): the experts come off the drive.

## Same output

`tools/linuxpc/kld-check.sh`: llama-perplexity on 8 chunks × 1,024 tokens of C++ and Python
(`llama-context.cpp`, `convert_hf_to_gguf.py`), KL divergence of the next-token distributions
against the CPU path (all experts on the CPU, `--no-op-offload`, `-ub 512`). The control is the
same CPU path at another batch size, which only changes the order of the arithmetic.

| Against the CPU path | Control: CPU, `-ub 256` | GPU offload, `-ub 512` |
|---|---:|---:|
| Mean KLD | 0.002924 ± 0.000180 | 0.002866 ± 0.000179 |
| 99.9th percentile KLD | 0.105 | 0.131 |
| Same top token | 98.80 ± 0.17% | 98.85 ± 0.17% |
| Perplexity (reference 1.7932) | 1.7930 | 1.7906 ± 0.0028 |

GPU offload moves the output no further from the CPU path than the CPU path moves from itself.

## The drive, the encryption and the PCIe link

`tools/linuxpc/io-bench.sh` and by hand, with the service stopped (a running server keeps its
mapped pages in RAM, which makes "cold" reads look 3× faster than they are):

| | |
|---|---:|
| Model file, cold, through LUKS2 + page cache, default read-ahead (128 KB) | 1.07 GB/s |
| Raw NVMe, direct I/O, 16 MiB reads, one at a time | 2.04 GB/s |
| Page cache, warm | 10.1 GB/s |
| AES-XTS 512-bit (`cryptsetup benchmark`) | 6.8 GB/s per core |
| Host → GPU, pinned / pageable (64 MiB blocks, `pcie-bench`) | 7.24 / 6.04 GB/s |

| Read-ahead on the dm devices | Cold read through LUKS |
|---|---:|
| 128 KB (default) | 1.07 GB/s |
| 512 KB | 2.31 GB/s |
| 2 MB | 2.78 GB/s |
| 8 MB | 3.01 GB/s |

The encryption isn't the bottleneck; the read-ahead is. On the server (GPU offload, `-ub 1024`):

| Read-ahead | First 1,013-token prompts after a cold start | 4,092-token prompt | Generation | NVMe read while generating |
|---|---:|---:|---:|---:|
| 128 KB | 21.9, 17.8 t/s | 69.6, 169.9 t/s | 16.1 t/s | 18 MB |
| **2 MB** | **129.3, 138.2 t/s** | 164.6, 167.3 t/s | 16.2 t/s | 320 MB |
| 8 MB | 102.2, 132.8 t/s | 168.3, 171.1 t/s | 16.2 t/s | 595 MB |

2 MB removes most of the cold-start penalty and costs generation nothing; 8 MB only reads more.
It's a udev rule now: [`tools/linuxpc/61-moe-readahead.rules`](../tools/linuxpc/61-moe-readahead.rules).
Decrypting the drive would gain little and is a risky in-place rewrite, so it stays encrypted.

The GPU's link trains at PCIe 4.0 **x8** (both ends support x16): the laptop's wiring. The IOMMU
runs in translated mode (`DMA-FQ`) for every device; passthrough (`iommu=pt`) might raise copy
speed, but needs a reboot, and the encrypted root then waits for the passphrase at the console.
Not tried.

## The service now

[`tools/linuxpc/llama-inkling.service`](../tools/linuxpc/llama-inkling.service): `-b 2048 -ub 1024`,
op offload on, looped layers 6, 7 on the GPU (was `-ub 256 --no-op-offload`, layers 6–8), prompt
cache and checkpoints off. 3,681 MiB of VRAM. A 4,266-token code question from the dev laptop, the
first request after the restart: read in 31.5 s (135 t/s; ~97 s before), answered correctly,
generated at 15.5 t/s.

## What's left

Copying is now the cost: a 1,024-token batch copies ~24 GB of experts to the GPU (12 non-looped
stored layers once, 10 looped layers three times each) and takes ~6 s, about 4 GB/s against the
6 GB/s the link gives pageable memory. Ideas, none tried yet:

- copy the next split's experts while the GPU computes the current one (copies and compute are
  serial now: each weight copy waits for the GPU);
- copy through a pinned staging buffer (7.2 vs 6.0 GB/s);
- bigger batches without losing a looped layer (the compute buffer at `-ub 2048` is ~1 GB:
  one layer's experts plus activations);
- IOMMU passthrough (reboot, someone at the console).

Multi-turn use is untested: with `-ctxcp 0`, a turn whose prompt differs from the cached one inside
the sliding window re-reads the whole prompt, now at ~170 t/s instead of ~44.
