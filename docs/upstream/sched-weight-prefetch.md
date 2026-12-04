# Upstream: ggml-backend : read ahead the host weights that the next splits copy

Not submitted. Branch `up/sched-weight-prefetch` (one commit on llama.cpp master `59b716523`, 2026-12-03),
patch `patches/master-59b716523/0001-ggml-backend-read-ahead-the-host-weights-that-the-ne.patch`.

## Notes for the owner (not for the PR)

- **The headline effect cannot be shown on this machine.** The patch matters when the model's weights do not
  all fit in RAM (the 14 GiB laptop, page cache evicted between prompts, phase 12: 17.6 s to 1.5 GB/s of copy
  speed). This dev PC has 24 GB of RAM and a Q2 file of about 8 GB, so everything stays cached. I tried the
  closest thing, a cold first prompt (page cache dropped, server started with `--no-warmup`), and saw no
  difference: see the table. The laptop numbers in phase 12 (b12865, IQ4 file) are the only evidence and
  were not repeated here. Without a reproduction a reviewer will ask for one; run the churn test on the
  laptop (`tools/linuxpc/bench-churn.sh`) on this branch before posting.
- Possible overlap, not a duplicate: #32515 "llama : read ahead offloaded tensors when the mapping is not
  populated" (open) issues larger `madvise` hints, but at model load time, not before each split's copies.
  Someone may ask why the two are separate.
- Reviewers may dislike: the environment variable `GGML_SCHED_NO_WEIGHT_PREFETCH`, Linux-only code in the
  scheduler, and the fixed distance of two splits ahead. All are unproven choices from one machine.
- Rebase: applies to master cleanly and does not need the weight-copies patch. I moved the includes after
  the existing ones.
- `test-llama-archs` run 1 on this branch failed once, in `clover_moe` on CUDA0 (NMSE 1.22e-4), with seed
  4198988781. Master fails identically with that seed (measured), so it is the known flaky test, not this patch.

## PR text

Title: `ggml-backend : read ahead the host weights that the next splits copy`

```markdown
## Overview

With op offload of memory-mapped weights that do not all fit in RAM (the experts of a MoE model on a small machine), each weight copy stops at every page fault to read from storage in small pieces. Before a split's copies, this calls `madvise(MADV_WILLNEED)` on the host weights of the split two ahead, so the reads overlap the earlier copies. It is advice only: the data copied is the same.

On a laptop with 14 GiB of RAM and a 17 GB MoE model, prompt batches after a long generation phase copied experts at 1.5-2.2 GB/s instead of 5.7-6.0 GB/s. I could not reproduce this on the development machine used for this PR, see below.

## Additional information

Linux only (`#if defined(__linux__)`). `GGML_SCHED_NO_WEIGHT_PREFETCH` turns it off. It does nothing for weights that are not in a mapping (the hint fails and is ignored).

<details>
<summary>What I measured</summary>

RTX 3070 Ti Laptop GPU (8 GB), 24 GB RAM, Linux (WSL2), CUDA build of master 59b716523. Inkling-2-Mini-UD-Q2_K_XL (about 8 GB, fits in RAM), `llama-server -ngl 99 -fa on -c 4096 -b 2048 -ub 512 -cmoe --no-warmup`, page cache dropped before each start, the first prompt of 2048 tokens (op offload copies every expert), then a second:

| run (order as listed) | first prompt | second prompt |
|---|---:|---:|
| master | 361.5, 360.9 t/s | 398.0, 396.1 t/s |
| this change | 381.9, 366.8 t/s | 402.8, 399.1 t/s |
| this change, `GGML_SCHED_NO_WEIGHT_PREFETCH=1` | 375.5, 373.7 t/s | 400.8 t/s |

Nothing separates the three: the differences are inside the run-to-run spread. The data is in RAM or in the host's cache of the VM disk, so the page faults are cheap. The effect on a machine that is short of RAM is not shown here.

</details>

<details>
<summary>Tests</summary>

`test-llama-archs` passes (441 of 441) in 2 of 3 runs; the failing run (`clover_moe`, CUDA0, NMSE 1.22e-4) fails the same way on unmodified master with the same seed. `test-backend-sched`, `test-alloc`, `test-opt` pass. Not tested: macOS, Windows, NUMA, machines short of RAM on this branch.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. The code, the benchmark scripts and this description were written with Claude (Anthropic) and the benchmarks were run on my machine. [owner: say here what you reviewed yourself]

_Written with Claude Sonnet 5.5_
```

## Measured and not measured

Measured: the table (`tools/upstream/prefetch-cold.sh`), the test results. The laptop numbers quoted in the
overview come from phase 12 (b12865, a different file and machine) and were not repeated on master.
