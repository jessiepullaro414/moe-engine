# Upstream: ggml-backend : give each split its own copy of an offloaded weight it reuses

Not submitted. Branch `up/sched-weight-copies` (one commit on llama.cpp master `59b716523`, 2026-12-03),
patch `patches/master-59b716523/0001-ggml-backend-give-each-split-its-own-copy-of-an-offl.patch`.

## Notes for the owner (not for the PR)

- **An open upstream PR does the same thing, with a test.** #33256 "ggml : use a separate host weight copy
  for each split" (open, updated 2026-12-02, fixes issue #32910) changes `ggml_backend_sched_split_graph` the
  same way for `n_copies == 1`, also removes the `LLM_ARCH_INKLING2_LOOP` early return in
  `sched_copy_experts`, and adds a `test-backend-sched` case. Its author reports the compute buffer of
  Inkling-2-Mini IQ4_NL going from 6737 to 788 MiB at `-ub 512`. Two earlier PRs (#32809 closed, #32807
  merged) touched the same area. AGENTS.md says not to open a PR when an open one covers the same problem:
  test and comment on #33256 instead. I did not build it.
- **The patch trades speed for memory on this 8 GB card.** Master already fits the looped weights in 4.1 GB
  at `-ub 256` here, and reads prompts faster than the patch, because each pass now copies its experts again
  over PCIe instead of keeping one copy. The patch only pays where the shared copies do not fit (a 4 GB
  card). I could not show that case on this machine; the phase 10 numbers (b12865, 4 GB laptop) are older and
  were not repeated. The PR text says so; do not describe this as a speedup.
- Rebase: applies to master cleanly (`ggml-backend.cpp` changed once upstream, a view-init fix, elsewhere).
  Independent of the other four; the read-ahead patch applies on master without it as well.
- I moved and shortened the comments to follow AGENTS.md (short, no hard wraps).

## PR text

Title: `ggml-backend : give each split its own copy of an offloaded weight it reuses`

```markdown
## Overview

With op offload, the scheduler keeps one copy per tensor and backend of a host weight that a GPU split uses, so a weight used by several splits (the looped layers of inkling2_loop run 3 times per token) stays allocated in the compute buffer from its first use to its last. A weight that an earlier split already copied now gets its own copy in each split that uses it, when pipeline parallelism is off (n_copies == 1), and the compute buffer holds one layer at a time.

With all experts of Inkling-2-Mini UD-Q2_K_XL in host memory and op offload, the compute buffer drops from 4145 to 322 MiB at `-ub 256` and from 4756 to 753 MiB at `-ub 2048`. The cost is speed when the old buffer fits: each pass copies its experts again.

## Additional information

Each split keeps the copies of its inputs, and `ggml_backend_sched_copy_input` and the prefetch read the copy from there. Generation, `--no-op-offload` and graphs where no weight is reused are not changed (not measured separately, by reading the code only).

This overlaps with #33256, which makes the same change with a scheduler test. If that one is the way to go I am happy to close this.

<details>
<summary>Measurements</summary>

RTX 3070 Ti Laptop GPU (8 GB), Intel i9-12900H, 24 GB RAM, Linux (WSL2), CUDA build of master 59b716523. Inkling-2-Mini-UD-Q2_K_XL, `llama-server -ngl 99 -fa on -c 4096 -np 1 -b 2048 -cmoe -lm none`, prompt of 2048 tokens (docs/build.md), cache off, 3 repetitions, second and third shown; order master, patch, patch, master:

| | -ub 256 | -ub 2048 |
|---|---:|---:|
| CUDA0 compute buffer, master | 4144.51 MiB | 4755.99 MiB |
| CUDA0 compute buffer, with this change | 322.32 MiB | 753.42 MiB |
| VRAM used by the server, master / change | 5624 / 1802 MiB | 6514 / 2512 MiB |
| prompt reading, master | 252-255 t/s | 687-709, 685-695 t/s |
| prompt reading, with this change | 153-154 t/s | 572-593, 576-586 t/s |

On this card master fits and is faster (about 40% at `-ub 256`, 15% at `-ub 2048`). A card that cannot hold the 4-5 GB compute buffer cannot run master's configuration at all; I did not have such a card in this test (an older run on a 4 GB laptop with b12865 went from a 4151 MiB buffer that did not fit to 328 MiB).

</details>

<details>
<summary>Tests</summary>

`test-llama-archs` passes (441 of 441, 3 runs with random seeds). `test-backend-sched`, `test-alloc`, `test-opt` pass. `test-backend-ops` was started and stopped partway (about 16,600 lines, no failure) because it does not run the scheduler; I have not run it to the end on this branch. No new test was added: #33256 has one for this case. Not tested: several GPUs, pipeline parallelism (the change is off there), Vulkan, Metal, perplexity (the data copied is the same, I did not compare outputs).

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. The code, the benchmark scripts and this description were written with Claude (Anthropic) and the benchmarks were run on my machine. [owner: say here what you reviewed yourself]

_Written with Claude Sonnet 5.5_
```

## Measured and not measured

Measured (`tools/upstream/copies-ab.sh`): buffers, VRAM, prompt speed. Not measured: the 4 GB case on current
master, outputs compared, the full `test-backend-ops` run.
