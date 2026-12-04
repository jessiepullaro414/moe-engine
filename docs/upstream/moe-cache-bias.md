# Upstream: moe-cache : keep the expert biases of cached layers on the device

Not submitted. Branch `up/moe-cache-bias` (one commit on llama.cpp master `59b716523`, 2026-12-03),
patch file `patches/master-59b716523/0001-moe-cache-keep-the-expert-biases-of-cached-layers-on.patch`.
This replaces the older draft `upstream-pr-moe-cache-bias.md` (b12865). Notes for the owner come first,
the text for the pull request is under "PR text".

## Notes for the owner (not for the PR)

- Rebase: the commit applies to master without a conflict. `src/llama-graph.cpp` changed upstream since
  b12865 (two commits, elsewhere in the file); `llama-moe-cache.cpp` and `.h` did not change.
- Duplicate check (read-only, `gh search`, GitHub's search limit was hit before every query ran): no open
  or merged PR found for biases of cached layers. There are many open MoE cache PRs
  (#33283, #33490, #33479, #33248, #32076, #33130, #33612, #33473 ...), so look again right before
  submitting. AGENTS.md says not to open a PR when an open one covers the same problem.
- The old claim "outputs identical on all prompts" is no longer true on master, see the next section.
  The text below says what is true.
- The AI disclosure line in the PR text must be true when you post it. Edit it to say what you did.
- Only one PR may be open at a time for a new contributor (CONTRIBUTING.md).

## What changed in the measurement since b12865

On current master the output with this patch is the same as the output of master with the biases forced
onto the GPU by `-ot`, on all 7 prompts (the placement the patch produces by itself). It is not identical
to unpatched `-cmoe` with the cache on 2 of 7 prompts (5 of 7 are identical): a bias add moved from the
CPU to the GPU, and the two backends do not round the same way (the CUDA path fuses some of these ops).
The experts-on-CPU run without the cache differs from both on all 7 prompts, so the cache already changes
the output of gpt-oss at the last bits, with or without this patch. I did not measure perplexity or KL.

## PR text

Title: `moe-cache : keep the expert biases of cached layers on the device`

```markdown
## Overview

With `-cmoe` or `-ncmoe`, the expert biases of gpt-oss go to host memory together with the experts, but the MoE cache only caches the expert weights. Every `ADD_ID` of a bias then runs on the CPU, so each cached layer pays host round trips (a one-token gpt-oss-20b graph has 170 splits instead of 26).

This keeps a device copy of the host expert biases of the layers the cache serves, counted in the cache budget, and `build_moe_ffn` adds those. gpt-oss-20b generation with the cache is 26-42% faster in the cases below. The misses computed on the CPU (`--moe-cache-cpu-share`) keep the host biases.

Until this is merged, `-ot 'blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'` before `-cmoe` gives the same placement.

## Additional information

<details>
<summary>Measurements</summary>

RTX 3070 Ti Laptop GPU (8 GB), Intel i9-12900H, 24 GB RAM, Linux (WSL2), CUDA build of master 59b716523. gpt-oss-20b MXFP4, `-ngl 99 -fa on -c 8192 -b 2048 -ub 512 -n 512 -cmoe -lm none --moe-cache-mib N`, 7 coding prompts x 512 greedy tokens (3584 tokens), generation speed over all prompts. Order master, patch, patch, master on a quiet machine:

| --moe-cache-mib | master | with this change | gain |
|---:|---:|---:|---:|
| 4045 | 30.2, 30.0 t/s | 37.4, 38.6 t/s | +26% |
| 4854 | 36.8, 36.5 t/s | 49.4, 47.9 t/s | +33% |
| 5663 | 42.4, 41.8 t/s | 58.7, 60.6 t/s | +42% |

Graph splits for one token: 170 on master, 26 with the change (same at every size). Cache hit rates are the same with and without the change (for example 95.4% and 95.3% at 5663).

Outputs: with the change, 7 of 7 prompts produce the same text as master with `-ot` putting the biases on CUDA0. Against unpatched master with the cache, 5 of 7 prompts are identical and 2 differ: the bias add runs on the GPU instead of the CPU and the two do not round the same way. The run without the cache (experts on the CPU) differs from both on all 7 prompts, so the MoE cache already changes the last bits of the output of this model.

</details>

<details>
<summary>Tests</summary>

`test-llama-archs` passes (441 of 441, 3 runs with random seeds). It runs the MoE cache only with deepseek2, which has no expert biases, so it does not exercise this change. `test-backend-sched`, `test-alloc`, `test-opt` and the chat and arg tests pass. Adding `LLM_ARCH_OPENAI_MOE` to `host_experts_test` failed with and without this change on b12865 (its fixture has too small a cache); I did not repeat that on master. Not tested: other architectures with expert biases, several GPUs, Metal or Vulkan, `--moe-cache-cpu-share` above 0, perplexity or KL against the previous output. If you would like a test, please tell me how you would size the gpt-oss fixture.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. The code, the benchmark scripts and this description were written with Claude (Anthropic) and the benchmarks were run on my machine. [owner: say here what you reviewed yourself]

_Written with Claude Sonnet 5.5_
```

## Measured and not measured

Measured here on 2026-12-03 and 2026-12-04: every number in the tables above, the split counts, the test
results (`tools/upstream/bias-ab.sh`, `bias-ot.sh`, `trace-run.sh`; raw logs are in `/root/moe-engine/bench/up`
on the dev PC, not in the repo). Not measured: other GPUs, perplexity, KL, other models with expert biases.
