# Engine changes: GPU-side lookup and the bias patch

2026-11-30. Two changes to llama.cpp `b12865`, each on its own local branch in WSL,
exported as patches in [`patches/`](../patches/). Nothing is pushed or submitted.

| Branch | Tree | Patch file | What |
|---|---|---|---|
| `moe-cache-bias` | `/root/moe-engine/engine-bias` | `0001-moe-cache-keep-the-expert-biases-of-cached-layers-on.patch` | **the fix worth upstreaming** |
| `expert-cache-gpu` | `/root/moe-engine/engine` | `0001-moe-cache-experimental-device-side-lookups-for-singl.patch` | experiment, not worth upstreaming as is |

## 1. Bias patch (`moe-cache-bias`, commit `bc91bfa87`)

`-cmoe`/`-ncmoe` move gpt-oss's expert biases to host memory with the experts,
and the MoE cache only caches the weights, so each bias add ran on the CPU:
three round trips per layer, 170 graph splits per generated token instead of 26
(see [phase6-prefetch.md](phase6-prefetch.md)).

The cache now keeps a device copy of each cached layer's host-resident expert
biases (`llama_moe_cache::get_bias`), counted in its budget, and
`build_moe_ffn` adds those instead. The CPU's share of misses keeps the host
biases. 3 files, about 60 lines.

`tools/bench-bias-patch.sh`: plain `-cmoe -lm none`, no flags, 7 coding prompts × 512 tokens:

| `--moe-cache-mib` | Unpatched | Patched | Gain | Same output |
|---:|---:|---:|---:|---:|
| 4045 | 29.9 t/s | **37.2** | +24% | 7/7 |
| 4854 | 35.7 t/s | **48.1** | +35% | 7/7 |
| 5663 | 41.0 t/s | **59.3** | +45% | 7/7 |

Same as the `-ot ...bias=CUDA0` workaround (37.1 / 48.6 / 56.8), without the flag.
The biases (~26 MiB) now come out of the cache budget, which costs a few slots:
hit rate 86.09% vs 86.29% at 4045 MiB.

Tests: `test-llama-archs` passes (439 tests). That test runs the MoE cache only
for `deepseek2`, which has no expert biases. Adding gpt-oss to it fails two ways
**with and without the patch**, so these are existing gaps in the test fixture,
not regressions: the "Host experts" config misses the CPU result (NMSE 1.5e-3
patched, 4.1e-3 unpatched), and the test's 1.5 MiB cache is too small for
gpt-oss's fixture experts. An upstream PR would need a bigger test cache for
gpt-oss and a look at the host-experts error before it could cover this.

Draft PR text: [upstream-pr-moe-cache-bias.md](upstream-pr-moe-cache-bias.md).

## 2. GPU-side lookup (`expert-cache-gpu`, commit `29a00a8cf`)

New ggml op `GGML_OP_MOE_CACHE_FILL` (CUDA only) plus cache changes, behind
`LLAMA_MOE_CACHE_GPU=1`:

- For a single token, a kernel looks up each chosen expert's slot in a slot map
  on the GPU.
- A miss takes the next slot from a victim list the host planned before the
  token (ClassLRU order), evicts its old expert, and a copy kernel pulls the
  expert straight from pinned RAM into the bank.
- After the token the host reads one log back and replays it into ClassLRU, so
  the policy state stays exact.
- `LLAMA_MOE_CACHE_GPU_VERIFY=N` checks slot maps, owners and every filled
  bank slot against the host experts every N tokens.

Results, 7 coding prompts, biases on the GPU in both:

| Cache | Host lookup | GPU lookup | Change | Same output |
|---:|---:|---:|---:|---:|
| 4045 MiB | 37.1 t/s | 35.2 | −5% | 4/7 |
| 4854 MiB | 48.6 t/s | 50.4 | +4% | 6/7 |
| 5663 MiB | 56.8 t/s | 59.7 | +5% | 7/7 |

- **Splits per generated token: 26 → 2.** GPU idle 4.3 → 1.6 ms per token,
  syncs 56 → 9.
- **But the copy kernel is slower than the copy engine.** Reading experts out of
  a 9 GiB pinned buffer, a kernel gets ~10–12.5 GB/s against 12.7 GB/s for
  `cudaMemcpyAsync` (`pcie-bench big`); with small buffers both reach 12.7. The
  first version (128 blocks) was 9.3 GB/s and made things slower; 1024 blocks
  per matrix is the best found. Copies cost 11.1 ms a token against 10.1 ms for
  uploads, which eats most of what removing the waits saved.
- **Correctness: cache contents verified, one open question.** 112 checks across
  all 7 prompts found 0 slot-map or owner mismatches and 0 bank slots differing
  from their host expert. Run alone, a prompt gives the same text as host
  lookups. In the 7-prompt sequence, 3 prompts pick a different word within the
  first few generated tokens (e.g. "We need to add…" vs "The task: Add…"),
  then continue plausibly. Host lookups give identical text at all three cache
  sizes, so slot positions alone don't change the numbers there. **Cause not
  found.**

Verdict: not worth upstreaming in this form. On this laptop (WSL2, laptop PCIe)
it's a wash. It might do better on native Linux if kernel reads from pinned
memory match the copy engine there; the Linux PC is the place to test that.

## Tools

- `tools/build-engine.sh [tree]`: CUDA build of a llama.cpp tree.
- `tools/bench-gpu-lookup.sh [smoke]`, `tools/verify-gpu-lookup.sh [mib]`: GPU lookup speed and checks.
- `tools/bench-bias-patch.sh`: the bias patch against both earlier setups.
- `tools/profile-cache.sh [bias|gpu]` + `analysis/profile_token.py`: Nsight profile per token, now with top kernels.
- `tools/cost-bench/pcie-bench big [GiB]`: copy engine vs copy kernels on a big pinned buffer.
