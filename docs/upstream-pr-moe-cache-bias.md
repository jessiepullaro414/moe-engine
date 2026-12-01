# Draft PR: moe-cache : keep the expert biases of cached layers on the device

Patch: `patches/0001-moe-cache-keep-the-expert-biases-of-cached-layers-on.patch`
(branch `moe-cache-bias` on top of `b12865`). Not submitted.

---

**moe-cache : keep the expert biases of cached layers on the device**

`-cmoe`/`-ncmoe` move a layer's expert biases (`ffn_{gate,up,down,gate_up}_exps.bias`)
to host memory together with the experts, but the MoE cache only caches the
expert weights. Each `ADD_ID` of a bias then runs on the CPU, and every cached
layer pays one host round trip per bias add.

With gpt-oss, a single-token graph has 170 splits instead of 26 (per layer:
GPU, lookup + gate on GPU, gate bias on CPU, up on GPU, up bias on CPU,
activation + down on GPU, down bias on CPU).

This keeps a device copy of the host-resident expert biases of each cached
layer (`llama_moe_cache::get_bias`), counted in the cache budget, and uses it in
`build_moe_ffn`. The misses computed on the CPU (`--moe-cache-cpu-share`) keep
the host biases. For gpt-oss-20b the biases are 32 × 2880 f32 per tensor,
~26 MiB in all.

gpt-oss-20b MXFP4, RTX 3070 Ti Laptop GPU (8 GB, WSL2), `-cmoe -lm none`,
7 coding prompts × 512 generated tokens, greedy:

| `--moe-cache-mib` | before | after |
|---:|---:|---:|
| 4045 | 29.9 t/s | 37.2 t/s |
| 4854 | 35.7 t/s | 48.1 t/s |
| 5663 | 41.0 t/s | 59.3 t/s |

Outputs are identical on all prompts and sizes. Until this is merged,
`-ot 'blk\.[0-9]+\.ffn_(gate|up|down)_exps\.bias=CUDA0'` placed before `-cmoe`
gives the same result.

Testing: `test-llama-archs` passes. It exercises the MoE cache only with
`deepseek2`, which has no expert biases. Adding `LLM_ARCH_OPENAI_MOE` to
`host_experts_test` fails both with and without this change: the "Host experts"
config NMSE is 4.1e-3 (1.5e-3 with it), and the test's 1536 KiB cache is too
small for the gpt-oss fixture. Happy to add a test if you can suggest how you'd
like it sized.

---

Before submitting:
- Check upstream `master` hasn't changed `llama-moe-cache.cpp` since b12865 (rebase).
- Read the contributing guide and PR template.
- Decide whether to sort out the gpt-oss test fixture first.
