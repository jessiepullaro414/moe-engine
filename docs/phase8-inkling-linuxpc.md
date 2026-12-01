# Inkling 2 Mini on the Linux PC

2026-11-30. The target machine: a laptop with an RTX A2000 Laptop GPU (4 GB, 3.7 GB
usable), i7-11850H, 14 GiB of RAM, Micron 2300 NVMe, Pop!_OS 26.04. llama.cpp is the
server that Ollama 0.40.18 ships (`~/.local/lib/ollama/llama-server`, CUDA 13 backend in
`cuda_v13/`), so nothing was compiled.

## The model

Inkling 2 Mini (Thinking Machines, Apache-2.0): 26.4B parameters, 3.4B active,
128 experts per layer with 8 used, no expert biases. 24 stored layers; layers
**6–17 run 3 times** per token (`inkling2_loop`, `loop.start 6`, `loop.end 18`,
`loop.count 3`), so 48 layer runs per token.

Files in `~/models/inkling-2-mini/` (from `unsloth/Inkling-2-Mini-GGUF`, SHA-256 checked):

| File | Size | Experts (`tools/linuxpc/gguf_experts.py`) |
|---|---:|---:|
| UD-Q2_K_XL | 9.14 GB | 7.35 GiB, 218–390 MiB per layer |
| UD-IQ4_XS | 15.73 GB | 13.07 GiB, 526–668 MiB per layer |

## Getting it onto the 4 GB GPU

- Run the server from `~/.local/lib/ollama/cuda_v13` (ggml finds `libggml-cuda.so` in
  the current directory), with `LD_LIBRARY_PATH=~/.local/lib/ollama:~/.local/lib/ollama/cuda_v13`.
- `--no-op-offload` is needed: otherwise prompt batches copy a layer's experts to the
  GPU and the compute buffer wants 4.5–5 GB. With it, prompt-time expert work stays on
  the CPU.
- `-ub 256`, `-c 8192`: 946 MiB of non-expert weights + ~500 MiB KV + ~490 MiB compute
  = ~2 GB, leaving ~1.5 GB for experts.

## Results

`tools/linuxpc/run-inkling.sh` + `bench_client.py`: the 7 coding prompts, 512 generated
tokens each, greedy, through `/v1/chat/completions`.

| Setup | Generation | Prompt reading | NVMe read | Peak RAM | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Q2, all experts on the CPU (`-cmoe -lm none`) | 16.5 t/s | ~55 t/s | ~0 | 10.7 GiB | 2.2 GB |
| Q2, + 1.5 GB expert cache (`--moe-cache-mib 1536`) | 10.1 t/s | ~54 t/s | ~0 | 11.4 GiB | 3.6 GB |
| Q2, last 4 stored layers on the GPU (`-ncmoe 20`) | 17.5 t/s | ~59 t/s | ~0 | 9.9 GiB | 3.4 GB |
| **Q2, looped layers 6, 8, 12, 13, 14 on the GPU** | **19.6 t/s** | **~71 t/s** | ~0 | 9.9 GiB | 3.5 GB |
| IQ4, all experts on the CPU, memory-mapped | 4.8 t/s (13.0 → 2.5) | 3–18 t/s | 94 GB | 13.1 GiB | 2.3 GB |
| IQ4, looped layers 6, 7 on the GPU, memory-mapped | 9.3 t/s (15.0 → 4.7) | 7–35 t/s | 37 GB | 13.1 GiB | 3.4 GB |

The IQ4 rows ran with llama-server's in-RAM prompt cache on (its default); with it off, IQ4
runs at 13.4 and 14.8 t/s, flat: see [Phase 9](phase9-ram-tier.md).

Best today:

```
cd ~/.local/lib/ollama/cuda_v13 && LD_LIBRARY_PATH=~/.local/lib/ollama:~/.local/lib/ollama/cuda_v13 \
  ../llama-server -m ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf -ngl 99 -fa on -c 8192 \
  -ub 256 --no-op-offload -ot 'blk\.(6|8|12|13|14)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0' -cmoe -lm none
```

## What it says

1. **Put looped layers on the GPU, not the last ones.** Each looped layer's experts
   are used 3 times a token, so 5 looped layers cover 15 of 48 layer runs, against 4
   for `-ncmoe 20`, in about the same VRAM: 19.6 vs 17.5 t/s.
2. **llama.cpp's expert cache loses on this model, and seems to count looped layers
   3 times.** Its log reports 15,582 MiB of host experts for a file whose experts are
   7.35 GiB, and it sizes its slots as 48 layers. At 1.5 GB it holds only ~1.5
   tokens' worth, and uploads cost more than computing on the CPU (10.1 vs 16.5 t/s).
   Worth an upstream issue: a looped layer's three passes share the same expert
   tensors and should share cache slots.
3. **"Virtual RAM" by memory-mapping works but thrashes.** IQ4's 15.7 GB doesn't fit
   in 14 GiB. Generation starts at 13–15 t/s, then collapses as the run goes on,
   reading up to 39 GB from the NVMe for one prompt. Prompt reading touches almost
   every expert (Phase 3: ~29 of 32 per layer for gpt-oss), so each new prompt flushes
   the hot generation experts out of RAM, and Linux's page cache knows nothing about
   experts. Swap would be worse: it would also *write*.
4. **What would make IQ4 usable at 14 GiB** is an expert-aware RAM tier: lock the hot
   experts in RAM (from a usage profile), stop prompt reading from evicting them, and
   stream only the cold ones. That's the plan's RAM tier, and the most interesting
   engine work left. **With the 32 GB RAM upgrade, IQ4 fits whole** and should run near
   its early 14–15 t/s throughout (estimate, from the non-thrashing prompts).

Not measured: output quality of Q2 vs IQ4, longer contexts, power and thermals.

## The looped-layer fix (llama.cpp branch `moe-cache-loop`, commit `77a4b0a0e`)

`inkling2_loop` expands Inkling's 24 stored layers into 48 cache slots: layers 24–47
are copies of the looped layers 6–17 and hold the same tensor pointers
(`post_arch_tensors` in `src/models/inkling2-loop.cpp`). The MoE cache treated each as
its own layer.

The fix (`patches/0001-moe-cache-share-the-slots-of-looped-layers-that-run-.patch`, on
top of the bias patch): a layer whose experts are the same tensors as an earlier
layer's, on the same device, now uses that layer's slots, slot map and LRU keys. It
keeps its own slot-map tensor, so the scheduler still copies one, and the cache still
plans, for every lookup. The layer clock advances once per token, not once per pass,
so looped experts don't look 3× older when victims are chosen.

On the dev laptop (RTX 3070 Ti, same flags as the target: `-cmoe -lm none
--moe-cache-mib 1536 -ub 256 --no-op-offload`, 7 coding prompts × 512 tokens,
`tools/test-loop-fix.sh`):

| | No cache | Cache before | Cache with fix |
|---|---:|---:|---:|
| Generation | 9.0 t/s | 13.1 t/s | **21.1 t/s** |
| Host experts the cache counts | | 15,582 MiB | 7,523 MiB |
| Slots per layer | | ~10% | ~20% |
| Hit rate | | 54.6% | 78.5% |
| Uploaded | | 1.53 TB | 0.71 TB |

- Greedy output identical before and after the fix on all 7 prompts. Both differ from
  the no-cache run after 63–563 characters: there the experts run on the CPU, which
  rounds differently.
- `test-llama-archs` now also runs `inkling2_loop` with host experts and the MoE cache:
  OK (2.4e-08). One unrelated run failed `clover_moe` on the plain GPU config
  (1.48e-4); it passed 5 of 5 reruns, as the test picks a random seed each run.
- On the target laptop my first build died with "Illegal instruction": it was compiled
  for the dev laptop's Alder Lake CPU. `tools/build-dist.sh` builds every CPU variant and
  picks one at run time, as Ollama does; that build runs there with Ollama's CUDA 13
  runtime (`~/moe-engine/llama`, `SERVER=ours` in `run-inkling.sh`).

On the target laptop (`tools/linuxpc/bench-loopfix.sh`):

| Setup | Generation | Hit rate | Uploaded | NVMe read |
|---|---:|---:|---:|---:|
| Q2, 1.5 GB cache, before the fix (Ollama's build) | 10.1 t/s | | | ~0 |
| **Q2, 1.5 GB cache, with the fix** | **17.1 t/s** | 77.8% | 717 GB | ~0 |
| Q2, 5 looped layers on the GPU (no cache) | 19.6 t/s | | | ~0 |
| IQ4 memory-mapped, 1.1 GB cache, with the fix | 3.7 t/s (5.9 → 2.0) | 54.1% | 2.7 TB | 102 GB |

So on the 4 GB laptop the fixed cache is now level with the layer split (17.5) but
still behind placing the looped layers statically (19.6): 1.5 GB holds only ~3 tokens'
worth of experts. With IQ4 streamed from the NVMe, cache uploads from pageable,
thrashing memory make things worse, not better.
