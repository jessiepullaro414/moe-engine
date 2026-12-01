# Phase 9: a RAM tier for Inkling 2 Mini IQ4 on the 14 GiB laptop

2026-12-01. Target laptop (RTX A2000 Laptop GPU 4 GB, i7-11850H, 14 GiB of RAM, Micron 2300
NVMe, Pop!_OS), Ollama's llama-server, the 7 coding prompts × 512 tokens as in
[phase 8](phase8-inkling-linuxpc.md). The question: Inkling 2 Mini UD-IQ4_XS is 15.7 GB, more
than the RAM, and memory-mapped it ran at 4.8 t/s (all experts on the CPU) or 9.3 t/s (looped
layers 6, 7 on the GPU), falling from ~14 t/s to ~2.5 t/s over the run and reading up to 39 GB
from the NVMe per prompt. Can locking the hot experts in RAM fix that?

**Short answer: the thrash wasn't the experts' fault.** llama-server's in-RAM prompt cache
(`--cache-ram`, 8 GiB by default) and its context checkpoints were taking more RAM with every
prompt. Turned off, plain memory-mapping runs IQ4 at **14.8 t/s, flat across all 7 prompts**,
and locking experts adds nothing.

## The hot-expert profile

`tools/trace-inkling.sh` traced expert routing on the 41 coding prompts that are *not* in the
benchmark (Q2_K_XL on the dev laptop, 512 generated tokens each, 20,992 tokens in all), and
`analysis/inkling_profile.py` folded the loop passes (trace layers 24–47) onto stored layers
6–17 and counted generation's expert uses per (layer, expert):
[`tools/linuxpc/inkling-profile.txt`](../tools/linuxpc/inkling-profile.txt).

| Lock budget (IQ4 sizes) | Experts | Share of generation's expert uses |
|---:|---:|---:|
| 2 GiB | 477 | 53.7% |
| 4 GiB | 950 | 74.0% |
| 6 GiB | 1,420 | 85.5% |
| 8 GiB | 1,891 | 92.8% |
| 10 GiB | 2,358 | 97.4% |
| all 13.08 GiB | 3,072 | 100% |

Only 7 of the 3,072 experts went unused. The skew settles early: the first 10 prompts gave
the same table to within 0.2 points.

Tracing gotcha: with `--moe-cache-mib` on, moe-trace's eval callback sees layer 0 only while
generating, and every other layer comes out "skipped". The traces now run without the MoE cache
(`-ncmoe 10` keeps them fast, ~20 t/s), and `trace-inkling.sh check` confirms all 48 layer runs
are recorded.

## moe-pin

[`tools/linuxpc/moe-pin.c`](../tools/linuxpc/moe-pin.c) reads the GGUF's tensor offsets,
memory-maps the file and `mlock`s the byte ranges of the hottest experts (every expert tensor of
the layer: `gate_up`, `down` and their scales) up to a budget, then sleeps. The locked pages are
the same page-cache pages llama-server's own mapping of the file uses, so it needs no change to
llama.cpp. It needs `ulimit -l` above the budget (the laptop's is now 10 GiB, in
`/etc/security/limits.d/90-moe-memlock.conf`).

## Results

`tools/linuxpc/bench-pin.sh` (first round, server defaults) and `tools/linuxpc/bench-ram.sh`
(second round: `--cache-ram 0 -ctxcp 0`, and the page cache dropped before each setup). All
IQ4, `-ub 256 --no-op-offload -cmoe`, memory-mapped.

| Setup | Prompt cache on | Prompt cache off | NVMe read (off) |
|---|---:|---:|---:|
| All experts on the CPU | 4.8 t/s | **13.4 t/s** | 14.2 GB |
| + 6 GiB of hot experts locked | 5.4 t/s | 11.7 t/s | 11.8 GB |
| + 8 GiB locked | 5.5 t/s | 12.7 t/s | 8.2 GB |
| Looped layers 6, 7 on the GPU | 9.3 t/s | **14.8 t/s** | 7.6 GB |
| + 6 GiB locked | 6.0 t/s | 12.2 t/s | 10.8 GB |
| + 8 GiB locked | 6.0 t/s | 14.6 t/s | 6.0 GB |

With the prompt cache on, every setup started at 13–14 t/s and slid to ~2.5 t/s by the 7th
prompt, reading 4 GB from the NVMe on the first prompt and 31–39 GB on the last. With it off,
generation is flat after the first prompt (looped layers on the GPU: 14.2, then 14.8–15.0 t/s on
every prompt) and NVMe reads fall to 9–210 MB a prompt (0.4–1.4 GB with all experts on the
CPU): the first prompt warms the page cache from empty and after that the working set stays in RAM.

## What it says

1. **llama-server's prompt cache was the thrash.** After each request it saves the slot's
   state into RAM (`--cache-ram`, 8,192 MiB by default: 1.3 GB after 4 of these prompts), and
   for Inkling's sliding-window layers it also makes context checkpoints (up to 32 per slot,
   ~160 MB each at 1,350 tokens). On a machine whose RAM is already short of the model, that
   memory comes straight out of the page cache holding the experts, more with every prompt.
   Ollama would hit the same thing on any model that doesn't fit.
2. **Linux's page cache is a good enough expert tier once it has the room.** The hot set is
   skewed (8 GiB covers 93% of uses), so plain LRU-ish page caching keeps it in RAM by itself.
   Locking takes RAM away from that cache and never paid off here, not even on the first
   prompt (10.0 vs 12.9 t/s all on the CPU, 14.1 vs 14.2 with looped layers on the GPU).
   moe-pin stays in the repo for the case where something else competes for RAM.
3. **IQ4 at 14.8 t/s vs Q2 at 19.7 t/s** on the same 4 GB laptop: the 4-bit file, with better
   output expected (quality not measured), now runs at three-quarters of Q2's speed. Q2's best
   setup (looped layers 6, 8, 12, 13, 14 on the GPU, `-lm none`) rerun with the prompt cache off:
   19.7 t/s (19.6 with it on), as Q2 fits in RAM either way, but peak RAM falls from 9.9 to
   7.3 GiB.
4. **The tradeoff of the flags.** `--cache-ram 0` drops saved states of *other*
   conversations; the slot's own KV cache still serves the current one. `-ctxcp 0` drops
   checkpoints, which llama-server uses to reuse a conversation when the new prompt differs
   from the cached one partway through (for example a chat template that drops earlier
   reasoning). Without them such a turn re-reads its whole prompt (~31–38 t/s here). A small
   number (`-ctxcp 2`–`4`, ~0.3–0.7 GB at these lengths) may be the right middle; not
   measured, as these benchmarks are single-turn.

Best IQ4 command on the laptop:

```
cd ~/.local/lib/ollama/cuda_v13 && LD_LIBRARY_PATH=~/.local/lib/ollama:~/.local/lib/ollama/cuda_v13 \
  ../llama-server -m ~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf -ngl 99 -fa on -c 8192 -np 1 \
  -ub 256 --no-op-offload --cache-ram 0 -ctxcp 0 \
  -ot 'blk\.(6|7)\.ffn_(gate_up|down)_exps\.(weight|scale)=CUDA0' -cmoe
```

Not measured: multi-turn conversations, contexts beyond 8,192, output quality of Q2 vs IQ4.
