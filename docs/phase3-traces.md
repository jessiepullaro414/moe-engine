# Phase 3: expert traces from coding work

2026-11-30, gpt-oss-20b MXFP4 on the dev laptop (setup in [baseline.md](baseline.md)).

## The tool

`tools/moe-trace` (built by `tools/build-trace.sh` against the pinned llama.cpp
build, which stays unmodified) runs chat prompts and records, for every token
and all 24 layers, the router's 4 expert ids and their mixing weights. It reads
the router's own tensors (`ffn_moe_topk-<layer>`,
`ffn_moe_weights_softmax-<layer>`) through llama.cpp's eval callback, keeps
traces in memory and writes one `.npy` pair plus a `.json` per prompt.

Checked (`tools/check-trace.sh`, `tools/check-chunks.sh`, `analysis/check_trace.py`):

- Greedy output is identical with and without tracing.
- Every token/layer has 4 distinct experts, weights sum to 1.
- Tracing costs 15-18% of generation speed (it syncs the GPU 48 times a token).
  It doesn't change the picks, so the traces are valid; timings in traced runs
  are not baseline numbers.
- llama.cpp skips the **last layer's experts for prompt tokens** that produce
  no output (all but the last token of each chunk). Those are marked 254 in the
  traces. A cache never needs those experts for them.
- Picks are sensitive to numerics: experts on CPU vs GPU, or a different prefill
  chunk size, change about 5% of prompt-time picks and make greedy text
  diverge after a few tokens. Router-trace comparisons need a tolerance, as the
  plan already says.

## The prompt set

`benchmarks/prompts.jsonl`, built by `benchmarks/build_prompts.py`: 48 tasks,
all code generation. Tasks that need existing code embed whole files from the
pinned llama.cpp tree (MIT).

| Family | Prompts | What |
|---|---:|---|
| generate | 12 | new code from a spec: embedded C (CAN, debounce), C++, Python, TypeScript, Rust, Go, SQL, bash, CUDA |
| debug | 8 | short buggy code to fix |
| refactor | 6 | a real file, same behaviour |
| tests | 6 | unit tests for a real file |
| translate | 6 | port a real file to another language |
| diff | 6 | agent-style edit, reply with a unified diff only |
| multifile | 4 | 2-3 files at once, up to 3,066 prompt tokens |

Run: `tools/collect-traces.sh coding-v1`, greedy, `-ncmoe 12 -c 8192 -n 1536`.
35,686 prompt tokens and 65,825 generated tokens. 37 of 48 hit the 1,536-token
cap: gpt-oss reasons at length before answering, so most generated tokens are
reasoning, not the final code. Traces, outputs and `stats.txt` are in WSL at
`/root/moe-engine/traces/coding-v1` (48 MB).

## What the traces say

From `analysis/expert_stats.py` (`stats.txt`). Each expert is **12.64 MiB**
(gate + up + down, read from the GGUF); all experts are 9.48 GiB, everything
else 1.79 GiB.

**Generation uses a minority of experts most of the time.** Per layer, the 16
most used of 32 experts handle 80.5% of expert uses (top 8: 53%). Layers 10-13
and 23 are the most concentrated, layers 0-1 the least.

**It's local in time.** 42.9% of the experts a token uses were also used by the
token before it, against 12.5% by chance.

**Prompt reading touches almost everything.** A prompt uses 28.6 of 32 experts
per layer on average. Caching won't speed up prefill much; it's a
generation-speed idea.

**At equal VRAM, a per-layer cache beats llama.cpp's whole-layer split by a
wide margin:**

| VRAM for experts | llama.cpp `--n-cpu-moe` (whole layers) | Static top-N per layer | ...learned on *other* families | LRU per layer |
|---|---:|---:|---:|---:|
| 3.95 GiB | 41.7% (`-ncmoe 14`) | ~70% (N=13) | | |
| 4.74 GiB | 50.0% (`-ncmoe 12`) | 80.5% (N=16) | 80.0% | 86.6% |
| 5.53 GiB | 58.3% (`-ncmoe 10`) | ~85% (N=18) | | |

(Share of generated-token expert uses served from VRAM. LRU starts cold for
every prompt.)

**A coding profile carries across coding tasks.** A static profile learned on
six families and tested on the seventh loses under one point against one
learned on all of them (80.0% vs 80.5% at N=16). That's the plan's main open
question, answered for coding-to-coding: yes. Coding vs non-coding wasn't
tested, by choice.

## What that could mean for speed (rough, to be tested)

From the baseline sweep, a generated token costs about 7 ms with everything on
the GPU, plus about 2.3 ms for each layer whose experts run on the CPU. If CPU
time scaled with the share of expert uses on the CPU, a static top-16 profile
(19.5% on CPU instead of 50%) would give roughly 18 ms a token, about **55
tokens/s against 28 for `-ncmoe 12`** with the same VRAM.

Reasons it may come in lower:

- Every layer would mix GPU and CPU experts, so every layer pays a GPU-to-CPU
  round trip, where `--n-cpu-moe` pays only at the split.
- CPU cost per expert isn't linear: running 1 expert on the CPU costs more than
  a quarter of running 4.
- LRU's extra hits cost PCIe copies: about 13 misses a token at 12.64 MiB each,
  roughly 160 MiB a token. That's probably slower than computing those on the CPU.

That's exactly what the Phase 4 simulator and the first engine experiment have
to settle.

## Not done yet

- Splitting traces into reasoning vs final-answer tokens (outputs are saved).
- Held-out tasks from outside llama.cpp's own code.
- Cross-layer prediction (next layer's experts from this layer's).
- Byte-accurate cache simulation with transfer costs (Phase 4).
