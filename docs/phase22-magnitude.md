# Phase 22: Magnitude on the 4 GB laptop

2026-12-12. [Magnitude](https://github.com/magnitudedev/magnitude) is an open-source inference engine (Rust,
Apache 2.0) built around the same idea as this project: keep the most used experts of a mixture-of-experts model
on the GPU, the next tier in RAM, the rest on the SSD, and predict which experts the next tokens need so they are
read ahead. It is not built on llama.cpp: it has its own kernel compiler, tunes kernels per GPU, and pairs each
model with a draft model for speculative decoding. Its catalog lists both models we run, Qwen4-35B-A3B and
Inkling 2 Mini, so we installed it on the laptop and measured it against our llama.cpp services.

Short version: on a 4 GB GPU it runs, but only with a short context, at about half our generation speed, and it
can't keep a long conversation going. It read the prompt faster than our 82k service, but slower than our 41k one.

## Setup

- Magnitude 0.3.28, CLI only, installed with its script pinned to that version (`install.sh --version 0.3.28`).
  The script checks a SHA-256 and a signature and downloads only from the project's GitHub releases. It installs
  into `~/.magnitude`, needs no sudo and doesn't touch systemd. Its telemetry goes to a collector on 127.0.0.1.
- Our model files were used in place (`magnitude models folders add ~/models/qwen4-35b-a3b` and the Inkling folder),
  so the GGUFs are the same as our services': Qwen4 UD-Q2_K_XL and Inkling UD-IQ4_XS.
- Magnitude ran with `magnitude serve` in the foreground on 127.0.0.1:10100, API at `/inference/v1`, with nothing
  else on the GPU. Our Qwen4 service was stopped for the test and started again afterwards.
- One client measured every engine the same way:
  [`openai_speed.py`](../tools/linuxpc/openai_speed.py). It uses only what the client sees: time to the first
  token, and output tokens after the first one divided by the time after it, with the server's own token counts.
  Thinking off, about 600 tokens out for the short test, an 11,482-token prompt (prose, from `preamble-source.md`)
  for the long one. Two passes each; the tables give pass 2, pass 1 is in the JSON.

## It doesn't fit at its own minimum context

Magnitude never serves below 32K of context, because an agent's prompt and tools fill a smaller one. On this
laptop its planner said every model missed 32K by a little:

| Model (our file) | At 32K | Planner's answer |
|---|---|---|
| Qwen4-35B-A3B UD-Q2_K_XL | needs 70 MB more | fits at 24K |
| Inkling 2 Mini UD-IQ4_XS | needs 130 MB more | fits at 24K |

The draft model was switched off automatically ("this model doesn't fit this computer"). We set Qwen4 to 24K by
hand (`magnitude models context ID 24k`). It loaded in 130 s, but the first request, a two-word prompt, was
turned away: the GPU needed 292 MB of working memory and had 254 MB free. At 16K it loaded in 89 s and answered.

## Qwen4-35B-A3B

| | Magnitude, 16K | Our service as it runs, 82k, `-ub 256` | Our 41k setup, `-ub 1024`, layer 0's experts on the GPU |
|---|---:|---:|---:|
| Generation, short prompt | 14.1 t/s | 28.7 t/s | 28.8 t/s |
| Reading an 11,482-token prompt | 206 t/s (55.7 s) | 143 t/s (80.5 s) | 375 t/s (30.7 s) |
| A second question on the same document | failed: GPU memory | 144 t/s, whole prompt read again | 378 t/s, whole prompt read again |
| 400 tokens out with that document in context | failed: GPU memory | 26.9 t/s | 27.5 t/s |
| SSD reads, both passes | 190.7 GB | 16.6 GB | not measured |

- **Generation is half our speed.** Magnitude's own estimate before loading was "~28 tok/s"; it measured 14–15.
  It read 190 GB from the SSD in the two passes, so on this machine its expert tiers keep almost nothing on the
  GPU ("Streamed (0% in memory)" in its plan) and the RAM tier doesn't hold enough to stop the streaming. The
  inference worker held about 11 GB of RAM.
- **Prompt reading sits between our two setups.** It beat our 82k service, which runs with 256-token prompt
  batches (see below), and lost to the 41k setup by almost 2 to 1.
- **It can't continue a conversation here.** Every request after the long prompt failed the same way. Its log
  says `ledger admission refused ... on_device=292052996` with 55–187 MB free on the GPU. The cached prompt and
  the next request's working memory don't fit in 4 GB together. That is the case an editor's agent lives in, so
  this alone rules it out for the laptop.
- The "second question" rows for llama.cpp re-read the whole prompt. The test changes the last few words of the
  prompt, and Qwen4's recurrent layers can only rewind to a saved checkpoint. The last checkpoint is a few tokens
  before the end, so a change that close to the end means starting over. An editor appends to a thread rather than
  editing its end, so [phase 21's thread test](phase21-qwen4-as-a-service.md) is the one that reflects real use.
  This row is only here to compare with Magnitude.

## Inkling 2 Mini

| | Magnitude, 16K | Our Inkling service, 40,960 |
|---|---:|---:|
| Generation, short prompt | 5.0 t/s | 16.7 t/s ([phase 8](phase8-inkling-linuxpc.md) onward) |
| 11,482-token prompt | refused | read |

Magnitude refused the long prompt outright: "the request's context needs 922746880 bytes of memory, past the
421575980 the loaded model can give it". Inkling's attention cache is much larger per token than Qwen4's.

## The 82k service now runs with 256-token batches

Phase 21 set the Qwen4 service to `-c 81920 -ub 512` and measured prompts at about 250 t/s. That figure was a C++
source file read twice, scored on the second read. On 2026-12-09 the installed unit was changed to `-ub 256`,
after one CUDA out-of-memory abort in the middle of a prompt with 22 MiB of VRAM left. The backup is
`/etc/systemd/system/llama-qwen4.service.bak-ub512-20261209`. That edit is in the working tree's
`tools/linuxpc/llama-qwen4.service` but isn't committed. On today's prose prompt the 256 setting reads at 143 t/s,
against 375 t/s for the 41k setup. Prompt reading at 82k context costs more than the phase 21 numbers suggested.

## What it would take

None of Magnitude's published benchmarks are on a GPU this small; the smallest is a 24 GB card. Nothing here says
the engine is slow on the hardware it targets. It says that on 4 GB, a 32K-minimum design with draft models and
on-GPU working memory sized for bigger cards doesn't fit. To be useful here it would need:

- a context below 32K that still leaves room for the next request;
- working memory that shrinks to the GPU;
- a way to keep more experts in RAM instead of streaming 95 GB per pass from the SSD.

Our llama.cpp services stay as they are.

## Not measured

- Tool calls and compaction under Magnitude. A follow-up request after a long prompt failed, so neither check
  could get past its second turn.
- Magnitude with its draft model. The planner disabled it on this machine.
- Its other quants (IQ2_S, IQ3_XXS from its catalog, NVFP4). They weren't downloaded.

## To repeat

```sh
curl -fsSL https://magnitude.dev/install.sh -o magnitude-install.sh   # read it first
sh magnitude-install.sh --version 0.3.28
M=~/.magnitude/bin/magnitude
$M models folders add ~/models/qwen4-35b-a3b
$M serve &                     # 127.0.0.1:10100
$M models list                 # wait for "Assessment: Complete"; note the model ID
$M models context ID 16k && $M models load ID
python3 -I openai_speed.py http://127.0.0.1:10100/inference/v1 ID preamble-source.md 12000 out.json
python3 -I openai_speed.py http://127.0.0.1:8080/v1 qwen4-35b-a3b preamble-source.md 12000 out.json   # llama.cpp
```

Stop `serve` by its process ID: a `pkill -f "magnitude serve"` also matches the shell that runs it. Results are in
[`benchmarks/phase22-magnitude/`](../benchmarks/phase22-magnitude/).
