# MoE engine

An adaptive expert cache for mixture-of-experts models, so a PC can run models
bigger than its VRAM and RAM. The plan is in [docs/plan.md](docs/plan.md).

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The write-up
of the findings so far is at [jessiescars.com/research](https://jessiescars.com/research).

**Headline results:** llama.cpp's expert cache was losing most of its time to
gpt-oss's expert biases running on the CPU; keeping them on the GPU makes it
24-45% faster ([patch](patches/), [details](docs/phase7-engine-patches.md)).
Inkling 2 Mini runs at 19.6 tokens/s on a 4 GB laptop GPU with its looped layers'
experts on the GPU ([details](docs/phase8-inkling-linuxpc.md)), and a second patch
stops the expert cache counting those looped layers three times: 13.1 → 21.1 tokens/s
with a 1.5 GB cache. The 15.7 GB IQ4 file runs memory-mapped on the laptop's 14 GiB of RAM
at 14.8 tokens/s once llama-server's in-RAM prompt cache is off (it was 4.8–9.3 and
falling with it on), and at 16.7 tokens/s with our own build, which leaves room for a
third looped layer on the GPU; it now runs as a service there ([details](docs/phase9-ram-tier.md)).
A third patch lets llama.cpp read Inkling's prompts on the GPU within 4 GB (its scheduler
kept every looped layer's GPU copy alive at once): prompt reading 44 → ~170 tokens/s, same
output ([details](docs/phase10-prompt-reading.md)).
With two context checkpoints, a conversation's later turns read only their new tokens
(31–35 s → 1.4–3.7 s a turn at ~5,000 tokens); the expert copies themselves can't go
faster on that laptop's PCIe 4.0 x8 link ([details](docs/phase11-copies-and-turns.md)).
Two more patches keep the checkpoint at the end of a coding agent's instructions and tools,
and read ahead the experts a prompt batch will copy; with the slot saved across restarts, a
new agent thread starts in ~1 s instead of ~100 s ([details](docs/phase12-generation.md)).

On code, the UD-IQ4_XS file is within ~0.0014 KL divergence of the original weights above
rounding noise; 8-bit last layers don't measurably help ([details](docs/phase13-how-close-is-q4.md)).

Two kernel memory settings and fewer checkpoints stopped the laptop paging experts while it
generates; llama.cpp's expert cache with misses on the CPU is 12% faster at short context but slower
for agent work at long context there ([details](docs/phase14-ram-headroom.md)).

Re-measured end to end, the service reads prompts at 146–156 tokens/s and generates at 15.5 tokens/s
with a short context and 13.6–13.9 at 34k ([details](docs/phase15-service-as-it-runs.md)). The expert
cache is slow at long context because the laptop has about 550 MiB too little RAM for it, and nothing in
software got that back ([details](docs/phase16-expert-cache-at-long-context.md)). A sixth patch makes one
of Inkling's looped-layer GPU kernels wait less on memory: 0.95 ms off each generated token (15.25 →
15.48 tokens/s), every logit bit-identical ([details](docs/phase17-looped-layer-kernels.md)). Current
llama.cpp master is slightly faster but cannot read prompts on a 4 GB card without two of our patches, so
the service stays on b12865 for now ([details](docs/phase18-master-on-the-laptop.md)); the patches are
rebased on master with PR texts, two of them duplicated by open upstream PRs ([docs/upstream/](docs/upstream/)).
The 4-bit file is as close to the original on English, French and German prose, Python and chat as on
C++: 0.0009–0.0019 KL divergence above rounding noise ([details](docs/phase19-accuracy-outside-code.md)).

Qwen4-35B-A3B at 2 bits fits the same laptop with unpatched llama.cpp and one layer of experts on the GPU:
28.4 tokens/s (23.5 at 34k), prompts read at about 400 tokens/s, and 10 of 12 small coding tasks passed with
its thinking on, in 30 minutes for the set; Inkling passed 9 and 8 of the same 12 in about 80 minutes
([details](docs/phase20-qwen4-on-the-laptop.md)). It is now a second service on the same port,
switched with one command; new threads start in 0.4 s, tool calls work, and the saved conversation survives
restarts and switches. It runs with 81,920 tokens of context so the editor can compact long threads by
itself, at the cost of slower prompt reading (~250 tokens/s)
([details](docs/phase21-qwen4-as-a-service.md)). Inkling is still what starts at boot.

Phase 22 tried [Magnitude](https://github.com/magnitudedev/magnitude), a separate engine built on the same
expert-tiering idea, on the same laptop and model files. On 4 GB it runs only at 16K of context, generates at
half our speed (14 vs 28.7 tokens/s on Qwen4, 5 vs 16.7 on Inkling), and can't take a second request after a
long prompt. Our services stay ([details](docs/phase22-magnitude.md)).

Phase 23 compared the stock Qwen4 file with an abliterated one (Huihui) and an "uncensored" LoRA (AtomicChat) at
two scales. Both edits turn out to be abliteration, a low-rank weight edit with no training. On ordinary and
car-security questions all four answered everything; the edits only changed the grey corners and the requests a
model should decline. Tool calls and code didn't separate them. A merged file runs at the stock speed, and the
run-time LoRA costs 42 to 44% ([details](docs/phase23-abliteration.md)).

Phase 24 wrote AVX-512 assembly for the three CPU kernels Qwen4's experts use: 1.6 to 2.9 times faster on a core, the
same bits out, and generation 14 to 21% faster with word for word the same answers, where the RAM becomes the limit.
Steps of several tokens also got cheap enough to draft from the conversation's own text: another 11% on short code
edits and 29% behind a 30,000-token thread. llama.cpp decodes partly wrong drafts of this model twice; a small patch
fixes that. The service runs all three: those edits went from 28.7 to 41.3 and from 24.6 to 37.6 tokens/s ([details](docs/phase24-assembly-kernels.md), [harness](tools/asm/)).

Phase 25 added kernels that take 2 to 8 tokens at once, for drafts and prompts: bit-identical, a drafted step 91 to 78
ms, code edits 4% faster. Reading prompts with the experts on the CPU turned out to beat copying them to the GPU, 216
against 137 tokens/s, and 243 with the new kernels; the
service does both since the same day ([details](docs/phase25-several-tokens-at-once.md)).

Phase 26 replaced the C code that unpacks the weights for llama.cpp's 16 x 16 tiles with the same decoders: 28 cycles a
block instead of 156, the same bytes, and prompts at 279 instead of 251 tokens/s. A third of the CPU time of a prompt
is cores waiting. In the service since 2026-12-17, where a 74,854-token thread is read in 4.7 minutes instead of 5.3 ([details](docs/phase26-unpacking-for-the-tiles.md)).

Phase 27 stops the server from writing a tool call when the request says `tool_choice` none, which Zed's compaction does
and which had cost 2 of 20 test summaries. The two failing seeds give a summary now, the other 18 replies stay the same
bytes. In the service since 2026-12-20 ([details](docs/phase27-no-tools.md)).

**What's left to do**, written as tasks another agent can pick up: [docs/next-work.md](docs/next-work.md).

**To repeat the Inkling setup** (packages, model checksums, build, every setting and why):
[docs/reproduce.md](docs/reproduce.md).

## Where things are

| What | Where |
|---|---|
| Plan, notes, results | this repo |
| llama.cpp source and builds | WSL `Ubuntu-24.04`, `/root/moe-engine/engine` (Windows: `\\wsl$\Ubuntu-24.04\root\moe-engine\engine`) |
| Model files | WSL `/root/moe-engine/models` |
| Our tools' build, traces | WSL `/root/moe-engine/build-tools`, `/root/moe-engine/traces/<run>` |
| `tools/` | `moe-trace` (expert tracer), `cost-bench` (PCIe and expert compute timing) and the WSL scripts that build and run them |
| `tools/asm/` | hand-written AVX-512 kernels and the harness that checks, times and swaps them into llama.cpp |
| `benchmarks/` | the coding prompt set and its builder |
| `analysis/` | Python that checks and analyses traces |
| `docs/` | plan, [baseline](docs/baseline.md), [Phase 3 traces](docs/phase3-traces.md), [Phase 4 simulation](docs/phase4-simulation.md), [Phase 5: upstream's MoE cache](docs/phase5-upstream-cache.md), [Phase 6: calibration and prefetch](docs/phase6-prefetch.md), [engine changes: bias patch and GPU lookup](docs/phase7-engine-patches.md), [draft upstream PR](docs/upstream-pr-moe-cache-bias.md), [Inkling 2 Mini on the Linux PC](docs/phase8-inkling-linuxpc.md), [Phase 9: RAM tier](docs/phase9-ram-tier.md), [Phase 10: prompt reading](docs/phase10-prompt-reading.md), [Phase 11: copies and conversations](docs/phase11-copies-and-turns.md), [Phase 12: generation and agents](docs/phase12-generation.md), [Phase 13: how close is Q4](docs/phase13-how-close-is-q4.md), [Phase 14: RAM headroom](docs/phase14-ram-headroom.md), [Phase 15: the service as it runs](docs/phase15-service-as-it-runs.md), [Phase 16: the expert cache at long context](docs/phase16-expert-cache-at-long-context.md), [Phase 17: looped-layer kernels](docs/phase17-looped-layer-kernels.md), [Phase 18: master on the laptop](docs/phase18-master-on-the-laptop.md), [Phase 19: accuracy outside code](docs/phase19-accuracy-outside-code.md), [Phase 20: Qwen4 on the laptop](docs/phase20-qwen4-on-the-laptop.md), [Phase 21: Qwen4 as a second service](docs/phase21-qwen4-as-a-service.md), [Phase 22: Magnitude](docs/phase22-magnitude.md), [Phase 23: abliteration](docs/phase23-abliteration.md), [Phase 24: assembly kernels](docs/phase24-assembly-kernels.md), [upstream PR texts](docs/upstream/) |
| `tools/linuxpc/` | scripts copied to and run on the target laptop (`~/moe-bench`): server runs, the bench client, VRAM probe, GGUF expert sizes, `moe-pin` (locks hot experts in RAM) and its profile, the native build script, the two systemd services and `llm-switch.sh` to switch between them |
| `patches/` | `git format-patch` exports of the llama.cpp branches: expert biases on the device, looped layers sharing cache slots, a GPU copy of a reused offloaded weight per split, the first-user-message checkpoint, weight read-ahead, the looped-layer kernel change (those six are in the build), and experimental ones that are not (GPU-side lookup, mmap advice, per-split read-ahead); `master-59b716523/` has the first five rebased on llama.cpp master |

The engine lives on WSL's own Linux disk because builds over `/mnt/c` are slow.

## Machines

- **Dev laptop:** RTX 3070 Ti Laptop GPU, 8 GB VRAM, Windows driver 610.62;
  32 GB RAM, of which WSL2 gets 24 GB plus 32 GB swap (`%UserProfile%\.wslconfig`).
- **Target laptop:** RTX A2000 Laptop GPU (4 GB), i7-11850H,
  14 GiB RAM, Pop!_OS 26.04 (see [phase8](docs/phase8-inkling-linuxpc.md)).

## Baseline engine

Upstream llama.cpp ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT), pinned at release
`b12865` (`a346a49f88`, 2026-11-30) on local branch `baseline`. It supports
GPT-OSS (`src/models/openai-moe.cpp`) and already has `--n-cpu-moe` to keep
expert weights in RAM.

### Build (done 2026-11-30)

Toolchain in Ubuntu-24.04: CUDA toolkit 13.3 (nvcc 13.3.73, from NVIDIA's
`wsl-ubuntu` apt repo; no Linux driver, WSL uses the Windows one), GCC 13.3,
CMake + Ninja. The build script is `/root/moe-engine/build.sh`:

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-cuda -j 8
```

`86` is the 3070 Ti's architecture only, which keeps the build to about
11 minutes; the Linux PC's GPU will need its own value. Programs land in
`build-cuda/bin` (`llama-server`, `llama-bench`, `llama-cli`, ...), and
`llama-server --list-devices` sees `CUDA0: RTX 3070 Ti Laptop GPU (8191 MiB)`.
CMake couldn't download llama-server's prebuilt web page for this release;
the server's API works without it.

From PowerShell, run WSL scripts by file
(`wsl.exe -d Ubuntu-24.04 -- bash /path/script.sh`): inline commands with
`$` or quotes get mangled between PowerShell and bash.
