# First baseline: gpt-oss-20b on the dev laptop

2026-11-30. The dev laptop: RTX 3070 Ti Laptop GPU (8 GB, Windows driver
610.62), WSL Ubuntu-24.04 with 24 GB RAM. llama.cpp `b12865` (`a346a49f8`),
CUDA 13.3, built for sm_86. Plugged in; power mode and temperatures not
recorded.

Model: `gpt-oss-20b-MXFP4.gguf` from ggml-org on Hugging Face (Apache-2.0),
12,109,566,624 bytes, SHA-256 `27cd6c43…ae35901` (checked). llama.cpp reads it
as 11.27 GiB, 20.91 B parameters. Downloaded in 1124 s. It lives at
`/root/moe-engine/models/` in WSL.

## Smoke test

`llama-completion -ngl 99 -ncmoe 24 -no-cnv --jinja -n 120 --temp 0`, prompt
"Write a C function that returns the larger of two ints." Every layer's experts
in RAM, everything else on the GPU. It loaded in 1.5 s and wrote coherent text
(raw completion, no chat template, so it continued the prompt as a task
description rather than answering it). 19.6 tokens/s generating, 23.9 tokens/s
on the 12-token prompt (too short to mean anything).

## `--n-cpu-moe` sweep

`llama-bench -ngl 99 -ncmoe N -p 512 -n 128 -r 3 -fa on`. N = how many layers
keep their experts in RAM (the first N of 24); the rest of the model is on the
GPU. Mean ± standard deviation of 3 runs.

| Experts in RAM (layers) | Experts on GPU (layers) | Prompt, 512 tokens (t/s) | Generation, 128 tokens (t/s) |
|---:|---:|---:|---:|
| 24 | 0 | 610 ± 30 | 16.2 ± 1.3 |
| 18 | 6 | 697 ± 15 | 20.1 ± 2.6 |
| 14 | 10 | 817 ± 12 | 24.3 ± 1.9 |
| 12 | 12 | 881 ± 20 | 27.9 ± 1.7 |
| 10 | 14 | 978 ± 28 | **33.6 ± 1.4** |

Peak GPU memory during the sweep: 7,557 MiB of 8,192, whole GPU, Windows
desktop included. So 10 is about as low as N goes here; 8 was not tried.

## What it says so far

- Each 2 layers of experts moved to the GPU buys about 2-3 tokens/s of
  generation. The best static split is 33.6 t/s, about 2x all-experts-in-RAM.
- This is the number to beat: `--n-cpu-moe 10`, 33.6 t/s generating,
  ~980 t/s on prompts. An adaptive cache has to beat a static layer split that
  already uses all the VRAM.
- The cache's whole argument is that the same VRAM holds *hot experts from
  every layer* instead of *all experts from 14 layers*. Whether that wins
  depends on how skewed expert use is, which is what Phase 3 traces measure.

## Not measured yet

- Ollama on the same file and prompts (Ollama isn't installed on this laptop).
- Time to first token, peak RAM, disk reads, PCIe traffic, GPU utilisation,
  cold vs warm page cache, longer contexts.
- Thermals and power mode; repeat runs on another day.
