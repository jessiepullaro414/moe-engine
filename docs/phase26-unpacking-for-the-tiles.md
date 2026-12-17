# Phase 26: unpacking for llama.cpp's tiles

2026-12-16 and 17, the 4 GB laptop and Qwen4-35B-A3B UD-Q2_K_XL as in [phase 25](phase25-several-tokens-at-once.md), prompts
read with the experts on the CPU. When 8 or more tokens of a batch share an expert, llama.cpp multiplies in tiles of
16 x 16 (`ggml-cpu/tiled`), after unpacking the weights to bytes. Our decoders now do that unpacking. A prompt is read at
279 tokens/s instead of 251, with the same text and the same probabilities. It isn't in the service yet.

## Two costs

- **The unpacking.** llama.cpp looks up the 3-bit formats four weights at a time and puts 32 together with AVX2.
- **A correction nobody reads.** For the 3-bit formats `tiled_repack_src0` then adds up all the bytes again. Only the
  AVX2 multiply uses the sum. On a CPU with VNNI another multiply is compiled in, and it never looks at it.

The kernels (`tools/asm/kernels/unpack.inc`) are the decoders of phase 25 with another ending: instead of multiplying,
they store the 256 weights + 128, the eight scales and the block's scale where the tile wants them. The patch `unpack`
offers every tile to them through a weak symbol, as before, and leaves out the correction where VNNI is compiled in.

One core, per block of 256 weights (`harness unpack`, tiles of 64 rows; 16 rows of two blocks are the same within 2
cycles):

| Cycles | llama.cpp's C | its correction | ours |
|---|---:|---:|---:|
| IQ3_XXS | 111 | 45 | 28 |
| IQ3_S | 138 | 45 | 35 |
| IQ4_XS | 36 | none | 14 |

## The same bytes

`harness check` compiles llama.cpp's own tile code from its tree (`ref_tiles.cpp`) and compares the whole tile, also the
parts neither side should write: 2.77 million synthetic blocks and 576,000 from the model, no tile differs. With a wrong
sign mask and a wrong scale put in on purpose, about 50,000 tiles of each type do.

## In the server

`multi-server.sh unpack profile`, 14,332 tokens of code in two prompts, batches of 256, each number a fresh start (the last before and ours under `perf`):

| | Tokens/s | Mean |
|---|---:|---:|
| Before (build `m5`, what the service runs) | 251.0, 252.9, 248.9 | 250.9 |
| New build, llama.cpp's unpacking, no correction | 249.8, 239.0 | 244.4 |
| New build, our unpacking | 267.1, 286.0, 283.2 | 278.8 |

The text and the probabilities of the next tokens are identical in all eight runs. Leaving out the correction alone
shows no gain here, although the profile had 4% for it; two runs that differ by 4% can't show that.

## What is left: waiting

Where the CPU time goes with the new kernels, 14 seconds in the middle of a 16,452-token prompt:

| | |
|---|---:|
| llama.cpp's CPU code, most of it the tiles' multiply | 33% |
| Threads spinning at a barrier (a `pause` loop in libgomp) | 32% |
| Our kernels and unpacking | 27% |
| Everything else | 8% |

The GPU is busy 28% of that time. CPU and GPU take turns, so most of the waiting is probably the eight threads while the
GPU computes; how much is uneven work between the threads wasn't separated.

## Not measured

- Longer prompts, edits and heat with this build. The output can't differ, the speed there can.
- Other CPUs with VNNI.
