# Phase 26: unpacking for llama.cpp's tiles

2026-12-16 and 17, the 4 GB laptop and Qwen4-35B-A3B UD-Q2_K_XL as in [phase 25](phase25-several-tokens-at-once.md), prompts
read with the experts on the CPU. When 8 or more tokens of a batch share an expert, llama.cpp multiplies in tiles of
16 x 16 (`ggml-cpu/tiled`), after unpacking the weights to bytes. Our decoders now do that unpacking. A prompt is read at
279 tokens/s instead of 251, with the same text and the same probabilities. The service runs it since 2026-12-17.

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
| Before (build `m5`) | 251.0, 252.9, 248.9 | 250.9 |
| New build, llama.cpp's unpacking, no correction | 249.8, 239.0 | 244.4 |
| New build, our unpacking | 267.1, 286.0, 283.2 | 278.8 |

The text and the probabilities of the next tokens are identical in all eight runs. Leaving out the correction alone
shows no gain here, although the profile had 4% for it; two runs that differ by 4% can't show that.

## In the service

Build `m6` and the new library, the same flags, checked on the running service:

| | `m5` | `m6` |
|---|---:|---:|
| A thread of 74,854 tokens, read from nothing | 235, 235, 227 tokens/s | 266, 264 tokens/s |
| The same, until the first word | 5.3 min | 4.7 min |
| Code edits through tool calls that came out right | 8 of 8 | 8 of 8 |
| Their speed, short thread / behind 30,000 tokens | 40 to 45 / 36 to 41 tokens/s | 40 to 45 / 36 to 41 tokens/s |
| Peak VRAM | 3,623 MiB | 3,623 MiB |
| Package while reading the thread, mean / peak | 87 / 99 C | 86 / 100 C |

A slot saved by `m5` loads in `m6`, and after a restart 4 tokens of the thread were read anew.

The thread was also read by both builds with the same seed and the slot saved after the reply: the two files, 1.36 GB each,
are the same bytes. So are the replies of ten seeds.

## A summary that is a tool call

One of the three summaries in that check was no summary: the model wrote two tool calls out as text. Zed's compaction
request sends the tools along with `tool_choice` none, and an editor would keep that text as the summary.
`compaction_check.py` had passed it, because it only asked for some text. It fails such a reply now, and takes a seed.

It isn't the build. Two of twenty seeds do it, and with those two `m5` gives the same reply word for word, with the older
library and with none at all (llama.cpp's own C). Over all 26 different replies to this thread it was 3. The test
thread asks for a bug that isn't in its files, which may tempt the model to keep searching; a real thread may do it less.
[Phase 27](phase27-no-tools.md) has a fix.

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

- How often a compaction in the editor ends in a tool call.
- Other CPUs with VNNI.
