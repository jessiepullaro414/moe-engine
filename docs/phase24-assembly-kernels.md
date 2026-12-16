# Phase 24: assembly kernels for Qwen4's experts, and what they make possible

2026-12-16, the 4 GB laptop (i7-11850H, two channels of DDR4-3200, RTX A2000), Qwen4-35B-A3B UD-Q2_K_XL as the
service runs it: 81,920 tokens of context, `-ub 256`, every expert in host RAM. The question came from
[mlx-asm](https://github.com/lintware/mlx-asm), an engine written in assembly and Metal: is there anything in
that approach for this machine? Yes, in two steps. Hand-written AVX-512 kernels for the three formats its
experts use make generation 10 to 20% faster with the same answers. And they make checking several tokens at
once cheap enough to draft from text already in the conversation. A first test with greedy answers had drafting
double the speed of code edits; with the model's own sampling and edits made through tool calls it adds 1 to 9% on
short edits, and more when long stretches are copied. The service runs both since the same day, with 8-token drafts
([below](#in-the-service)).

## Where the CPU's time went

`perf` on the running service while it generated (28.8 t/s, 34.7 ms a token): 41% of the process's cycles were in
three functions, and most of the rest was threads spinning while the GPU worked. Only 1% of cycles were stalled
on an L3 miss. Inkling's CPU work is limited by the RAM ([phase 12](phase12-generation.md)); Qwen4's was not, it
was limited by arithmetic.

| Function | Share of cycles | Used for |
|---|---:|---|
| `ggml_vec_dot_iq3_xxs_q8_K` | 27.3% | `ffn_gate_exps`, `ffn_up_exps`, 40 layers |
| `ggml_vec_dot_iq3_s_q8_K` | 9.6% | `ffn_down_exps`, 24 layers |
| `ggml_vec_dot_iq4_xs_q8_K` | 4.6% | `ffn_down_exps`, 16 layers |

llama.cpp has only AVX2 code for these. The 3-bit formats store an index into a table of four-weight groups, and
the AVX2 code fetches those groups from memory one at a time.

## The kernels

[`tools/asm/kernels/`](../tools/asm/kernels/), about 400 lines, written from scratch (mlx-asm has no licence and
no kernels for these formats). What is different from the AVX2 code:

- The whole table sits in registers (two weights packed in a byte), and `vpermi2b` looks up all 64 indexes of a
  block at once.
- `vgf2p8affineqb` turns the packed nibbles into weights in one instruction each.
- `vpdpbusd` and `vpdpwssd` do the products, the sums and the block scales.
- The final lanes are folded so that the floats are added in the same order as in the AVX2 code, so the result
  is the same to the last bit.

One core, per block of 256 weights, medians of 9 (`harness bench`, data in L1; L2 is within 3%):

| Format | llama.cpp, cycles | Ours, cycles | | With gathers instead of `vpermi2b` |
|---|---:|---:|---:|---:|
| IQ3_XXS | 106.1 | 36.6 | 2.9x | 65.1 |
| IQ3_S | 118.0 | 44.9 | 2.6x | |
| IQ4_XS | 42.9 | 27.2 | 1.6x | |

`harness check`: 0 of 926,528 rows differ from llama.cpp's functions, 240,000 of them real rows of the model.

## The limit is now the RAM

`harness token` replays the expert products of generated tokens from the model file (415 MB a token), split over
threads as ggml does. Medians of 5 runs of 40 tokens:

| Threads | llama.cpp | Ours | |
|---:|---:|---:|---:|
| 1 | 90.8 ms | 41.8 ms | 2.17x |
| 2 | 46.3 ms | 22.2 ms | 2.08x |
| 4 | 25.8 ms | 13.6 ms | 1.90x |
| 6 | 19.1 ms | 11.0 ms | 1.74x |
| 8 | 14.9 ms (27.9 GB/s) | 10.1 ms (41.0 GB/s) | 1.47x |

41 GB/s is what this RAM gives ([phase 14](phase14-ram-headroom.md)). Faster kernels cannot improve this further.

## In the real server

The service's own build with nothing recompiled: its function table refers to the kernels by name, so a library
loaded with `LD_PRELOAD` replaces them. 7 coding prompts of 512 tokens, the second pass (`ab-server.sh`):

| Run, in order | Kernels | Generation | Read from the NVMe in that pass |
|---|---|---:|---:|
| 1 | llama.cpp | 28.5 t/s | 644 MB |
| 2 | ours | 31.7 t/s | 407 MB |
| 3 | ours | 34.4 t/s | 64 MB |
| 4 | llama.cpp | 28.9 t/s | 73 MB |

All 7 answers were identical in all four runs. The gain is 11% between the runs that read more from the SSD and
19% between those that read little. With two runs a side, 10 to 20% is as precise as this gets.

## What the GPU does meanwhile

Nsight Systems, 258 tokens (`gpu-kernels.sh`): 16 ms of kernels a token, in about 2,270 launches. About 12 ms of
that is matrix-vector products over the dense weights, which by arithmetic (about 1.9 GB a token at 192 GB/s) is
close to the card's memory speed. The other ~2,000 launches add up to under 4 ms. mlx-asm gains a lot from merging
such small steps on a Mac; here it could save perhaps 1 to 2 ms a token. Not done.

## What a step of several tokens costs

mlx-asm keeps a table of what checking 1 to 16 tokens costs and drafts only when that pays. The same table for this
laptop (`batch-curve.sh`: real code read T tokens at a time, so neighbours share experts; best of two warm passes):

| Tokens in the step | llama.cpp's kernels | Ours |
|---:|---:|---:|
| 1 | 31.1 ms | 25.4 ms |
| 2 | 49.1 ms | 34.9 ms |
| 3 | 65.9 ms | 44.4 ms |
| 4 | 82.3 ms | 50.7 ms |
| 6 | 114.3 ms | 69.0 ms |
| 8 | 140.7 ms | 86.3 ms |

Another token in a step costs about 9 ms with our kernels and 16 without. An expert that two tokens share is
read from RAM once, so the second token costs mostly arithmetic.

## Drafting from the conversation

`--spec-type ngram-simple` looks for the last few tokens earlier in the conversation and proposes what followed
them. It needs no draft model and took no measurable VRAM. Its default draft of 48 tokens is wrong for this
setup: llama.cpp sends batches of 32 or more down the route that copies experts to the GPU. Lookups of 8 tokens,
drafts of 8, 16 and 24, greedy, one run each (`draft-test.sh`), t/s:

| Task | No drafts, our kernels (two runs) | 8 | 16 | 24 | 16, llama.cpp's kernels |
|---|---:|---:|---:|---:|---:|
| Rename a variable in a function, no thinking | 33.5, 32.2 | 43.2 | 58.5 | 61.4 | 37.7 |
| Add comments to a function, no thinking | 33.9, 33.2 | 57.5 | 68.7 | 71.2 | 44.3 |
| The rename, with thinking | 34.0, 33.5 | 45.7 | 46.6 | 51.2 | 32.3 |
| Explain hash tables, with thinking | 33.4, 31.3 | 31.7 | 33.2 | 31.7 | 24.9 |

At 24, 85 to 89% of the drafted tokens were accepted in the two edits without thinking and 74% in the one with it.
In the question it drafted once. The edits without thinking came out identical to the undrafted ones. The other two
changed wording partway ("variable occurrences" became "occurrences of the variable"), with llama.cpp's kernels
exactly as with ours: a step of several tokens rounds differently from single ones, as with any batch.

On Inkling, drafting was slower everywhere ([phase 12](phase12-generation.md)), with 48-token drafts and kernels
that were at the RAM's limit.

## Drafting as an agent uses it

The table above flatters drafting: greedy, one run, and the whole answer is a copy. `service_check.py` edits the way
an editor's agent does: `edit_file` tool calls, the GGUF's own sampling, thinking on. It applies each edit and
compares the file with the right one. Two edits with 8 seeds each, our kernels in every row (`draft-lengths.sh`):

| Drafts (lookup of 8) | Rename | Add comments | Accepted | Right |
|---|---:|---:|---:|---:|
| none (two runs) | 33.9, 33.9 t/s | 34.1, 34.0 t/s | | 16/16, 16/16 |
| 8 tokens | 34.3 | 37.3 | 68% | 16/16 |
| 16 tokens, lookup of 16 | 34.2 | 35.4 | 54% | 16/16 |
| 24 tokens | 34.0 | 35.3 | 42% | 15/16 |

Thinking is most of the output and gives little to copy, and a draft that fails costs up to 9 ms a token. 8 was the
best setting and 24 no better than none on the rename. The one wrong edit is a run of 14,413 tokens that lost its way;
one case doesn't show that the draft length caused it. The lookup length is also the shortest draft: with drafts of 4,
or lookups of 16 and drafts of 8, nothing was ever drafted.

## In the service

`tools/linuxpc/llama-qwen4.service` loads the library and drafts 8 tokens. `service_check.py` on the service before
the change, with the kernels alone (a server of its own, same settings), and on the changed service; 3 seeds short
and 2 at 30,000 tokens:

| | Before | Kernels | Kernels and 8-token drafts |
|---|---:|---:|---:|
| Rename, short thread | 28.6 t/s | 33.9 | 35.6 |
| Comments, short thread | 29.2 | 34.2 | 37.0 |
| Rename behind 30,000 tokens | 24.5 | 27.9 | 42.0 (34.5 and 45.1) |
| Comments behind 30,000 tokens | 24.8 | 28.0 | 33.0 |
| A question | 27.3 | 33.6 | 33.3 |
| Edits that came out right | 9 of 10 | 9 of 10 | 10 of 10 |

Before and with the kernels alone, every run wrote the same number of tokens and the same edit failed (the model
answered without calling the tool). With drafts the sampled text differs, so those runs are other answers, not only
faster ones; the 45.1 is a run that wrote three times as much, most of it copied. Compacting a 53,000-token thread
passed before and after (21.5 and 23.8 t/s; reading the prompt stays at 132 t/s). Peak VRAM went from 3,621 to
3,647 MiB, which leaves 124 MiB free.

One check, two file reads and then 37 x 1024 x 1024, fails now and then: the model writes 39,845,888. That is the
model and not this change: 9 of 20 runs without drafting and 7 of 20 with 24-token drafts.

To undo it, take `/usr/bin/env LD_PRELOAD=...` and the `--spec` line out of the unit and restart the service.

## Not measured

- More than two runs a side of the server comparison, and more than 3 seeds of the service before the change.
- A real editor session; the edits above are scripted.
- Lookups shorter than 8, or a controller that stops drafting when drafts fail.
- Qwen4's own next-token predictor with the new kernels. Phase 21 got 39% of its drafts accepted before it ran out
  of VRAM; by the step table above that is about break-even.
- Inkling's format (NVFP4) has no kernel here. Its CPU work is already at the RAM's limit.

## To repeat

```bash
cd ~/moe-bench/asm && make LLAMA=~/src-master/m3
MODEL=$(ls ~/models/qwen4-35b-a3b/*00001*.gguf) build/harness check
build/harness bench && build/harness token ~/models/qwen4-35b-a3b/*00001*.gguf
bash ab-server.sh; bash batch-curve.sh; bash gpu-kernels.sh; bash draft-test.sh   # each stops the service and restarts it
bash draft-lengths.sh
python3 service_check.py 8080 ~/src/llama.cpp/ggml/src/ggml-backend.cpp long-source.cpp out.json   # the running service
```
