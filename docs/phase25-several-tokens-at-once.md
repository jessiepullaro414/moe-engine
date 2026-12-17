# Phase 25: kernels that take several tokens at once

2026-12-16, the 4 GB laptop and Qwen4-35B-A3B UD-Q2_K_XL as in [phase 24](phase24-assembly-kernels.md), whose kernels
brought single-token steps to the limit of the RAM. What was left is steps of several tokens: drafts and prompts. New
assembly kernels decode a block of weights once and multiply it with 2 to 8 tokens. A step with an 8-token draft goes
from 91 to 78 ms, code edits get 4% faster with the same text to the letter. The larger gain was already there:
reading prompts with the experts on the CPU (`--no-op-offload`) instead of copying them to the GPU goes at 216
tokens/s against 137, and at 243 with the new kernels. The service runs both since the
same day ([below](#in-the-service)).

## Why

Generating one token, an expert's weights are used once, and 8 threads already read them as fast as the RAM delivers.
In a step of several tokens an expert that two of them picked is read once and used twice, so arithmetic counts again,
and a good part of it was decoding the same block again for every token.

How many tokens share an expert, by share of the products (real code, `multi-server.sh hist`; llama.cpp hands over at
most 16 at a time):

| Tokens in the step | alone | 2 to 7 | 8 or more |
|---:|---:|---:|---:|
| 4 | 36% | 64% | |
| 9 (one token and a draft of 8) | 23% | 61% | 16% |
| 64 | 6% | 27% | 67% |
| 256 | 2% | 12% | 87% |

llama.cpp has a path of its own for 8 and more tokens an expert (`ggml-cpu/tiled`, 16 x 16 tiles). Below 8 it goes one
token at a time. That gap is what the new kernels fill.

## The kernels

[`tools/asm/kernels/multi.inc`](../tools/asm/kernels/multi.inc) and the second half of the three `.S` files. The decoding
is phase 24's. Then each token costs 4 sign flips, 4 `vpdpbusd` and, for the 3-bit formats, 2 `vpdpwssd` instead of
4: the four-way sums fit in 16 bits, so those of two quarters of the block share a register and are scaled and added by
one instruction. Two tokens' sums share a register for the conversion to floats.

One core, 16 rows of 2,048 weights in L1, cycles per 256-weight block and token (`harness multi`, medians of 9):

| Tokens | 1 (phase 24) | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | 36.5 | 22.2 | 18.0 | 15.7 | 13.3 | 12.0 |
| IQ3_S | 44.9 | 25.4 | 20.1 | 17.5 | 14.5 | 13.0 |
| IQ4_XS | 27.1 | 17.7 | 15.7 | 14.4 | 13.0 | 12.1 |

`harness check` compares every output with llama.cpp's function for that token alone, bit for bit: 0 of 7,560,000
differ, 1,260,000 of them on real rows of the model. With one scale deliberately taken from the wrong place it
reports 2 million.

ggml has no call for several tokens in `MUL_MAT_ID`, so this needs a
[patch](../patches/master-59b716523/0001-ggml-cpu-let-a-preloaded-kernel-multiply-several-tok.patch) of 33 lines: a weak
symbol that is offered each tile of 16 rows. Without our library it is NULL and nothing changes.

## In the server

`multi-server.sh`, build `m5` (`build-master.sh m5 copies anchor readahead rollback tiles`), order A B B A:

| Step of | One token at a time | 2 to 8 at once | |
|---:|---:|---:|---:|
| 2 tokens | 34.2, 34.9 ms | 33.1, 33.3 ms | -4% |
| 4 | 52.6, 52.2 | 46.1, 46.3 | -12% |
| 6 | 69.0, 69.0 | 57.3, 57.1 | -17% |
| 9 | 91.4, 91.0 | 77.8, 78.3 | -14% |

Prompt reading, 14,332 tokens in two prompts, 256-token batches, 81,920 tokens of context, after a warm-up read:

| Experts | t/s, two runs |
|---|---:|
| Copied to the GPU, as the service does | 139.4, 135.6 |
| On the CPU, our one-token kernels below 8 | 214.1, 218.5 |
| On the CPU, the new kernels below 8 | **245.9, 240.4** |
| On the CPU, the new kernels for any number | 242.6, 232.4 |

- The two middle rows gave the same 48 tokens after each prompt with the same probabilities, to the last digit printed.
- From 8 tokens up llama.cpp's tiles are as good as our kernels, so they stay.
- In a first test, one run each and only the second of two prompts: 233 t/s with our one-token kernels, 183 with llama.cpp's, 162
  and 145 over the GPU. So the CPU route pays without any of our code.
- Batches of 512 read faster still (256 against 233 t/s, same test) and take 124 MiB more VRAM, which the service
  doesn't have to spare. 16 threads were slower than 8 (200).

Phase 10 moved Inkling's prompts to the GPU because its CPU route read 44 t/s. Nobody had asked the question again for Qwen4.

## Edits

`ab-edits.sh`, 24 edits and 2 questions for each setup, in the order A B C C B A:

| | As the service (phase 24) | New kernels | New kernels, prompts on the CPU |
|---|---:|---:|---:|
| Edits, short thread | 41.5 t/s | 43.3 | 42.8 |
| Edits behind 30,000 tokens | 37.4 | 38.8 | 38.2 |
| A question | 32.9 | 33.0 | 32.9 |
| First edit in the long thread, waiting and reading | 208, 209 s | 207, 208 s | **119, 118 s** |
| Edits that came out right | 24 of 24 | 24 of 24 | 24 of 24 |
| Peak VRAM | 3,631 MiB | 3,631 | 3,623 |

The new kernels wrote the same text in all 26 runs and were faster in all 24 edits, by 1.9 to 5.9% (median 4.3%). In the
third column the prompt is rounded differently, so the sampled texts are other texts and its first two rows can't be compared
run by run; it generates with the same kernels as the second.

## Does the CPU route change the predictions?

The same products, rounded by other hardware. `kld-route.sh` measures the KL divergence on 8 x 1,024 tokens of code
against the way generated tokens are computed (CPU, one at a time, llama.cpp's kernels):

| | Mean | Median | 99% | Same first choice |
|---|---:|---:|---:|---:|
| Control: only the batch size differs | 2.98e-3 | 5.5e-5 | 5.5e-2 | 99.1% |
| Experts copied to the GPU | 3.21e-3 | 5.7e-5 | 5.9e-2 | 99.1% |
| On the CPU with the new kernels | 3.00e-3 | 5.7e-5 | 5.5e-2 | 99.0% |

Both are at the level of the control.

## In the service

Build `m5`, the new library and `--no-op-offload`, checked on the running service:

| | Before | After |
|---|---:|---:|
| A thread of about 74,000 tokens, read from nothing | 134 tokens/s | 235 tokens/s |
| The same, until the first word | 9.2 min | 5.3 min |
| Peak VRAM | 3,631 MiB | 3,623 MiB |

The two threads are different texts of 74,031 and 74,854 tokens. All 8 edits through tool calls came out right (40 to 45
tokens/s in a short thread, 36 to 41 behind 30,000 tokens). After a restart the thread was restored and 4 tokens were read
anew. Writing a summary behind 76,000 tokens, where nothing can be drafted, runs at 16 to 20 tokens/s, with the old
setup at 17 to 21 (two starts of each, the first run after a start is the slow one). A slot saved by `m4` loads in
`m5` and the other way round.

Reading a prompt takes the processor about 55 to 59 W, with the package at 86 to 88 C on average and peaks of 99 to 100 C,
which is its limit. Generating is no cooler: 57 W and 91 C in the same log. The clock stayed at 3.4 to 3.5 GHz.

## Not measured

- Noise, and the old setup's heat and power in the same way.
- Draft lengths again. With cheaper steps a longer draft may pay now.
- Inkling: its format has no kernel here.

## Next

llama.cpp's tiles unpack the 3-bit formats with plain C. In a profile of the CPU route, while it read a prompt, that
unpacking and repacking took about 18% of the cycles. The decoder of these kernels could do it:
[phase 26](phase26-unpacking-for-the-tiles.md).
