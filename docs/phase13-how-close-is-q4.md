# Phase 13: how close is our 4-bit file to the original?

2026-12-03. The question: can a 4-bit Inkling 2 Mini file be made better for this laptop? The answer,
on coding text: the unsloth UD-IQ4_XS file we run is already within a hair of the original weights,
and the one targeted improvement we built didn't measurably help.

## What's in the files

The original release (`thinkingmachines/Inkling-2-Mini`) is mixed-precision: NVFP4 (4-bit) experts in
20 of the 24 layers, MXFP8 (8-bit) experts in layers 20–23, BF16 for everything else (attention, the
output head, embeddings). Tensor types, from gguf-py's reader:

| Part | Original | UD-Q8_K_XL | UD-IQ4_XS (ours) |
|---|---|---|---|
| Experts, layers 0–19 (10.68 GiB) | NVFP4 | NVFP4, byte-identical | NVFP4, byte-identical |
| Experts, layers 20–23 | MXFP8 | BF16 (holds the MXFP8 values exactly) | Q5_K/Q5_0 (20, 21), Q4_K/Q5_0 (22), IQ4_XS/IQ4_NL (23): 2.39 GiB |
| Attention weights | BF16 | BF16 | Q8_0 mostly; 19 tensors Q6_K, 1 Q5_K |
| Output head | BF16 | BF16 | Q6_K |
| Token embeddings | BF16 | BF16 | Q8_0 |
| Looped-layer control weights | BF16 | BF16 | F32 (exact) |

So UD-Q8_K_XL (22.87 GB, SHA-256 `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68`)
is the original weights, and our file differs from it only in layers 20–23's experts and the dense
weights. unsloth's README measures UD-IQ4_XS at a mean KLD of 0.0109 and 97.7% same top token against
UD-Q8_K_XL (UD-Q4_K_XL: 0.0107, 98.0%), on their own text.

## A candidate: layers 20–23 back at 8 bits

[`tools/linuxpc/gguf_swap_tensors.py`](../tools/linuxpc/gguf_swap_tensors.py) writes UD-IQ4_XS with
chosen tensors taken from UD-Q8_K_XL, here converted from BF16 to Q8_0 as they're written (gguf-py's
quantizer; nothing else is re-quantized). Layers 20–23's 8 expert tensors: +1.64 GiB, a 17.50 GB file,
built in 109 s. (Taken as BF16 they would add 5.20 GiB, a file the 14 GiB laptop can't cache.)

## Accuracy on code

[`tools/linuxpc/kld-variants.sh`](../tools/linuxpc/kld-variants.sh): llama-perplexity, 8 chunks × 1,024
tokens of C++ and Python (`llama-context.cpp`, `convert_hf_to_gguf.py`), the second half of each chunk
scored, KL divergence of next-token distributions against UD-Q8_K_XL. All on the CPU (`-ngl 0`; the
reference's BF16 weights don't fit on the 4 GB card), same batches, so the files are the only
difference. The control is the reference itself at `-ub 256` instead of 512: rounding noise.

| Against the original weights | Mean KLD | 99.9th pct KLD | Same top token | Perplexity |
|---|---:|---:|---:|---:|
| Reference (UD-Q8_K_XL) | | | | 1.7912 |
| Control: reference at another batch size | 0.002456 ± 0.000140 | 0.105 | 98.73 ± 0.18% | 1.7917 |
| **UD-IQ4_XS (ours)** | **0.003877 ± 0.000250** | 0.144 | **98.63 ± 0.18%** | 1.7949 |
| IQ4_XS + layers 20–23 at Q8_0 | 0.003552 ± 0.000243 | 0.138 | 98.46 ± 0.19% | 1.7937 |

- Our file adds ~0.0014 of KL divergence over rounding noise, and its top-token agreement is within
  the control's error bars. On coding text it is very nearly the original model. (Our 0.0039 against
  unsloth's 0.0109 is a different text and setup; we didn't try to reproduce theirs.)
- 8-bit layers 20–23 move KLD by 0.0003, about one standard error, and top-token agreement the other
  way, also within noise. Not measurably better, for 1.64 GiB more and an estimated ~3 ms a token
  (~125 MB more expert reads; not measured). Not adopted; the service keeps UD-IQ4_XS.

What's left: the 20 NVFP4 layers are the original weights, so a smaller file means going below the
model's own 4 bits, which costs accuracy; a more accurate one has nothing measurable to gain on code.

Not measured: other kinds of text (unsloth's 0.0109 suggests the gap is bigger elsewhere), longer
contexts, the dense weights back at BF16 (they'd need ~1 GB more VRAM than the card has).
