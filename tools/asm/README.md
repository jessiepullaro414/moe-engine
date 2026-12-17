# Assembly kernels and the harness that runs them

Hand-written x86-64 (AVX-512 VBMI, VNNI, GFNI) versions of the CPU kernels that Qwen4's experts spend their time
in, and a harness that checks them, times them and runs them inside an unmodified llama.cpp. Results and
background: [phase 24](../../docs/phase24-assembly-kernels.md), and [phase 25](../../docs/phase25-several-tokens-at-once.md)
for the kernels that take 2 to 8 tokens at once,
and [phase 26](../../docs/phase26-unpacking-for-the-tiles.md) for those that unpack weights for llama.cpp's own 16 x 16 tiles.

```bash
make LLAMA=~/src-master/m3                 # a llama.cpp tree with its build in build/bin
build/harness list
MODEL=model.gguf build/harness check       # bit for bit against the engine's kernels; exit 1 if any row differs
build/harness bench                        # one core: cycles, instructions and port uops per 256-weight block
build/harness multi                        # one core: a row against 1 to 8 tokens
build/harness unpack                       # one core: a block into a tile, llama.cpp's C against ours
build/harness token model.gguf             # the expert products of generated tokens, all threads, from the file
bash ab-server.sh                          # the real server with and without our kernels
bash batch-curve.sh                        # what a step of 1 to 8 tokens costs
bash draft-test.sh                         # drafting from the conversation's own text, greedy
bash draft-lengths.sh                      # draft lengths on edits made through tool calls, 8 seeds
bash ab-edits.sh                           # engine, kernels, drafts, drafts with the rollback patch; 2.5 hours
bash multi-server.sh                       # prompts and steps with the several-token kernels (build m5)
BIN=~/src-master/m6/build/bin bash multi-server.sh unpack profile     # prompts with the tiles unpacked by C and by ours
bash kld-route.sh                          # do prompts computed on the CPU give the same predictions
bash rollback-check.sh                     # do undone drafts leave anything in the model's state
bash gpu-kernels.sh                        # GPU time per kernel, with Nsight Systems
LD_PRELOAD=$PWD/build/libasmkernels.so ASM_KERNELS=iq3_xxs:vbmi llama-server ...     # only some of them
```

The scripts stop the LLM service and start it again when they end. `service_check.py` runs the same edits against
a server that is already up, and is what we ran on the service before and after the change.

## Adding a kernel

Put a `.S` file in `kernels/` with a line `KERNEL type, variant` (Intel syntax, ggml's `vec_dot` arguments, see
`common.inc`). The Makefile finds it; `check` and `bench` then include it next to the engine's. A new tensor type
also needs its block size and symbol in `TYPES` (`harness.h`) and a `WRAP` line in `preload.c`.

The kernels for several tokens (`vm_<type>__2` to `__8`, `multi.inc`) have their own arguments and are listed in
`MULTIS` (`harness.h`). llama.cpp calls them only with the patch `tiles` (`build-master.sh`); `ASM_MULTI=0` turns them
off, and so does setting `ASM_KERNELS`.

The unpacking kernels (`vu_<type>`, `unpack.inc`) are listed in `UNPACKS` and are called with the patch `unpack`;
`ASM_UNPACK=0` turns them off. Their reference is llama.cpp's own code, compiled from the tree by `ref_tiles.cpp`.

A variant called `vbmi` is the one `token` and `preload.c` use by default.

## What the checks cover

`check` compares the result's 32 bits with the engine's own function, loaded from its `libggml-cpu.so`: every
value of every byte of a block, 200,000 random rows of 256 to 2,048 weights that end at an unmapped page (so a
read past the end crashes), activations at both extremes, and 2,000 rows of every matching tensor in `MODEL`.

The tiles are compared whole, all 98 KB, so that a byte written where llama.cpp writes none also counts.

`token` draws 8 experts a layer out of 64, so that the experts stay in the page cache but not in the CPU's. It
splits rows over threads as ggml does and leaves out quantizing the activations.
