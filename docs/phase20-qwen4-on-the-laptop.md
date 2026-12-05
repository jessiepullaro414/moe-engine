# Phase 20: Qwen4-35B-A3B at 2 bits next to Inkling at 4

2026-12-04, the 4 GB laptop. Qwen4-35B-A3B came out today and llama.cpp could load it the day before. The
question was whether it is worth running there instead of, or beside, Inkling 2 Mini. We downloaded the one
quantization that can fit, ran it with the service's settings, and gave both models the same 12 small coding
tasks with tests. Short answer: it is about twice as fast at everything, and on those tasks the 2-bit file
did TBD-VERDICT. The service was not changed; it still runs Inkling.

## What the file is

`unsloth/Qwen4-35B-A3B-GGUF`, UD-Q2_K_XL, two files ([`get-qwen4.sh`](../tools/linuxpc/get-qwen4.sh)
fetches them and checks the SHA-256s). From the GGUF headers
([`gguf_tensors.py`](../tools/linuxpc/gguf_tensors.py)), measured:

| | |
|---|---|
| File 1, the model | 16.16 GB, 911 tensors, 15.04 GiB of data |
| of which experts (`ffn_{gate,up,down}_exps`, 256 per layer) | 12.78 GiB in 41 layers, 319 MiB a layer |
| of which everything else | 2.26 GiB |
| File 2, the n-gram table (`per_layer_token_embd`, 128 x 160,003,584) | 11.52 GB, one tensor |
| Layers | 41 blocks: 30 recurrent, 11 with attention; the last block is the next-token predictor for speculative decoding and does not run otherwise |
| Experts used per token | 8 of 256, plus one shared expert that sits with the dense weights |

Unsloth's own table puts the 3-bit files at 17 to 19 GB of RAM plus VRAM and the 4-bit ones at 21 to 25, so
on 14 GiB of RAM and 4 GB of VRAM the 2-bit file is the only candidate. Its experts are 12.78 GiB; Inkling's
4-bit experts are 12.8 GiB with one looped layer on the GPU. So it lands in the same place in RAM that
Inkling does, by coincidence, and the same tricks apply.

The n-gram table is never loaded: llama.cpp reads the rows it needs from the SSD (`--lazy-mode on`). That
costs a few tens of MB of reads per answer and no RAM that the page cache cannot take back.

## How it was run

llama.cpp master `59b716523` with no patches, the `plain` build that
[phase 18](phase18-master-on-the-laptop.md) left on the laptop (`build-master.sh plain`); Qwen4 support was
merged four commits before it. [`bench-qwen4.sh`](../tools/linuxpc/bench-qwen4.sh) starts the server:

```
llama-server -m Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf -ngl 99 -fa on -np 1 \
  --load-mode mmap --lazy-mode on -ot 'per_layer_token_embd=CPU' \
  -c 40960 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
  -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0' -cmoe
```

The second file is found by its name. The experts stay in host memory (`-cmoe`) except one layer's, which
goes to the GPU to take 319 MiB off the RAM; the entry has to come before `-cmoe`. The rest is the Inkling
service's own line. The service was stopped for the runs.

## Finding the placement

Seven coding prompts, 512 tokens each, twice; the second pass is the number
(`benchmarks/bench-prompts.jsonl`, as in every phase). All measured.

| Context, experts on the GPU | Generation, t/s | Read from the NVMe in the second pass | Peak VRAM |
|---|---:|---:|---:|
| 8,192, none | 24.2 (first pass 25.9) | 2,851 MB | 2,667 MiB |
| 8,192, layers 0 to 2 | 28.6 | 455 MB | 3,603 MiB |
| 40,960 with 8-bit KV, layers 0 and 1 | dies on the first request: a cuBLAS error with the card full (3,769 MiB) | | |
| 40,960 with 8-bit KV, none (one pass of 256 tokens, prompts read) | 26.7 in that first pass | | 3,253 MiB |
| **40,960 with 8-bit KV, layer 0** | **28.4** (first pass 26.8) | **59 MB** | **3,545 MiB** |

With every expert in RAM the laptop pages: 250 to 680 MB read back per answer and 15% slower. It is the
phase 16 situation again, a few hundred MiB short. One layer of experts on the GPU is enough to stop it, and
at 40,960 tokens of context one layer is also all the card has room for.

## Side by side at the service's settings

Inkling's column is the service, from [phase 15](phase15-service-as-it-runs.md) and
[phase 17](phase17-looped-layer-kernels.md); Qwen4's is the last row above, same scripts
(`SIZES=12000,38000 LONGGEN=34000`). The two were not run in the same session, and the laptop drifts by about
5% over a day; the differences here are far outside that.

| | Inkling 2 Mini UD-IQ4_XS | Qwen4-35B-A3B UD-Q2_K_XL |
|---|---:|---:|
| Generation, short context | 15.5 t/s | 28.4 t/s |
| Generation with 34k tokens in the context | 13.6–14.1 t/s | 23.1–23.7 t/s |
| Prompt reading, 12k tokens | 154–156 t/s | 399–403 t/s |
| Prompt reading, 38k tokens | 146–147 t/s | 388 t/s |
| Reading a 34k-token prompt once | 236 s | 88 s |
| A step of ~1,030 new tokens after a 33k-token prefix | 7.8–8.4 s | 2.9–3.0 s |
| Peak VRAM | 3,661 MiB | 3,545 MiB |
| On disk | 15.7 GB | 16.2 + 11.5 GB |

Why it is faster, as arithmetic from the headers and not a measurement: Inkling reads 8 of 128 experts in
each of 45 layer runs on the CPU, about 1.6 GB of RAM per token, which is its 42 ms
([phase 12](phase12-generation.md)). Qwen4 reads 8 of 256 experts in 39 layers of 319 MiB, about 390 MB per
token. The RAM was the wall for Inkling; Qwen4 asks a quarter as much of it.

## A first look at the answers

Speed is not the question that decides this; a 2-bit file against a 4-bit one is. We have no higher-precision
Qwen4 file to measure the 2-bit one against (the next size up does not fit, and we downloaded nothing else),
so there is no KL number here. Instead, [`tools/quality/codecheck.py`](../tools/quality/codecheck.py): 12
Python tasks (merging intervals, an expression parser, a cache with expiry, cron, topological sort, Roman
numerals, text justification, a diff, Base64, Sudoku, CSV, a strict UTF-8 decoder), each with tests that
compare against the standard library or brute force where they can. One request per task, greedy, at most
8,000 tokens, the answer's code run against the tests. A task passes only if every assert holds. We checked
the tests against our own solutions first.

TBD-TABLE

TBD-NOTES

This is 12 tasks, one run each, greedy sampling, single functions with no files or tools around them. It says
nothing about how either model does as an agent in an editor.

## Not measured

- Qwen4 as the service: a day of real use from the editor, tool calls, long threads.
- Its speculative decoding (`--spec-type draft-mtp`), which unsloth recommends and which uses the last
  block; that block's experts would add 319 MiB to the RAM.
- New threads, follow-up turns, context checkpoints and the slot saved across restarts (the benchmarks of
  phases 12 and 15). The recurrent layers keep state that checkpoints must hold: 63 MiB a checkpoint here.
- How far the 2-bit file is from the original weights.
- Cold start, and whether the two can share the machine (they cannot share the RAM at the same time).
- Thinking with the sampling settings unsloth recommends (temperature 1.0, top-p 0.95, top-k 20) instead of
  greedy.

## To repeat

```bash
bash ~/moe-bench/get-qwen4.sh                       # 27.7 GB, checks both SHA-256s
bash ~/moe-bench/build-master.sh plain              # llama.cpp master, no patches (phase 18)
sudo systemctl stop llama-inkling
CTX=40960 SIZES=12000,38000 LONGGEN=34000 bash ~/moe-bench/bench-qwen4.sh svc1 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
  -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0'
bash ~/moe-bench/qwen4-codecheck-chain.sh           # the 12 tasks on Qwen4 twice, then on the service
```
