# Phase 20: Qwen4-35B-A3B at 2 bits next to Inkling at 4

2026-12-04, the 4 GB laptop. Qwen4-35B-A3B came out today and llama.cpp could load it the day before. The
question was whether it is worth running there instead of, or beside, Inkling 2 Mini. We downloaded the one
quantization that can fit, ran it with the service's settings, and gave both models the same 12 small coding
tasks with tests. Short answer: it is about twice as fast at everything, and on those tasks the 2-bit file
with thinking on passed 10 of 12 on both runs, in about half an hour for the set. Inkling passed 9 and 8
and took about 80 minutes each time. The service was not changed; it still runs Inkling.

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
compare against the standard library or brute force where they can. One request per task, the answer's
code run against the tests. A task passes only if every assert holds. We checked the tests against our own
solutions first. Qwen4 ran with the placement above, once with its thinking on (the default) and once with
`--reasoning off`; Inkling is the service as it runs, and it always thinks.
[`qwen4-codecheck-chain.sh`](../tools/linuxpc/qwen4-codecheck-chain.sh) runs all three.

In the tables `wrong` means code came back and a test failed, `cap` that the token limit was reached before
any code, and `loop` the same with the answer ending on one line repeated
([`codecheck_table.py`](../tools/quality/codecheck_table.py)).

### Greedy, 8,000 tokens per answer

Temperature 0, as in our speed benchmarks. Measured, one run.

| Task | Inkling | Qwen4, thinking | Qwen4, no thinking |
|---|---|---|---|
| intervals | pass | pass | pass |
| expr | loop | wrong | wrong |
| ttlcache | pass | wrong | pass |
| cron | cap | cap | pass |
| toposort | pass | pass | pass |
| roman | loop | pass | pass |
| justify | pass | pass | pass |
| diff | pass | pass | pass |
| base64 | loop | pass | wrong |
| sudoku | pass | cap | wrong |
| csv | loop | pass | wrong |
| utf8 | pass | wrong | pass |
| **passed** | **7 of 12** | **7 of 12** | **8 of 12** |
| seconds for all | 4,008 | 1,515 | 279 |
| tokens generated | 57,849 | 37,608 | 6,794 |

Greedy turned out to be the wrong way to run either model's thinking. Inkling never returned wrong code,
but in four tasks its reasoning settled into repeating one line ("What about "TQ=="? valid.") until the
8,000 tokens were gone, and in a fifth it was still reasoning. Qwen4 did not loop; twice it was still
reasoning when the tokens ran out, once with the whole solution already written inside the reasoning. So this table mostly shows that nobody should
run these two at temperature 0, which is not how the service is used: with no temperature in the request
the server applies the settings stored in each GGUF (Inkling: temperature 1.0 and nothing else; Qwen4:
temperature 1.0, top-p 0.95, top-k 20).

### Each model's own sampling, 16,000 tokens per answer

No temperature sent (`TEMP=default`), two seeds. Measured.

| Task | Inkling, seed 1 | Inkling, seed 2 | Qwen4 thinking, seed 1 | Qwen4 thinking, seed 2 | Qwen4 no thinking, seed 1 | Qwen4 no thinking, seed 2 |
|---|---|---|---|---|---|---|
| intervals | pass | pass | pass | pass | pass | pass |
| expr | cap | wrong | wrong | pass | pass | wrong |
| ttlcache | pass | pass | pass | pass | pass | wrong |
| cron | cap | wrong | cap | pass | wrong | pass |
| toposort | pass | pass | pass | pass | pass | pass |
| roman | pass | pass | pass | pass | wrong | pass |
| justify | pass | pass | pass | pass | wrong | wrong |
| diff | pass | pass | pass | pass | pass | pass |
| base64 | pass | pass | pass | wrong | pass | pass |
| sudoku | pass | wrong | pass | pass | wrong | wrong |
| csv | cap | cap | pass | wrong | wrong | wrong |
| utf8 | pass | pass | pass | pass | pass | pass |
| **passed** | **9 of 12** | **8 of 12** | **10 of 12** | **10 of 12** | **7 of 12** | **7 of 12** |
| seconds for all | 4,975 | 4,690 | 1,818 | 1,774 | 466 | 371 |
| tokens generated | 73,512 | 68,176 | 47,392 | 46,902 | 10,325 | 9,711 |

With its own sampling Inkling stopped looping: none of its seven misses ends on a repeated line. Four of
them ran into the 16,000-token limit, 18 minutes each. In two of those (cron in seed 1, CSV in seed 2) it
was still reasoning. In the other two (the parser and CSV in seed 1) the reasoning had finished and the
limit cut the answer off partway through the code, so a larger limit might have passed them; we did not
try one. The same three tasks account for six of its seven misses: the parser, cron and CSV failed on both
seeds.

What we take from it:

- **Qwen4 at 2 bits is not broken by the quantization.** With thinking on it passed 10 of 12 twice, and the
  misses moved between seeds (an operator-precedence case, a Base64 edge, a CSV error case), which is what a
  capable model having an off run looks like, not a damaged one. Whether a higher-precision Qwen4 would pass
  12 we cannot say.
- **Its thinking is worth its time.** Without it the same file passes 7 or 8, in a quarter of the time. The
  wrong answers there are the ones that need care: the parser, Sudoku that must be fast, CSV's error cases.
- **On passes the two are close.** 20 of 24 for Qwen4 with thinking against 17 of 24 for Inkling is a gap
  of three answers, and 12 tasks on two seeds cannot tell that from luck. What the check does say is that
  the 2-bit file is not behind the 4-bit one here.
- **On time they are not close.** Inkling reasons for longer (68,000 to 74,000 tokens a pass against
  47,000) and writes them more slowly (14.5 to 14.8 t/s against 26), so a pass takes it 78 to 83 minutes
  where Qwen4 takes 30. Its slowest answers are the ones it then fails: the four that hit the limit took
  73 of the 161 minutes.

This is 12 tasks, single functions with no files or tools around them, two seeds at most. It says nothing
about how either model does as an agent in an editor, which is what the laptop is for.

## Not measured

- Qwen4 as the service: a day of real use from the editor, tool calls, long threads.
- Its speculative decoding (`--spec-type draft-mtp`), which unsloth recommends and which uses the last
  block; that block's experts would add 319 MiB to the RAM.
- New threads, follow-up turns, context checkpoints and the slot saved across restarts (the benchmarks of
  phases 12 and 15). The recurrent layers keep state that checkpoints must hold: 63 MiB a checkpoint here.
- How far the 2-bit file is from the original weights.
- Cold start, and whether the two can share the machine (they cannot share the RAM at the same time).
- A token limit above 16,000 for the two Inkling answers that were cut off while being written.

## To repeat

```bash
bash ~/moe-bench/get-qwen4.sh                       # 27.7 GB, checks both SHA-256s
bash ~/moe-bench/build-master.sh plain              # llama.cpp master, no patches (phase 18)
sudo systemctl stop llama-inkling
CTX=40960 SIZES=12000,38000 LONGGEN=34000 bash ~/moe-bench/bench-qwen4.sh svc1 \
  -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
  -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0'
bash ~/moe-bench/qwen4-codecheck-chain.sh           # the 12 tasks, greedy: Qwen4 twice, then the service
TEMP=default SEEDS="1 2" TOK=16000 TAG=sampled bash ~/moe-bench/qwen4-codecheck-chain.sh   # about 4 hours
```
