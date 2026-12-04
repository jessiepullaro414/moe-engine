# Phase 15: the service as it now runs

2026-12-03. Target laptop, Inkling 2 Mini UD-IQ4_XS. The service changed five times in two days
(40,960 context, three checkpoints, kernel memory settings, no desktop, read-ahead patch) and had not been
measured end to end in its final state. This phase does that, and adds the one number nobody had:
generation speed at 34k tokens of context. Nothing was changed in the service.

## What was run

The service's exact flags: `-ngl 99 -fa on -c 40960 -np 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0
--cache-ram 0 -ctxcp 3`, looped layer 6 on the GPU (`-ot`), `-cmoe`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, the
desktop off, `vm.watermark_scale_factor` 10, `vm.min_free_kbytes` 67584. Two rounds, each a fresh server
start per script, the service stopped once for both:

1. `bench-prefill-server.sh` with `CTX=40960 SIZES=4096,12000,38000 GENREPS=2` and a 313 KB C++ file as
   the source (the default one is too short for 38k tokens). Each size is read twice; then the 7-prompt
   generation benchmark twice, the second pass is the number.
2. `bench-threads.sh` with `CTX=40960 ATURNS=8 --cache-ram 0 -ctxcp 3`.
3. `bench-churn.sh` and `LONG=1 bench-churn.sh`, `CTX=40960`.
4. New, `bench-longgen.sh` (client `bench_longgen_client.py`): one 33,960-token prompt, then 300 tokens
   generated, three times with `cache_prompt` on; runs 2 and 3 reuse the prefix and differ only in the
   closing question.

`bench-threads.sh` and `bench-churn.sh` had `-c 32768` written into them; both now follow a `CTX`
variable (default unchanged), and `bench-churn.sh` stops and restarts the service itself.

## The numbers

Two rounds each. Ranges are the lowest and highest seen; "A/B" gives round 1 / round 2 where there are only two.

| What | Measured | Phases 12–14 |
|---|---|---|
| Prompt reading, 4k tokens (second read) | 160 / 152 t/s | |
| Prompt reading, 12k tokens | 154.3–155.6 t/s (4 reads) | ~155–160 |
| Prompt reading, 38k tokens (37,991) | 145.9–147.3 t/s (4 reads) | 147 (phase 14, 38,491) |
| Generation, 7 coding prompts, short context | 15.5 / 15.5 t/s (first pass 15.5 / 15.4) | 15.4–15.5 |
| Peak VRAM | 3,661 MiB | 3,665 |
| Generation in an 8-turn thread at 12.6–12.9k | 14.5 (first turn) then 14.8–15.0 t/s | 14.2–14.7 |
| New thread (B1) | 0.7 / 0.7 s | 0.7–0.8 |
| Follow-up turns A2–A8 | 1.4–2.4 s | 1–4 |
| A9 (345 new tokens) / B2 (127 new) | 5.8, 5.9 s / 3.8, 3.9 s | 5.8–27.7 / 3.9 |
| `bench-churn.sh`: ~850-token step after 1,500 generated | cycles 1–4: 8.7, 8.2, 6.6, 6.0 s / 8.6, 6.2, 6.0, 5.9 s | 6.0–6.5 |
| generation in that benchmark | 14.8–15.5 t/s | 15.2–15.4 |
| `LONG=1 bench-churn.sh`: ~950-token step, 12.6k prefix reused | 6.7–6.9 s (8 of 8) | 6.8–7.0 |
| generation there | 14.5–14.7 t/s | 14.3–14.5 |
| **Generation at ~34k tokens of context** | run 1 (just after reading 34k): 13.6 / 13.9; runs 2–3: 13.9, 13.9 / 13.9, 13.9 t/s; overall 13.6–13.9 | not measured before |
| Step reading ~1,030 new tokens after a 33k-token prefix | 7.8–8.4 s | |
| Reading the whole 34k prompt once | 236.0 / 236.2 s (144 t/s) | |

Round to round the results agree within about 1% except where flagged below.

## What it says

- The service does what the notes said. Prompt reading is 146–156 t/s from 12k to 38k tokens, generation
  15.5 t/s at short context, 14.8–15.0 at 13k and 13.6–13.9 at 34k. Generation loses about 1.6 t/s
  (10%) between an empty context and a 34k one.
- A step of about 1,000 new tokens costs 6.7–6.9 s at 13k context and 7.8–8.4 s at 33k. Reading the full
  34k-token prompt takes about four minutes, once; later steps reuse it.
- The thread numbers (new thread 0.7 s, follow-ups 1.4–2.4 s) are as in phase 14.
- NVMe reads while generating: 291 MB, then 2 MB in round 1's generation passes; 37 MB then 1 MB in round 2.
  Phase 14's goal (under 1 GB) holds.
- Peak VRAM 3,661 MiB of ~3,770 usable, as before.

## Worse than before, or odd

- **The first step after a fresh start is slow.** In `bench-churn.sh` round 1 the first two ~850-token
  steps took 8.7 and 8.2 s (6.6 and 6.0 for cycles 3–4); round 2 had 8.6, then 6.2, 6.0, 5.9. Phase 14
  quoted 6.0–6.5 s without a cold first step. The first step comes right after a server start, with the
  model's pages not yet all in memory, so this is probably cold cache, not a change in the setup. We did not
  test that directly.
- **The first 4k-token read of round 2 ran at 37.9 t/s (108 s)**; the same read in round 1 ran at 141 t/s,
  and the repeat in round 2 at 151.5. The script drops the page cache before the server starts, and
  that read is the first thing to touch the model. Round 1 read 291 MB from the NVMe in its first generation
  pass and round 2 37 MB, so the cold start differs between the rounds for reasons we don't know (the read-ahead
  setting is the same). Only visible on the very first request after a start with a dropped cache; the service
  after a normal restart has the page cache.
- Nothing else was slower than phases 12–14.

## Not measured

- A cold-start first-token time for the actual service unit (these ran as separate servers started by the
  scripts, not the unit; the flags are the same).
- Accuracy: nothing here changes the arithmetic, so the KL scripts were not run.
- Generation speed with the MoE cache at 34k, or between 13k and 34k. The 34k figure is two rounds of three
  runs on one prompt of code; a different kind of text could route experts differently.
- Behaviour above 38k tokens or while Zed is sending requests; the service was idle (no client) before the
  run, and the owner's use of it was not looked at.
- Thread counts, checkpoints and other settings: unchanged, not re-tested.
