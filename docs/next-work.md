# Next work: a plan other agents can pick up

Written 2026-12-03, after [phase 14](phase14-ram-headroom.md). Each task below is meant to be handed
to one agent in its own session. Read "Ground rules" and "The setup" first; they apply to every task.

## Where things stand

Inkling 2 Mini UD-IQ4_XS runs as a service on the target laptop (4 GB GPU, 14 GiB RAM) and the owner
uses it daily from the Zed editor. Generation ~15 t/s, prompt reading ~150–170 t/s, follow-up turns
1–4 s, a new agent thread ~1 s, 40,960 tokens of context. The full recipe is
[reproduce.md](reproduce.md); the history is phases 8–14 in this folder. The big limits are physical
(RAM bandwidth for generation, the PCIe link for prompt reading), so what is left is small or uncertain.
Say so plainly when a task turns out to have no gain: several earlier ones did, and that was useful.

## Ground rules

1. **No accuracy loss.** The owner's rule. A change must either leave the arithmetic alone or be checked
   with the KL scripts (`tools/linuxpc/kld-check.sh`, `kld-cache.sh`, `kld-variants.sh`) against the
   current setup, with a control run for the noise floor. "Faster but different" is a finding to report,
   not something to switch on.
2. **The service is in use.** One slot, one GPU. Before stopping it, check it is idle
   (`curl -s localhost:8080/slots`, `is_processing`). Every test script here stops the service and
   starts it again; if you stop it by hand, start it again, and leave `sysctl` values, the desktop
   target and the service file as you found them unless the task is to change them.
3. **One agent on the laptop at a time.** Before benchmarking, create `~/moe-bench/agent.lock` with your
   task name and the time; if one exists and is under two hours old, stop and report. Remove it when done.
4. **Measure properly.** Warm-up pass before the measured one (`GENREPS=2`). For A/B tests alternate
   A, B, B, A on fresh servers. Report ranges, not one number; say what you did not measure.
5. **Write it down.** Results go in a new `docs/phaseNN-*.md` in the style of the others (what was
   asked, tables, what it says, what wasn't measured). If the service changes, update
   `tools/linuxpc/llama-inkling.service`, [reproduce.md](reproduce.md) and the README in the same commit.
6. **This repo is public.** No LAN addresses, hostnames, personal names or emails in files or commit
   messages. Patches carry the author line the existing ones use.
7. **Pushing.** Commits to this repo may be pushed. The website (a separate repo) is only pushed when
   the owner says so; commit there and ask.
8. **Upstream.** Do not open issues or pull requests on llama.cpp. Preparing them is fine; sending them
   is the owner's call.
9. **Never type a password.** The laptop's disk needs a passphrase at boot, at its own keyboard, so
   anything that needs a reboot needs the owner. Ask before deleting files or downloading anything large.

## The setup

- **Target laptop.** Reached over SSH with a key; the address and user are in the owner's private notes
  (memory entry "Linux LLM laptop"), not here. Passwordless `sudo` works. Scripts live in `~/moe-bench`
  (copies of `tools/linuxpc/`), llama.cpp in `~/src/llama.cpp` (release b12865 + six patches, built by
  `build-native.sh`), a timing build in `~/src/llama.cpp-prof`, models in `~/models/inkling-2-mini`
  (IQ4_XS, Q2_K_XL, the Q8_K_XL reference, and a 17.5 GB test file that can go).
- **Dev machine.** Windows with WSL (`Ubuntu-24.04`): llama.cpp trees in `/root/moe-engine/engine-bias`
  with one branch per patch, each stacked on the one before (`moe-cache-bias`, `moe-cache-loop`,
  `sched-weight-copies`, `server-anchor-checkpoint`, `sched-weight-prefetch`), an 8 GB GPU, the Q2 file for quick tests.
- **Gotchas that cost us time.** `pkill -f pattern` inside `ssh '...'` kills its own shell: write
  `[p]attern`. A backgrounded llama-server ignores SIGINT: stop it with TERM, then KILL. Windows line
  endings break scripts: `sed -i 's/\r$//'` before copying. Don't build multi-line scripts through
  nested quoting; write a file and copy it. `sysctl --system` on the laptop resets `vm.swappiness`
  (use `sysctl -p FILE`). A running server keeps the model's pages mapped, so "cold" tests need it
  stopped. llama-bench reserves GPU memory the server doesn't, so use the server for memory questions.

## Tasks

Ordered by value. "Model" is a suggestion: Opus for engine work and diagnosis, Sonnet for measuring,
housekeeping and writing.

### 1. Re-measure the service as it now runs — done, [phase 15](phase15-service-as-it-runs.md)

Result: everything matches phases 12–14 (prompt reading 146–156 t/s from 12k to 38k tokens, 15.5 t/s
generation at short context, new thread 0.7 s, follow-ups 1.4–2.4 s, peak VRAM 3,661 MiB). New number:
generation at ~34k tokens of context is 13.6–13.9 t/s, about 10% under an empty context. Two things left
open there: the first one or two prompt steps after a fresh start take 8.2–8.7 s against 6.0–6.5 s later,
and one cold first read ran at 38 t/s against 141 t/s in the other round. Neither was chased.

The brief as it was given:

The service changed five times in two days (40,960 context, three checkpoints, kernel reserves, no
desktop, read-ahead patch) and was never measured end to end in its final state.

- **Do:** with the service's exact flags, run `bench-prefill-server.sh` (`CTX=40960`,
  `SIZES=4096,12000,38000`, `GENREPS=2`), `bench-threads.sh` (`ATURNS=8`), `bench-churn.sh` and
  `LONG=1 bench-churn.sh`, twice each. Add generation speed at 30–38k tokens of context, which nobody
  has measured (extend `profile-decode.sh` or `bench_longstep_client.py`).
- **Done when:** one table in a new phase doc gives the current numbers with ranges, and
  [reproduce.md](reproduce.md)'s "Checking it" table matches them. Flag anything worse than phases 12–14.
- **Laptop:** yes, ~2 hours.

### 2. Why the expert cache is slow at long context — done, [phase 16](phase16-expert-cache-at-long-context.md)

Result: it is RAM, and no software fix was found. With the cache in place of layer 6 on the GPU the host
has to hold 13,385 MiB of experts against about 13,300 MiB available; the prompt steps then take
11.6–16.0 s against 6.7–6.9 s, all of it weight copies stalling on page faults (94k–178k major faults a
step, 350–655 MB read back from the NVMe). GPU time is unchanged and the cache takes no part in prompt
batches. Both directions were tested: taking 550 MiB away from the no-cache setup makes it slow the same
way, and the Q2 file, which fits in RAM, gets +15% generation from the cache with no slow steps. Three
kernel-advice experiments did not help. The one trade on offer, layer 6 plus a 250 MiB cache at 32,768
context, gives about 5% generation for 8k tokens of context; not adopted. More RAM would fix it (inferred
from the Q2 result), which is hardware and so outside this project's rule.

The brief as it was given:

The biggest gain left on paper. `--moe-cache-mib 547 --moe-cache-cpu-share 0.99` generates 12% faster
at short context (17.4 vs 15.5 t/s) with output at noise level, but at 13k context its prompt steps take
8–16 s against 6.9 s and the gain shrinks to 4–5% ([phase 14](phase14-ram-headroom.md)). We guessed RAM
pressure and never checked.

- **Do:** reproduce with `CACHE=547:0.99 LONG=1 bench-churn.sh`. Use the timing build
  (`sched_profile_patch.py`, `profile-prefill.sh`) to split a slow step into weight copies, GPU compute
  and CPU; watch NVMe reads and `llama_moe_cache` log lines (`copy_experts`, uploads). Test the RAM
  theory directly (fewer checkpoints, the Q2 file, which fits in RAM with room to spare).
- **Done when:** the cause is named with evidence, and either a fix (flag, placement or patch) makes the
  cache win at long context too, or the doc says why it can't on this machine.
- **Laptop:** yes. **Risk:** may end as "no fix"; that is an acceptable result.

### 3. Prepare the patches for upstream — done, [docs/upstream/](upstream/)

Result: five independent branches on llama.cpp master `59b716523` (2026-12-03, 108 commits after b12865),
patch files in `patches/master-59b716523/`, one PR text per patch with notes for the owner on top. Nothing
was submitted. What it found:

- **Two of the five are already open upstream as other people's PRs:** looped layers sharing cache slots
  (#33130) and per-split weight copies (#33256, which has a scheduler test). llama.cpp's rules say not to
  open a duplicate; test and comment on those instead.
- **Biases on the device** still pays on master (gpt-oss-20b, 8 GB card: 30/37/42 t/s to 38/49/60 at three
  cache sizes). Its output is no longer bit-identical to master with the cache on (5 of 7 prompts match; it
  matches master with the biases forced onto the GPU 7 of 7). No KL figure yet.
- **Checkpoint anchor** saves less on master than on b12865, because upstream changed checkpointing: a new
  thread re-reads 511 tokens on master against 15 with the patch (about 1–1.5 s on the dev PC). Answers
  after a restore differ from master's in the last bits.
- **Per-split copies** make prompt reading slower where master's buffer fits (8 GB card: 252 to 153 t/s at
  `-ub 256`); they only pay on a card too small for the shared copies, which was not re-tested on master.
- **Read-ahead** shows nothing on a machine where the model fits in RAM; its case is the 4 GB laptop.
- Not done: the full `test-backend-ops` run, perplexity checks, the project's CI run. llama.cpp asks for an
  AI-use disclosure, `Assisted-by:` trailers (done), and one open PR at a time from new contributors.

This opened task 10 below. The brief as it was given:

Five patches are worth offering to llama.cpp: expert biases on the device, looped layers sharing cache
slots, per-split copies of reused offloaded weights, the first-user-message checkpoint anchor, weight
read-ahead. A draft for the first exists ([upstream-pr-moe-cache-bias.md](upstream-pr-moe-cache-bias.md)).

- **Do (dev machine only):** rebase each branch on current llama.cpp master, build, run
  `test-llama-archs` and the server tests that touch checkpoints, and re-measure the headline number of
  each on the 8 GB GPU with the Q2 file. Write one PR description per patch in `docs/upstream/`:
  the problem, the fix, the measurements, what was not tested. Follow llama.cpp's CONTRIBUTING file.
- **Done when:** five rebased branches, five refreshed patch files in `patches/`, five PR texts. Nothing
  submitted.
- **Laptop:** no.

### 4. Inkling's looped-layer GPU kernels — done, [phase 17](phase17-looped-layer-kernels.md); in the service build since 2026-12-04

On the laptop: 3,584 of 3,584 logits rows bit-identical on IQ4_XS, `depth_mix` 10.9 to 3.1 µs a launch,
0.95 ms off a generated token (15.25 to 15.48 t/s short context, 13.73 to 13.94 at 34k, A B B A twice),
prompt reading unchanged. The patch is the sixth in `build-native.sh`. Not re-measured with it: churn
steps, slot restore. The dev PC result and the brief follow.

Result on the dev PC (8 GB card): the three kernels go from 3.2–3.7 to 1.75–1.84 ms per generated token,
nearly all of it in `depth_mix` (16–19 to about 5 µs a launch; it was waiting on memory, not launch-bound).
Output is bit-identical: 65 of 65 op hashes and 3,584 of 3,584 logits rows over the 7 prompts. Tokens per
second there moved about 1%, inside that machine's noise. Expected on the laptop: 0.7–1 ms a token,
about 15.5 to 15.7 t/s (inferred). The patch is in `patches/` and not in the build. Still to do: the
laptop A/B (`tools/kernels/laptop-ab.sh`, commands in the phase doc), after task 10 says which llama.cpp
the service should be on, because master has its own rewrite of `depth_mix` (slower than ours, and with a
different order of the sums).

The brief as it was given:

`depth_mix`, `loop_ctrl_up` and `loop_ctrl_down` take ~2.9 ms of each token's ~20 ms on the GPU
([phase 12](phase12-generation.md)): one block per query per token, sums recomputed in every block.

- **Do:** in `ggml/src/ggml-cuda/inkling2.cu`, restructure without changing the order of the float
  operations (the file's comments explain what order is kept and why). Check with `test-backend-ops`
  for those ops and a byte-identical greedy run; profile with `profile-kernels.sh`.
- **Done when:** a patch with before/after kernel times and identical output, or a note that the
  kernels are already launch-bound. Expected gain 1–2 ms a token (2–3%).
- **Laptop:** for the final measurement only.

### 5. A leaner CPU kernel for the 4-bit experts — Opus

The RAM gives 43.6 GB/s to 4 threads and 40.0 to 8; llama.cpp needs all 8 to keep up with the NVFP4
arithmetic ([phase 14](phase14-ram-headroom.md)). If 5–6 threads could saturate the RAM, generation
gains up to ~3 ms a token.

- **Do:** profile the NVFP4 `mul_mat_id` path on the CPU with `perf` (installed on the laptop), find
  where the cycles go on a Tiger Lake CPU (AVX-512, VNNI), and try a faster inner loop. Results must be
  bit-identical or checked with `kld-check.sh`.
- **Done when:** t/s at 4, 6 and 8 threads before and after. **Risk:** high effort, small ceiling; stop
  early if the kernel is already close to one byte per cycle per core.

### 6. After the next reboot — Sonnet, needs the owner

Not verified since the desktop was disabled and the sysctl file added: that `vm.min_free_kbytes` stays
at 67584 (the kernel may raise it again when huge pages initialise), that `vm.watermark_scale_factor`
stays at 10, that the service starts and restores its slot, and that the read-ahead rule applies.

- **Do:** when the owner reboots the laptop, check those four things and the service's speed. If
  `min_free_kbytes` is overridden, find what sets it and fix it in the right place.
- **Done when:** a short note in [reproduce.md](reproduce.md).

### 7. Zed's compaction with a 40k model — Sonnet, with the owner

Zed compacts threads automatically only above 80,000 tokens of context. Untested here: whether
`/compact` and "New From Summary" work well with this model near the limit, and what `max_tokens`
(now the server's context less 2,048) should be so a full thread fails cleanly.

- **Do:** needs Zed's window, so do it with the owner or by reading the server's log while they work.
  Record prompt sizes before and after `/compact`, how long it takes, and what happens at the limit.
- **Done when:** a paragraph in [reproduce.md](reproduce.md), section 6.

### 8. Accuracy outside code — done, [phase 19](phase19-accuracy-outside-code.md)

Result: English, French and German prose, Python and chat all sit 0.0009–0.0019 KLD above their control,
like code (0.0014). German is highest, one run. Open: more runs, text the model cannot have seen, natural
multi-turn chat, the GPU path. The brief as it was given:


Our file is KLD 0.0039 from the original weights on code ([phase 13](phase13-how-close-is-q4.md));
unsloth reports 0.0109 on their text. Unknown: prose, other languages, long contexts.

- **Do:** `kld-variants.sh` with other texts (English prose, a second programming language, a chat
  transcript); the script takes the text from `kld-text.txt`, so add a parameter for it.
- **Done when:** a small table per text type, with the control. **Laptop:** yes, ~20 minutes per text.

### 9. Housekeeping — Sonnet, ask the owner before deleting

On the laptop: the 17.5 GB test file `Inkling-2-Mini-IQ4_XS-L20-23-Q8_0.gguf`, `~/moe-bench/repro-src`,
Nsight recordings, old logs. In the repo: `tools/linuxpc-get-inkling.sh` (superseded by
`tools/linuxpc/get-inkling.sh`), `bench-pin.sh` and `moe-pin.c` (kept for reference, unused). The
website's research articles should get the phase numbers each task produces, in the plain build-log
voice the existing ones use, and only pushed with the owner's OK.

### 10. Current llama.cpp master on the laptop — done, [phase 18](phase18-master-on-the-laptop.md)

Result: stay on b12865 for now. Plain master cannot start the service's configuration on the 4 GB card: it
asks for a 6,780 MiB compute buffer where our per-split copies need 943 MiB. Master plus three of our
patches (copies, anchor, read-ahead) reads prompts and takes steps exactly as the current build does and
generates about 2.5% faster (16.0 against 15.6 t/s; 14.2–14.3 against 13.7–13.9 at 34k). KL between the
builds is at the noise floor; the greedy answers change wording because master sums `depth_mix` in a
different order. On master the anchor patch matters more than before: without it a new thread re-reads
12,621 tokens in about 84 s, with it 15 tokens in 0.7 s. Read-ahead showed no effect in any test there.
The better moment to move is when upstream PR #33256 (the same change as our copies patch) merges; then
only the anchor patch needs carrying. `tools/linuxpc/build-master.sh` builds any combination.

The brief as it was given:

The service ran release b12865 with five patches (six since phase 17). Task 3 found that master has since changed both the
scheduler's weight copies and the server's checkpoints, and that two of our patches exist as open PRs
there. Nobody has run master on the 4 GB card.

- **Do:** build master plus the patches in `patches/master-59b716523/` in a separate tree on the laptop
  (`SRC=` in `build-native.sh`, never the service's tree). First question: does plain master fit the
  service's configuration at all (40,960 context, op offload for prompt batches)? Then the phase 15 set
  (`bench-prefill-server.sh`, `bench-threads.sh`, `bench-churn.sh`, `bench-longgen.sh`) for master with
  none, some and all of the patches, against the current build, and `kld-check.sh` between the builds.
- **Done when:** a table says which build the service should run and which of our patches still earn
  their place on master. Do not switch the service; recommend.
- **Laptop:** yes, 3–4 hours.

### 11. Qwen4-35B-A3B as the service — set up 2026-12-05, phase 21; a day of real use is left

[Phase 20](phase20-qwen4-on-the-laptop.md): the 2-bit Qwen4 file runs on the laptop at about twice
Inkling's speed (28.4 t/s, prompts at ~400 t/s) with plain llama.cpp master, and passed 10 of 12 small coding
tasks with thinking on. Nothing about it as a service has been measured.

- **Do, if the owner wants it:** a second unit beside `llama-inkling.service` (the two cannot be loaded at
  once; one starts, the other stops), on the `plain` or `m3` master build. Then the phase 15 set on it: new
  threads and follow-up turns (master without our anchor patch re-read a whole thread for Inkling, phase
  18; `m3` has the patch), the slot saved across restarts, checkpoints with the recurrent layers' state,
  tool calls from the editor, `--spec-type draft-mtp`.
- **Done 2026-12-05** ([phase 21](phase21-qwen4-as-a-service.md)): `llama-qwen4.service` on the `m3` build
  (plain master re-reads the preamble for each new thread, 30 s; with the anchor patch 0.4 s),
  `llm-switch.sh qwen4|inkling`, its own saved slot, tool calls pass. `--spec-type draft-mtp` does not fit
  in 4 GB. Inkling is still the boot default. Same day: `-c 81920 -ub 512`, no experts on the GPU, so Zed's
  auto-compaction runs (it needs a window of 80,000 or more); prompts read at ~250 t/s instead of ~400.
- **Left:** the owner uses it from the editor for a day and decides which model is the default
  (`llm-switch.sh qwen4 boot`). How threads do after several compactions. A way back to ~400 t/s prompt
  reading at 81,920 tokens (the compute buffer at 1024-token batches is what does not fit). `~/src-master/m3` is now
  in use: do not delete it in the housekeeping task.
- **Done when:** the unit file, a reproduce section, and the phase 15 table for Qwen4.
- **Laptop:** yes.

## Not worth another try

Measured and closed, with the phase that shows it: faster expert copies and pinned staging (11),
batches of 2,048 (11), an 8-bit KV cache as a speed-up (11), n-gram speculative decoding (12), thread
counts other than 8 (12), a better 4-bit file (13), huge pages for the model (14), the expert cache at long context on 14 GiB of RAM (16), locking experts in
RAM (9), removing the disk encryption (10), other engines for this model on this card (none support
both the looped layers and CPU-resident experts).
