# Phase 18: current llama.cpp master on the 4 GB laptop

2026-12-04. Task 10 of [next-work.md](next-work.md). The service runs llama.cpp release b12865 plus five
patches. Task 3 rebased the patches onto master `59b716523` (2026-12-03, 108 commits later) and found that
master had changed both the scheduler's weight copies and the server's checkpoints. Nobody had run master on
the 4 GB card. This phase asks: would master serve the same model on the same laptop better than the
patched release, and which of our patches still matter on it? Nothing in the service was changed.

## What was run

Same machine, model file (Inkling 2 Mini UD-IQ4_XS) and flags as [phase 15](phase15-service-as-it-runs.md):
`-ngl 99 -fa on -c 40960 -np 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3`, looped layer 6's
experts on the GPU (`-ot`), `-cmoe`, `GGML_OP_OFFLOAD_MIN_BATCH=192`, desktop off, the same kernel memory
settings. The service was stopped for the runs and started again after.

Builds (all with the cmake options of `build-native.sh`; new script `tools/linuxpc/build-master.sh`, which
puts each tree beside the service's and never touches it):

| Name | What it is |
|---|---|
| **A** | the service's build: b12865 plus our five patches (`957014a`) |
| **M0** | plain master `59b716523` |
| **M3** | master plus three of our patches: per-split weight copies, checkpoint anchor, read-ahead (what `patches/master-59b716523/` has; the two cache patches are out of scope because the service does not use the MoE cache) |
| **mca** | M3 without read-ahead (copies + anchor) |
| **mcr** | M3 without the anchor (copies + read-ahead) |

The flags exist on master with the same meaning (`-ctxcp`, `-cms` default 8192 in both, `--cache-ram`, `-cmoe`,
`-ot`, `--slot-save-path`, `--op-offload`, `GGML_OP_OFFLOAD_MIN_BATCH`). From the server logs, for A, M0
(without op offload) and M3: context 40,960; the GPU model buffer is 1,685.67 MiB in all of them (layer 6's
experts are on CUDA0); "context checkpoints enabled, max = 3, min spacing = 8192"; prompt batches reach
150+ t/s on A and M3, which they only do with the experts copied to the GPU; checkpoints are created (M3's
log marks the anchor one with ", anchor"). The server also now warns that tensor overrides to CPU with mmap
"consider `--load-mode none`"; we did not try it.

Sets run, with the parameters of phase 15 (`tools/linuxpc/bench-build-set.sh` runs them for one build):
prompt reading at 4k, 12k and 38k tokens (each read twice) and the 7-prompt generation benchmark (two passes,
the second counts); `bench-threads.sh` with 8 turns; `bench-churn.sh` and `LONG=1`; `bench-longgen.sh`.
Order: M3, A, A, M3 for the full set, then M3, A, A, M3 again for threads and churn in the afternoon, then
the variants (mcr, mca, mca, mcr) for threads, churn and churn LONG. Each part is a fresh server.

## 1. Does plain master run the service's configuration?

**No.** Plain master (M0) fails at `-c 40960` with op offload on: its compute buffer on the card wants
**6,780 MiB** and the allocation fails (out of memory). Measured, not inferred.

| M0, op offload on, `GGML_OP_OFFLOAD_MIN_BATCH=192` | compute buffer on the GPU | result |
|---|---|---|
| `-ub 1024` | 6,780 MiB | out of memory |
| `-ub 512` | 6,519 MiB | out of memory |
| `-ub 256` | 6,437 MiB | out of memory |
| `-ub 128` | 233 MiB | runs, but with the 192 threshold no batch is offloaded, so this is the CPU path |

The buffer hardly shrinks with the batch size: it is the shared copies of the looped layers' weights (the
problem our per-split-copies patch exists for, and #33256 upstream), not the activations. With the same flags
**A and M3 reserve 942.77 MiB** (and 270 MiB of host buffer): identical to each other to the hundredth of a MiB.

What master can run without our copies patch is the CPU path (`--no-op-offload`; prompts are read by the
CPU with the experts in RAM). Context sizes that fit at `-ub 1024`: 40,960 and 49,152 and 53,248 (idle VRAM
3,729 MiB, close to the 3,770 limit), not 57,344; at `-ub 512` 65,536 fits (3,645 MiB idle). Peak VRAM while
serving at 40,960: 3,453 MiB. But the CPU path reads prompts at **36–37 t/s** (A without offload: the same,
36.9–37.0), a 12.6k-token agent preamble takes 5.5 minutes and a new thread after a restart re-reads it.
So for this service plain master is not an option; the copies patch (or #33256) is a requirement, as it was on
b12865.

Peak VRAM while serving: A 3,665 MiB, M3 3,657 MiB, M0 without offload 3,453 MiB.

## 2. The phase 15 set: A against M3

Ranges over all runs: four runs of each build for threads and churn, two for the prompt-reading set and the
34k runs.

| What | A (b12865 + 5 patches) | M3 (master + 3 patches) |
|---|---|---|
| Prompt reading, 4k (second read) | 160.7, 161.2 t/s | 161.3, 161.1 |
| Prompt reading, 12k | 154.7–155.6 t/s (4 reads) | 155.3–156.0 (4 reads) |
| Prompt reading, 38k | 146.3–146.9 t/s (4 reads) | 146.7–147.3 (4 reads) |
| Generation, 7 prompts, short context (second pass) | 15.6 / 15.6 t/s | **16.0 / 16.0** |
| Peak VRAM | 3,665 MiB | 3,657 MiB |
| New thread B1 after 8 turns (4 runs each) | 15 tokens read, 0.7 s | 15 tokens read, 0.7 s |
| Follow-up turns A2–A8 | 1.4–2.4 s | 1.3–2.7 s |
| A9 / B2 (new tokens differ with the answers) | 5.8–6.0 s (345) / 3.8–4.0 s (127) | 5.8–6.4 s (353) / 4.2 s (140) |
| Generation in the 8-turn thread | 14.4–15.0 t/s | 14.4–15.4 |
| `bench-churn.sh` cycles 2–4 (~850 tokens after 1,500 generated) | 6.0–6.4 s (7.5 once) | 5.9–6.3 s |
| `bench-churn.sh` cycle 1 (first step after a start) | 8.5, 8.8, 65.1, 68.3 s | 9.6, 9.6, 9.7, 49.4 s |
| Generation in `bench-churn.sh` | 14.6–15.5 t/s | 14.6–16.0 |
| `LONG=1` step (~950 tokens, 12.6k prefix reused) | 6.7–6.9 s (8.3 once) | 6.7–6.9 s |
| Generation in `LONG=1` | 14.3–14.6 t/s | 14.9–15.1 |
| Generation at ~34k context (runs 2–3) | 13.7–13.9 t/s | 14.2–14.3 |
| Step reading ~1,030 tokens after a 33k prefix | 7.8–8.4 s | 7.8 (10.3 once) |
| Reading the 34k prompt once | 235.5, 317.0 s | 234.9, 252.2 s |

What the table says:

- **Prompt reading and every step time are the same** on both: the differences are inside the spread of
  either build. The 0.1–0.8 t/s gaps at 4k–38k are no bigger than A against A.
- **Generation is faster on master, by about 2–3%.** Short context: 16.0 against 15.6 t/s, both passes of both
  rounds. At 34k: 14.2–14.3 against 13.7–13.9 (the first run after reading 34k tokens is 13.7–14.0 on both).
  The laptop drifted during the day (A's churn generation was 15.5 t/s in the morning and 14.6–14.8 in the
  afternoon, with the same build), so the comparison that counts is within one stretch: in the afternoon pair,
  M3 15.0–15.3 against A 14.5–14.7 in threads and 15.4–15.8 against 14.8–15.2 in churn (3–4% faster); in
  the second pair 14.4–14.8 against 14.4–14.6 in threads (equal) and 15.0–15.1 against 14.6–14.7 in churn (3%).
  Honest range: 0–4%, typically 2–3%. The same +2.5% shows without op offload (M0 15.9 against A 15.5 t/s on
  the CPU path), so it comes from master's code and not from anything in the scheduler. We did not look for
  why (a fused-ops change is the obvious candidate; not checked here).
- **The slow first step after a start is not the build.** The first ~850-token step took 8.5–9.7 s in some
  runs and 49–68 s in others, on A and on M3 alike (and on mca, mcr below). It depends on how much of the model
  the page cache still holds from the run before. Phase 15 saw the same (8.2–8.7 s, and one cold read at 38
  t/s). The first 4k read after a dropped cache ran at 36.9 and 139.7 t/s on M3 and 129.5 and 138.5 on A.

## 3. The anchor question

The anchor patch is what makes a new agent thread start in 0.7 s after a long first thread. Upstream
checkpointing changed since b12865, and on the dev PC master alone re-read 511 tokens against 15 with the patch.
On the laptop with the service's settings (`-ctxcp 3`, a 12.6k-token preamble, 8 turns of thread A):

| Build | Tokens thread B re-reads (B1) | Time | Runs |
|---|---|---|---|
| A (anchor patch) | 15 | 0.7 s | 4 |
| M3 (anchor) | 15 | 0.7 s | 4 |
| mca (copies + anchor, no read-ahead) | 15 | 0.7 s | 2 |
| **mcr (no anchor)** | **12,621** (all of it) | **83.5, 85.2 s** | 2 |
| M0 without offload (no anchor, CPU path) | 12,621 | 344.7 s | 1 |

Without the anchor, master keeps no checkpoint at the end of the shared preamble by the time thread B arrives:
thread A's later requests make checkpoints near the old one, and the server's "erasing context checkpoint too
close to an earlier one" step removes it (it is in the mcr log; with the anchor the same line appears for
other checkpoints and the one at position 12,605 is marked `anchor` and stays). With three checkpoints and
8,192-token spacing the preamble's one is gone and the whole 12.6k tokens are read again, 85 s on the GPU path.
The dev PC's 511 tokens came from a 6-checkpoint list; the service's list is 3 (phase 14 chose it to save RAM).
Measured. **On master the anchor patch is needed, more than on b12865.**

## 4. Which patch does what on master

| Patch | Without it | Verdict |
|---|---|---|
| per-split copies | the service does not start (6.8 GiB buffer) | required (or upstream #33256 when it lands) |
| anchor | new thread re-reads 12,621 tokens, 85 s | required |
| read-ahead | see below | small or none measured |

Read-ahead, M3 against mca (the same without it). Steady state is the same: threads (B1, follow-ups), churn
cycles 2-4 and the LONG steps (6.7-6.9 s in both) do not move. Its claim was the first steps after a start,
when the model's pages are not all in RAM, so we tested that directly: page cache dropped, server started, the
first read of a 4,091-token prompt, five fresh starts each, alternating:

| First 4k read after a dropped cache (t/s) | Runs |
|---|---|
| M3 (with read-ahead) | 141.0, 135.6, 28.1, 31.2, 136.6 |
| mca (without) | 139.0, 29.7, 33.8, 31.0, 137.3 |

Two modes, about 30 and about 137 t/s, in both builds, in the same proportion (2 of 5 slow with read-ahead, 3 of 5
without). Which one a start gets is not the patch: A showed it too (129.5 to 141 in four runs, 37.9 in
phase 15's), and so did the first churn step (8.5-9.7 s or 28-83 s on every build). The first-step churn
times with read-ahead (A, M3, mcr: 11 runs, 8.5-68 s) and without (mca: 57.3, 83.3 s) are too few and too
variable to separate. **We could not show an effect of read-ahead on master**, as phase 12 could not
separate it from noise either (p = 0.07). It costs nothing measurable; keeping it is harmless, dropping it
simplifies the carry. Not shown is not the same as no effect.

## 5. Slot save and restore across a restart

`slot-persist-test.sh` with the service's settings (`CTX=40960 CTXCP=3`), two runs each: thread A reads the
12.6k preamble, the slot is saved (0.5–1.2 s, 570 MB), the server restarts, the slot is restored (0.49–0.53 s
on both), and a new thread B is sent.

| | Restore | B reads | B's time | B's generation | Fresh server, no restore |
|---|---|---|---|---|---|
| A (3 runs) | 0.51–0.53 s | 15 new + 12,606 reused | 2.2, 3.7, 4.6 s | 10.3–12.6 t/s | 12,621 read, 89–179 s |
| M3 (3 runs) | 0.49–0.50 s | 15 new + 12,606 reused | 2.9, 5.1, 5.7 s | 10.0–13.0 t/s | 12,621 read, 89–202 s |

It works on master with the same file, the same size and the same reuse. B's first request after a restart is
slow on both builds (2.2–5.7 s, generation only 10–13 t/s: the model's pages are cold again); M3's three times are
at the upper end of A's, but the ranges overlap and the cold state differs from run to run, so we do not claim
a difference. The phase 12 figure for this was 2.6–2.7 s. A restored thread's answer differs from a fresh
server's in the last bits on both builds (as before).

## 6. Accuracy

The model file is the same, so the builds should agree to rounding. Master rewrote the `depth_mix` kernel with a
different order of the float sums (from the dev PC session), so bit-identical output is not expected. We checked
with `tools/linuxpc/kld-builds.sh`: llama-perplexity, 8 chunks of 1,024 tokens of code, the second half of each
scored, reference = A's CPU path at `-ub 512`.

| Run (against A's CPU path, `-ub 512`) | Mean KLD | Max KLD | 99.9% KLD | Same top token | PPL |
|---|---|---|---|---|---|
| reference itself | | | | | 1.7932 |
| **control**: A's CPU path at `-ub 256` | 0.002924 ± 0.000180 | 0.4495 | 0.1045 | 98.80% | 1.7930 |
| A, GPU path (op offload) | 0.002866 ± 0.000179 | 0.3978 | 0.1308 | 98.85% | 1.7906 |
| M0 (plain master), CPU path | 0.002750 ± 0.000142 | 0.1776 | 0.1056 | 98.78% | 1.7948 |
| M3, CPU path | 0.002750 ± 0.000142 | 0.1776 | 0.1056 | 98.78% | 1.7948 |
| M3, GPU path | 0.003015 ± 0.000170 | 0.2744 | 0.1218 | 98.83% | 1.7938 |

**Master is at the noise floor.** The control, which only changes the batch size on the same build, is
0.0029; the master runs are 0.0028–0.0030, inside each other's error bars, and the perplexity differences (up
to 0.001) are smaller than their ± 0.0013. M0 and M3 on the CPU path give identical numbers, so our patches
do not change the arithmetic there. Nothing above the noise floor, so no accuracy finding. Limits: 8 chunks of
code only, the control's own noise is large (0.0029 is not small beside phase 13's file-versus-original 0.0039),
so a difference of a few 0.0001 would not show.

Greedy answers (`answers-compare.sh`, 7 prompts, 512 tokens, temperature 0): **7 of 7 differ between A and M3**,
at character 485, 0, 225, 296, 304, 620 and 17 of 1,458–1,913. Each build gives the same answers every time
(A against A, M3 against M3: identical hashes in all runs), so the difference is the build's. As expected from
a changed kernel order and no more than that: greedy answers diverge at the first near-tie. The KL numbers say
the distributions are the same to within noise. The threads benchmark's 11 answers also differ everywhere
between A and M3 and agree within each build.

## What it says

- **Plain master does not fit** the service's configuration: 6.8 GiB of compute buffer against a 3.7 GiB card.
  Without op offload it fits (up to 49k context at `-ub 1024`) but reads prompts at 36 t/s.
- **Master plus our copies and anchor patches matches b12865 plus five patches** on prompt reading (same to 1%),
  steps after generation, new threads (0.7 s), slot restore, and VRAM (8 MiB less), and generates **about 2–3%
  faster** (16.0 against 15.6 t/s at short context, 14.2–14.3 against 13.7–13.9 at 34k).
- **Both required patches are still required**; per-split copies is also open upstream as #33256 (the anchor is
  not). The read-ahead patch shows no steady-state effect on master; its one case, the first read after a start, showed no difference in five starts each.
- The output is not bit-identical to b12865, but is at the KL noise floor.

## Recommendation

**Stay on b12865 for now; moving to master is possible and would give about 2.5% more generation, nothing else.**
The gain is 0.4 t/s, in a service whose limits are physical (RAM bandwidth, PCIe), and the move costs: a rebase
to carry (three patches instead of five on a tree that moves daily, the copies patch overlapping #33256), all
answers changing (harmless per the KL check, but the owner's Zed threads would see different wording), and the
risk that a later master changes the buffer again (a card with 3.77 GiB has no room: plain master already needs
6.8 GiB, and the service runs at 3,657–3,665 MiB peak). If the owner wants the speed anyway: use M3 (`tools/linuxpc/build-master.sh m3 copies anchor readahead`, tree
in `~/src-master/m3`), change `ExecStart` only, keep the unit's flags, and keep a copy of b12865's tree for the
way back. If #33256 is merged upstream, the copies patch can go and the anchor patch is then the only one to
carry; that would be the better moment to move, and the anchor would need an upstream PR or to stay a local patch.

## Not measured

- The expert cache (`--moe-cache-mib`) on master: the service does not use it.
- A run of the owner's own traffic (Zed) on master; only the benchmark threads.
- Why master generates 2.5% faster, and whether it holds on other texts (the 7 prompts are code; the 34k run is
  one prompt). The laptop's 3–5% drift over the day is larger than the gain, so only same-hour pairs count.
- Long runs for M0 without offload beyond one pass (it is not a candidate); `bench-longgen.sh` for mca and mcr.
- KL on text other than code, at contexts longer than 1,024 tokens, or with the KV cache at q8_0 (the
  perplexity runs used the default KV type, as `kld-check.sh` does).
- A reboot or cold start of the real unit on master; these ran as separate servers started by the scripts.
- `test-backend-ops` or the upstream CI on the patches.

## Files

`tools/linuxpc/build-master.sh` (builds a master tree plus any of the patches), `bench-build-set.sh` (the phase 15 set
for one build), `kld-builds.sh` (cross-build KL with controls), `answers-compare.sh` (full greedy answers and
where they diverge). `BIN=` added to `bench-prefill-server.sh`, `bench-longgen.sh`, `kld-check.sh`,
`slot-persist-test.sh`, `probe-buffers.sh`; `CTX`/`CTXCP` to `slot-persist-test.sh`; `EXTRA` to
`bench-longgen.sh`; `bench_client.py` also records a hash of each full answer.
