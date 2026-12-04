# Upstream: server : keep the context checkpoint at the first user message when pruning

Not submitted. Branch `up/server-anchor-checkpoint` (one commit on llama.cpp master `59b716523`, 2026-12-03),
patch `patches/master-59b716523/0001-server-keep-the-context-checkpoint-at-the-first-user.patch`.

## Notes for the owner (not for the PR)

- **The effect on current master is much smaller than in phase 12.** Upstream changed checkpointing since
  b12865 (checkpoints at user-message starts, `checkpoint_min_step` 8192, "evict only when the list is
  full"). In the same 8-turn test master now re-reads **511** tokens for the new thread (B1), not 1,023 or
  12,600, and takes 2.7 s; with the patch it reads 15 and takes 1.4-1.7 s. A real gain, but about 1-1.5 s
  per new thread on this PC (the 4 GB laptop reads prompts about 4x slower, so maybe 5 s there; not measured).
  The patch is also now a policy change in server code, which maintainers may want discussed first.
- **Outputs are not identical.** Requests A1-A8 give the same answer on master and with the patch; B1, A9
  and B2 differ, because the state is restored from a different checkpoint and the tokens in between are
  processed in different batches (different rounding, greedy output diverges). Phase 12 said "every answer
  identical" for a different comparison (with and without the read-ahead patch). This is not an accuracy
  regression by itself (both are valid computations), but your rule 1 says to report it.
- No duplicate PR found by search, but GitHub's search limit stopped me before all queries ran, and the
  search is keyword based. Re-check before posting.
- No unit test added. A test would need a new `ctx_checkpoints` option in `tools/server/tests/utils.py` and
  a SWA test model; I did not write one. Say so in the PR if a reviewer asks, or write it.
- Rebase: applies to master cleanly; `server-context.cpp` changed in four upstream commits, none in the touched
  functions. The new `first_user_message_pos()` sits beside `last_user_message_pos()` in `common/chat.h`.
- AGENTS.md: review the diff with `skills/code-review/SKILL.md` yourself before pushing; I did not run it
  as a skill, only read its checklists.

## PR text

Title: `server : keep the context checkpoint at the first user message when pruning`

```markdown
## Overview

For SWA models a request that diverges from the cached prompt can only roll back to a context checkpoint. Agents start every conversation with the same system prompt and tool list, so the checkpoint at the first user message is where a new conversation resumes, but pruning of a full checkpoint list could drop it. A checkpoint created at the first user message is now marked as an anchor: the too-close pruning skips it, and the oldest-first eviction takes the oldest checkpoint that is not an anchor.

In an 8-turn test with a 12.8k-token shared prompt, `-ctxcp 6`, a new thread after 8 turns of the first one re-reads 15 tokens instead of 511 (1.4-1.7 s instead of 2.7 s).

## Additional information

`common_prompt_checkpoint` gets a `bool anchor`, `common_chat_msg_spans` gets `first_user_message_pos()`, and `create_checkpoint` takes an `anchor` argument. A checkpoint that replaces one at the same position keeps the anchor mark. If every checkpoint is an anchor, the oldest is evicted as before. The log line of a created checkpoint says ", anchor".

<details>
<summary>Measurements</summary>

RTX 3070 Ti Laptop GPU (8 GB), Intel i9-12900H, 24 GB RAM, Linux (WSL2), CUDA build of master 59b716523. Inkling-2-Mini-UD-Q2_K_XL (SWA), `llama-server -ngl 99 -fa on -c 20480 -np 1 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -cmoe -ctxcp 6`. Two threads share a 12.8k-token system prompt and 8 tool definitions; thread A runs 8 turns, then thread B starts (B1), then A9, then B2. Order master, patch, patch, master. Tokens read for a request (the rest was reused):

| request | master (2 runs) | with this change (2 runs) |
|---|---:|---:|
| A1 (first, cold) | 12810 | 12810 |
| A2-A8 | 19-58 each | same |
| B1 (new thread) | 511, 511 (2.7 s, 2.7 s) | 15, 15 (1.4 s, 1.7 s) |
| A9 | 278 | 278 |
| B2 | 156, 156 | 160, 160 |

Answers of A1-A8 are identical across the four runs. B1, A9 and B2 differ between master and the patch (the state comes from a different checkpoint and the tokens in between are processed in other batches); the two master runs agree with each other, and so do the two patched runs.

</details>

<details>
<summary>Tests</summary>

Server unit tests `tools/server/tests/unit/test_completion.py` and `test_slot_save.py` with the checkpoint, slot-restore and SWA cases (16 tests) pass on this branch. `test-llama-archs` passes (441 of 441, 3 runs). I did not add a test for the anchor. Not tested: models other than Inkling-2-Mini, several slots, `--cache-ram`, slot save and restore of an anchor (the mark is not saved: a restored checkpoint is not an anchor), mmproj models.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. The code, the benchmark scripts and this description were written with Claude (Anthropic) and the benchmarks were run on my machine. [owner: say here what you reviewed yourself]

_Written with Claude Sonnet 5.5_
```

## Measured and not measured

Measured (`tools/upstream/anchor-ab.sh`): the table, the answer comparison, the 16 server tests. Inferred from
reading the code: "a restored checkpoint is not an anchor" (the flag is not in the slot-save format; I did
not test it), and "if every checkpoint is an anchor the oldest is evicted".
