# Phase 27: no tool calls when the request allows none

2026-12-17, the 4 GB laptop and Qwen4-35B-A3B UD-Q2_K_XL as in [phase 26](phase26-unpacking-for-the-tiles.md). When a
thread gets too long, Zed asks the model for a summary of it, with the tools still in the request and `tool_choice` set
to none. Sometimes the model answered with tool calls written out as text, and an editor would keep that as the summary.
A small patch to the server stops it. In the service since 2026-12-20.

## Why it happens

With `tool_choice` none llama.cpp leaves the tools in the prompt and stops looking for calls in the reply. Nothing tells
the model that calls are off, so it can still start one, and the text goes out as it is. Taking the tools out of the
prompt would be no good here: the prompt would differ from its first lines on, and a 74,854-token thread would be read
again, 4.7 minutes.

## The patch

In this model `<tool_call>` is one token. The patch (`notools`, 21 lines and a test) lets a chat format name tokens that
must not be generated. Qwen's names `<tool_call>` when there are tools and `tool_choice` is none, and the sampler gives it
no chance. A marker made of several tokens is skipped, because banning its pieces would ban ordinary text. Only the
format Qwen's models use is done. The prompt doesn't change, so the cache still matches.

## Measured

The 74,854-token test thread of phase 26, same seeds, the same saved slot:

| | Without | With |
|---|---:|---:|
| Seeds 1 to 20 that give a summary | 18 | 20 |
| Of those 18, replies that are the same bytes | | 18 |
| The two that failed (15 and 16), length of the reply | 248, 273 characters | 5,359, 3,587 |
| Seeds 21 to 30 that give a summary | not run | 10 |

The reply to seed 15 opens with a few stray lines, a wish to search first and the `grep` it would have run, before the
summary.

- **Calls still work.** `none_auto.py` asks for a file with `tool_choice` none and auto in turn, ten seeds, half of them
  streamed. Ten times none gave no call, ten times auto gave one, so the ban doesn't stay behind in the slot. A bias of +100
  on the token from the request doesn't lift it.
- **Edits.** 8 of 8 right, at the speeds of phase 26.
- **llama.cpp's tests** for chat formats pass, with a new one for this.

## In the service

2026-12-20: `llama-qwen4.service` runs build m7. Only the path of the binary changed; a slot saved by m6 loads in m7,
so the thread saved at the stop was back after the start. Since 2026-12-18 the service also loads the model's vision
projector (`--mmproj`, kept in host RAM), which the test above ran without. Checked on the running service:

- Seeds 15, 16 and 1 on the 74,854-token thread: three summaries, the same bytes as in the test above. Read from
  nothing at 252 and 262 tokens/s.
- `none_auto.py`: ten times none with no call, ten times auto with one, nothing bad.
- 8 of 8 edits and the question right: 39.2 to 44.4 tokens/s short, 33.7 to 40.3 behind 30,000 tokens, 32.0 for the
  question.
- No restart by systemd, no out-of-memory line in the log.

The way back is the unit as it was, kept beside it as `llama-qwen4.service.bak-before-notools-20261220`.

## What it can't do

A model that wants a tool and may not call one still has to say something. Asked to read a file with no tools allowed, it
wrote that it would read it now, or that it has no such tool. That is right for a summary, where the answer is in the
thread, and no help for a request that does need the tool.

## Not measured

- Zed itself. The request is Zed's, sent by `compaction_check.py`.
- Inkling, whose format is another one.

## To repeat it

```
bash build-master.sh m7 copies anchor readahead rollback tiles unpack notools
SEED=15 python3 compaction_check.py 8080 long-source.cpp 74000     # fails on m6, passes on m7
python3 none_auto.py 8080
```
