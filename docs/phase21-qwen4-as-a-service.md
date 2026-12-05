# Phase 21: Qwen4 as a second service

2026-12-05, the 4 GB laptop. [Phase 20](phase20-qwen4-on-the-laptop.md) measured Qwen4-35B-A3B at 2 bits as a
bare server. This is the same file as a systemd service beside Inkling's, with the things an editor's agent
depends on checked: follow-up turns, new threads, tool calls, restarts. The laptop now has two services on
one port and a command to switch between them. Inkling is still the one that starts at boot.

## What was set up

- [`llama-qwen4.service`](../tools/linuxpc/llama-qwen4.service), on port 8080 like
  `llama-inkling.service`. It has `Conflicts=llama-inkling.service` and `After=` it, so starting either one
  stops the other first. The two cannot be in memory together.
- [`llm-switch.sh`](../tools/linuxpc/llm-switch.sh): `llm-switch.sh qwen4`, `llm-switch.sh inkling`, and
  with no argument what is running. Adding `boot` also makes that model the one that starts at boot.
- Each service keeps its own saved slot (`~/.local/share/llama-qwen4/slots`), through the same
  [`llama-inkling-slot.sh`](../tools/linuxpc/llama-inkling-slot.sh), which now takes the directory as a
  second argument.

The server line is phase 20's with the service's extras:

```
llama-server -m Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf --alias qwen4-35b-a3b \
  --host 0.0.0.0 --port 8080 -ngl 99 -fa on -c 40960 -np 1 -b 2048 -ub 1024 \
  -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 --load-mode mmap --lazy-mode on \
  --slot-save-path ~/.local/share/llama-qwen4/slots/ \
  -ot 'per_layer_token_embd=CPU,blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0' -cmoe
```

One correction to phase 20's line: llama.cpp master uses only the last `-ot` when there are several and
says so in a warning we had not read. The two overrides are now one comma-separated argument. Nothing
measured changed (the n-gram table stays on the SSD either way with `--lazy-mode on`).

## Which build: master with the anchor patch

Phase 20 used unpatched master. As a service that has one cost. Two agent threads that share an
11,170-token preamble (instructions and eight tool definitions), five turns in the first before the second
starts (`THREADS=5 bench-qwen4.sh`, which runs
[`bench_threads_client.py`](../tools/linuxpc/bench_threads_client.py)). Measured, one run each:

| Request | Plain master | Master + our three patches (`m3`) |
|---|---|---|
| A1, first read of the preamble | 11,195 tokens, 33.7 s | 11,195 tokens, 29.7 s |
| A2 to A5, follow-up turns (73 to 361 new tokens) | 1.3–2.1 s | 1.2–2.1 s |
| **B1, a new thread with the same preamble** | **11,192 tokens read again, 29.6 s** | **22 tokens, 0.4 s** |
| A6, back to the first thread (713 new tokens) | 2.6 s | 2.6 s |
| B2 | 1.6 s | 1.6 s |
| Generation during these | 26.1–27.1 t/s | 26.7–27.5 t/s |

It is what [phase 18](phase18-master-on-the-laptop.md) found with Inkling. Master makes a checkpoint at the
end of the preamble and then erases it two turns later as "too close to an earlier one", so the next new
thread reads the preamble again. Our anchor patch keeps that checkpoint. Qwen4 reads fast enough that the
cost is 30 s and not Inkling's 85, but an agent starts a new thread often and 0.4 s is better.

`m3` is the tree phase 18 built: master `59b716523` plus the per-split copies, anchor and read-ahead patches
(`build-master.sh m3 copies anchor readahead`). On Qwen4 the other two change nothing we can measure, and
nothing in the output:

| | Plain master | `m3` |
|---|---:|---:|
| Generation, 7 prompts, second pass | 28.4 t/s | 28.6 t/s |
| Reading a 12k-token prompt | 399, 403 t/s | 399, 403 t/s |
| Peak VRAM | 3,545 MiB | 3,545 MiB |
| Greedy answers the same as the other build's | | 7 of 7 |

So the service runs `m3`. An anchor-only build would do the same; `m3` was already there.

## Restarts and switching

Measured on the service, one run each.

| | |
|---|---|
| Slot file after an 11,385-token conversation | 420 MB, of which 3 checkpoints of 63 MiB each |
| Saving it on stop, restoring it on start | 0.40 s, 0.33–0.40 s |
| `systemctl restart llama-qwen4` until it answers | 8.8 s |
| Inkling to Qwen4 (`llm-switch.sh qwen4`) | 7–12 s |
| Qwen4 to Inkling | 12 s |
| The same thread after a restart | 25 tokens read, 11,170 reused, 2.3 s |
| The same thread after switching to Inkling and back | 25 tokens read, 11,170 reused, 1.9 s |
| Inkling's own slot after the switch | restored, 15,202 tokens |

The first answers after a switch are slower, because the other model's experts have pushed this one's out
of the page cache: 19.9 and 20.6 t/s for the first answer, 23.4 and 24.6 for the second, then the usual
26 to 28. A switch reads about 10 GB back from the NVMe in its first few answers.

## Tool calls

[`toolcall_check.py`](../tools/linuxpc/toolcall_check.py), streamed as an editor streams, four tools
defined: a question that needs a file must come back as a `read_file` call with a JSON argument; the file
sent back as the tool result must be used in the answer; a question that needs two files must ask for both.
All three passed, twice (the two-file question got both calls in one reply). In the run we timed, the
first token of a follow-up came after 0.9 to 1.5 s.

The server answers whatever model name the request carries, so an editor entry named for Inkling still
works while Qwen4 is loaded. A second entry is only there so the editor shows the right name.

## Speculative decoding does not fit

Qwen4's last block predicts the next tokens, and `--spec-type draft-mtp` uses it to draft ahead. On this
card, measured:

- With layer 0's experts on the GPU, as the service runs: the server does not start. The draft context
  needs another 280 MiB of VRAM and the allocation fails.
- With no experts on the GPU: it starts at 3,741 MiB of 3,770, generates the first two answers at 17.5 and
  20.2 t/s with 39% of the drafted tokens accepted, and dies of CUDA out-of-memory in the third. The same
  two prompts in a first pass without drafting ran at 23.5 and 27.5 t/s (that run had layer 0 on the GPU).

It is off, and on 4 GB it will stay off unless the context shrinks.

## Not measured

- A day of real use from the editor, which is the reason for the second service. Nothing here says how
  Qwen4's 2-bit file holds up over a long agent session against Inkling's 4-bit one.
- Long threads near the 40,960-token limit as a service (phase 20 read 38k tokens and generated at 34k on
  the bare server, plain build).
- Sleep and wake, and a cold boot into Qwen4 (it is not the boot default).
- A smaller context that would leave room for speculative decoding.

## To repeat

```bash
bash ~/moe-bench/get-qwen4.sh                                 # the model, 27.7 GB
bash ~/moe-bench/build-master.sh m3 copies anchor readahead   # ~/src-master/m3/build/bin
mkdir -p ~/.local/share/llama-qwen4/slots
cp tools/linuxpc/{llama-inkling-slot.sh,llm-switch.sh,toolcall_check.py} ~/moe-bench/
sudo cp tools/linuxpc/llama-qwen4.service /etc/systemd/system/ && sudo systemctl daemon-reload
bash ~/moe-bench/llm-switch.sh qwen4                          # stops Inkling, starts Qwen4
python3 ~/moe-bench/toolcall_check.py 8080
python3 ~/moe-bench/bench_threads_client.py 8080 ~/moe-bench/preamble-source.md /tmp/threads.json 3
bash ~/moe-bench/llm-switch.sh inkling                        # back
```

The comparison of builds, with the service stopped:

```bash
for b in plain m3; do
  BIN=~/src-master/$b/build/bin CTX=40960 SIZES=12000 THREADS=5 bash ~/moe-bench/bench-qwen4.sh svc-$b \
    -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 --cache-ram 0 -ctxcp 3 \
    -ot 'blk\.(0)\.ffn_(gate|up|down)_exps\.weight=CUDA0'
done
```
