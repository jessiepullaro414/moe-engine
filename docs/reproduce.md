# Repeating the Inkling 2 Mini setup

Everything needed to rebuild the server we ended up with in phases 8–12: Inkling 2 Mini UD-IQ4_XS
on a laptop with a 4 GB GPU, served to a coding editor. Every setting is listed with what it does
and where it was measured. The files named here are in this repo.

## What we ran it on

- GPU: NVIDIA RTX A2000 Laptop GPU, 4 GB (about 3.7 GB usable), PCIe 4.0 x8, driver 595.
- CPU: Intel Core i7-11850H, 8 cores, AVX-512. RAM: 14 GiB (DDR4, two channels).
- Storage: NVMe; the model sits on LUKS2 + LVM (device-mapper), which is why the read-ahead
  setting below exists.
- OS: Pop!_OS 26.04, kernel 7.2. Its defaults left alone: swappiness 180 with zram swap.

On other hardware the numbers will differ, and the GPU-layer placement in step 5 is sized for 4 GB.

## 1. Packages

```
sudo apt install nvidia-cuda-toolkit cmake ninja-build ccache g++-13 git curl python3
```

The distro's CUDA toolkit is 12.4; its compiler needs g++-13 as the host compiler (the system's gcc
is 15). Installing it left the 595 driver alone. For profiling only: `linux-tools-$(uname -r)`
(perf) and `nsight-systems` (see `tools/linuxpc/profile-kernels.sh` for its quirk).

## 2. The model

```
bash tools/linuxpc/get-inkling.sh
```

Downloads `Inkling-2-Mini-UD-IQ4_XS.gguf` (15.7 GB) and `Inkling-2-Mini-UD-Q2_K_XL.gguf` (9.1 GB)
from `unsloth/Inkling-2-Mini-GGUF` on Hugging Face to `~/models/inkling-2-mini` and checks:

| File | SHA-256 |
|---|---|
| UD-IQ4_XS | `374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163` |
| UD-Q2_K_XL | `b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1` |
| UD-Q8_K_XL (optional: the original weights, as an accuracy reference) | `2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68` |

## 3. Build llama.cpp

```
bash tools/linuxpc/build-native.sh
```

Clones llama.cpp at release **b12865** (`a346a49`) into `~/src/llama.cpp`, applies six patches from
`patches/` with `git am`, in this order, and builds `llama-server` and `llama-bench` for this CPU
(`GGML_NATIVE=ON`) and GPU (`CMAKE_CUDA_ARCHITECTURES=86`). About 7 minutes on 8 cores.

| Patch | What it does | Needed for | Measured in |
|---|---|---|---|
| `moe-cache-keep-the-expert-biases-…` | keeps gpt-oss's expert biases on the GPU with the MoE cache | gpt-oss with `--moe-cache-mib`; harmless here | [phase 7](phase7-engine-patches.md) |
| `moe-cache-share-the-slots-of-looped-layers-…` | looped layers share MoE cache slots | Inkling with `--moe-cache-mib`; harmless here | [phase 8](phase8-inkling-linuxpc.md) |
| `ggml-backend-give-each-split-its-own-copy-…` | a fresh GPU copy of a reused offloaded weight per split | **required**: without it, GPU prompt reading wants a 6.8 GB buffer | [phase 10](phase10-prompt-reading.md) |
| `server-keep-the-context-checkpoint-at-the-first-user…` | keeps the checkpoint at the first user message when pruning | a new agent thread starting in ~1 s after many turns | [phase 12](phase12-generation.md) |
| `ggml-backend-read-ahead-the-host-weights-…` | `madvise(WILLNEED)` on the weights two splits ahead | faster prompts after long generation (likely, p ≈ 0.07) | [phase 12](phase12-generation.md) |
| `ggml-cuda-fewer-waits-for-memory-in-the-Inkling-2-de…` | `depth_mix` reads its inputs once per block instead of once per sum | 0.95 ms less per generated token, bit-identical output | [phase 17](phase17-looped-layer-kernels.md) |

The experimental `moe-cache-experimental-device-side-lookups-…` patch is not applied.

`SRC=/other/dir bash tools/linuxpc/build-native.sh` builds a separate copy;
`tools/linuxpc/repro-check.sh` does that and checks it answers exactly like the service's build.

## 4. System setting: read-ahead

```
sudo cp tools/linuxpc/61-moe-readahead.rules /etc/udev/rules.d/
sudo udevadm control --reload
sudo udevadm trigger --action=change --subsystem-match=block --sysname-match='dm-*'
cat /sys/block/dm-*/queue/read_ahead_kb      # 2048
```

Raises read-ahead on the device-mapper volumes from 128 KB to 2 MB: cold reads of the model
through LUKS went from 1.07 to 2.78 GB/s, and the first prompts after a restart from ~20 to ~130
tokens a second ([phase 10](phase10-prompt-reading.md)). If the model sits on a plain partition
instead, the same `read_ahead_kb` applies to that disk; we didn't measure that case.

Then the kernel's memory reserves, so more of the RAM holds experts
([phase 14](phase14-ram-headroom.md)):

```
sudo cp tools/linuxpc/99-moe-memory.conf /etc/sysctl.d/
sudo sysctl -p /etc/sysctl.d/99-moe-memory.conf
```

It sets `vm.watermark_scale_factor = 10` (Pop!_OS ships 125) and `vm.min_free_kbytes = 67584`: NVMe
reads while generating fell from 3–5 GB per benchmark pass to under 1 GB. Don't use `sysctl --system`
for this on Pop!_OS: it also resets `vm.swappiness` to 10 until the next boot.

Optional, and what we run: no desktop session, since the laptop is only a server. It freed ~180 MiB
(`free`'s available figure, 13,420 → 13,601 MiB).

```
sudo systemctl set-default multi-user.target      # undo: sudo systemctl set-default graphical.target
sudo systemctl stop cosmic-greeter cosmic-greeter-daemon
```

Nothing else at system level is needed. The 10 GiB memlock limit in
`/etc/security/limits.d/90-moe-memlock.conf` was only for the `moe-pin` experiment of
[phase 9](phase9-ram-tier.md), which isn't used.

## 5. The service

```
mkdir -p ~/moe-bench ~/.local/share/llama-inkling/slots
cp tools/linuxpc/llama-inkling-slot.sh ~/moe-bench/ && chmod +x ~/moe-bench/llama-inkling-slot.sh
sudo cp tools/linuxpc/llama-inkling.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now llama-inkling
```

The unit and the hook use `/home/base/...` and `User=base`; change them for another user. Every
setting in [`llama-inkling.service`](../tools/linuxpc/llama-inkling.service):

| Setting | What it does | Why | Measured in |
|---|---|---|---|
| `-ngl 99` | all non-expert weights on the GPU | | [phase 8](phase8-inkling-linuxpc.md) |
| `-cmoe` | expert weights in system memory (memory-mapped) | 13 GiB of experts don't fit in 4 GB | phase 8 |
| `-ot 'blk\.(6)\.ffn_(gate_up\|down)_exps\.(weight\|scale)=CUDA0'` | looped layer 6's experts on the GPU | a looped layer's experts are used 3× a token; one fits next to a 32k context | [phase 8](phase8-inkling-linuxpc.md), [phase 11](phase11-copies-and-turns.md) |
| `-fa on` | flash attention | | |
| `-c 40960`, `-np 1` | 40,960 tokens of context, one slot | Zed's agent sends ~13k tokens up front and threads fill quickly; the most that leaves ~100 MiB of VRAM spare | phase 11, [phase 14](phase14-ram-headroom.md) |
| `-ctk q8_0 -ctv q8_0` | 8-bit KV cache | fits 32k in 4 GB; +0.27% perplexity in our KL check | phase 11 |
| `-b 2048 -ub 1024` | prompts read in 1,024-token batches, experts copied to the GPU (op offload, the default) | ~170 t/s instead of ~44; needs patch 3 | [phase 10](phase10-prompt-reading.md) |
| `GGML_OP_OFFLOAD_MIN_BATCH=192` (environment) | batches under 192 tokens stay on the CPU | copying every expert costs ~4.6 s however few tokens; break-even ~175 | phase 11 |
| `--cache-ram 0` | no in-RAM prompt cache | it took the RAM the experts need: 4.8 → 13.4 t/s | [phase 9](phase9-ram-tier.md) |
| `-ctxcp 3` | 3 context checkpoints (89 MiB each) | later turns and new threads read only their new tokens; with the anchor patch 3 do what 6 did, in half the RAM | phase 11, [phase 12](phase12-generation.md), [phase 14](phase14-ram-headroom.md) |
| `--slot-save-path` + `ExecStop`/`ExecStartPost` hooks | slot saved on stop, restored on start | a new thread after a restart: 2.6 s instead of 158 s | phase 12 |
| `--host 0.0.0.0 --port 8080 --alias inkling-2-mini` | OpenAI-compatible API on the home network | | |
| threads: default (8) | | 12 and 16 were slower | phase 12 |

Tried and not used: `--no-op-offload` (phase 8's way to fit 4 GB, superseded by patch 3), `-ub 2048`
(faster long prompts, slower generation), the MoE cache (`--moe-cache-mib`, also with
`--moe-cache-cpu-share 0.99`: 12% faster generation at short context, slower agent steps at long context), locking hot
experts in RAM (`moe-pin`), speculative decoding (`--spec-type ngram-*`), more threads.

## 6. An editor

Zed (`settings.json`), with the server's address:

```jsonc
"language_models": {
  "llama.cpp": {
    "api_url": "http://SERVER:8080",
    "auto_discover": false,
    "available_models": [
      { "name": "inkling-2-mini", "display_name": "Inkling 2 Mini", "max_tokens": 38912,
        "supports_tools": true, "supports_images": false }
    ]
  }
},
"agent": { "default_model": { "provider": "llama.cpp", "model": "inkling-2-mini" } }
```

No API key: the server has none. `max_tokens` is the server's context less 2,048, so a thread Zed counts
as full still leaves room for the reply. Zed compacts threads automatically only for models with 80,000
tokens or more; below that, type `/compact` before a thread fills, or start a new one. Inkling reasons before it answers, so leave room in `max_tokens`.

## 6b. A second model on the same port: Qwen4-35B-A3B

Optional. The 2-bit Qwen4 file runs on the same laptop at about twice Inkling's speed
([phase 20](phase20-qwen4-on-the-laptop.md)) and is set up as a second service that takes Inkling's place
while it runs ([phase 21](phase21-qwen4-as-a-service.md)). Only one of the two fits in memory.

```bash
bash ~/moe-bench/get-qwen4.sh                                 # 27.7 GB from unsloth/Qwen4-35B-A3B-GGUF, checks both SHA-256s
bash ~/moe-bench/build-master.sh m3 copies anchor readahead   # llama.cpp master 59b716523 + three of our patches
mkdir -p ~/.local/share/llama-qwen4/slots
cp tools/linuxpc/llm-switch.sh ~/moe-bench/ && chmod +x ~/moe-bench/llm-switch.sh
sudo cp tools/linuxpc/llama-qwen4.service /etc/systemd/system/ && sudo systemctl daemon-reload
bash ~/moe-bench/llm-switch.sh qwen4       # stops Inkling, starts Qwen4, about 10 s
bash ~/moe-bench/llm-switch.sh inkling     # back
bash ~/moe-bench/llm-switch.sh             # which one is running and which starts at boot
```

| Setting in [`llama-qwen4.service`](../tools/linuxpc/llama-qwen4.service) | Why | Measured in |
|---|---|---|
| the `m3` build, not the Inkling service's | Qwen4 needs llama.cpp master; the anchor patch makes a new thread start in 0.4 s instead of re-reading the preamble (30 s) | phase 21 |
| `--load-mode mmap --lazy-mode on`, `per_layer_token_embd=CPU` | the 11.5 GB n-gram table is read from the SSD row by row and never loaded | phase 20 |
| `-c 81920` | Zed auto-compacts only models with a window of 80,000 tokens or more | phase 21 |
| `-ub 512`, no expert layer on the GPU (no `blk.0` override) | the only way 81,920 tokens fit in 4 GB: peak 3,751 MiB; prompts read at ~250 t/s instead of ~400, generation unchanged | phase 21 |
| `Conflicts=` and `After=llama-inkling.service` | starting one service stops the other first | phase 21 |
| its own `--slot-save-path` | each model keeps its conversation across restarts and switches | phase 21 |
| no `--spec-type draft-mtp` | 280 MiB short of VRAM, or out of memory after two answers | phase 21 |

The rest (the 8-bit KV cache, `-b 2048`, `--cache-ram 0`, `-ctxcp 3`) is the Inkling service's.
In the editor, add a second model entry (`"name": "qwen4-35b-a3b"`) beside Inkling's with
`"max_tokens": 80000`, which turns on Zed's auto-compaction (the `agent.auto_compact.threshold` setting, 60%
here, compacts at 48,000). The server answers with whichever model is loaded whatever name the request
carries, so pick the entry that matches the loaded model: the Qwen4 entry with Inkling loaded would let a
thread grow past Inkling's 40,960. Check it with `python3 ~/moe-bench/toolcall_check.py 8080` and
`python3 ~/moe-bench/compaction_check.py 8080 ~/moe-bench/long-source.cpp 50000`.

## 7. Checking it

| Check | Script (in `tools/linuxpc/`) | What we got |
|---|---|---|
| Same build as ours | `repro-check.sh` | 2026-12-02: a fresh build from GitHub in 6 m 45 s, the same source as the service's, and identical greedy answers to a 159-token prompt (CPU route) and a 3,239-token one (GPU route) |
| Prompt reading | `bench-prefill-server.sh` with `CTX=40960 SIZES=4096,12000,38000 GENREPS=2` (`SRC` = a long source file) | 154–156 t/s at 12k, 146–147 at 38k |
| Generation | the same script (7 coding prompts) | 15.5 t/s short context, 14.8–15.0 at 13k, 13.6–13.9 at 34k (`bench-longgen.sh`), before the kernel patch; with it 15.2–15.6 short and 14.0–14.1 at 34k in a same-day A/B ([phase 17](phase17-looped-layer-kernels.md)) |
| New agent threads | `CTX=40960 ATURNS=8 bench-threads.sh NAME --cache-ram 0 -ctxcp 3` | second thread 0.7 s |
| Prompt steps after generation | `CTX=40960 bench-churn.sh NAME` (`LONG=1` for a 12k-token prefix) | 6–7 s (the first step after a start 8–9 s); 6.7–6.9 s with `LONG=1` |
| Output unchanged by GPU prompt reading | `kld-check.sh` | KL at the CPU path's own noise level |
| How close the file is to the original weights | `kld-variants.sh UD-IQ4_XS.gguf` (needs UD-Q8_K_XL) | KLD 0.0039 against a 0.0025 noise floor ([phase 13](phase13-how-close-is-q4.md)) |
| After a restart | `slot-persist-test.sh` | new thread 2.6–2.7 s |

These scripts stop the service while they run and start it again. Numbers measured 2026-12-03, two rounds: [phase 15](phase15-service-as-it-runs.md).
