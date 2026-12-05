# Adaptive MoE Inference Engine

## 1. Objective

Develop a hardware-aware, workload-aware inference engine for running large mixture-of-experts (MoE) language models on modest hardware, emphasizing agentic software development. Improve inference throughput and reduce data movement without changing model weights, router decisions, or available experts.

Start with existing hardware and scale automatically as resources increase. Use conventional statistical learning before considering a separate predictive neural network.

## 2. Development platform

| Component | Configuration |
|---|---|
| Laptop | Mobile workstation (model left out) |
| GPU | Presumed NVIDIA RTX A2000 Laptop GPU, 4 GB VRAM; verify |
| RAM | 16 GB currently; 32 GB additional ordered, potentially 48 GB total |
| Storage | 1 TB older NVMe SSD |
| OS | Pop!_OS Linux; no distro change required |
| Baseline | Existing Ollama installation and unmodified llama.cpp |
| Initial model | GPT-OSS 20B, native MXFP4 |
| Implementation | C++, CUDA, CMake, Ninja |
| Analysis | Python |

Verify hardware and software before selecting build options:

```bash
nvidia-smi
nvcc --version
uname -a
cat /etc/os-release
free -h
lscpu
lsblk -o NAME,SIZE,MODEL,TRAN
```

The CUDA toolkit may need installation even if the NVIDIA driver is already working. Do not assume the RAM upgrade is installed or that the GPU identification is correct.

## 3. Architecture

```mermaid
flowchart TD
    A[Agentic coding client] --> B[Inference engine]
    B --> C[Original expert router]
    C --> D[Adaptive expert memory manager]
    D --> E[VRAM: hot experts]
    D --> F[RAM: warm experts]
    D --> G[SSD: complete model]
    D <--> H[Persistent usage profiles]
    D <--> I[Hardware profiler]
    E --> J[Expert computation]
    F --> J
    G --> J
```

The router remains authoritative. Predictions affect residency and scheduling only. On a prediction miss, load the required expert or execute it using a supported CPU fallback. Never substitute a different expert merely because it is cached.

Keep attention weights, router weights, KV cache and temporary buffers within an explicit memory budget. Cache expert tensors using a key containing model identity, layer, expert ID and tensor representation. Treat the SSD model as immutable backing storage; account for the Linux page cache when measuring RAM and disk traffic.

GPT-OSS 20B has 24 layers and 32 experts per layer, selecting four per token per layer. Individual quantized experts are on the order of tens of megabytes; measure actual tensor sizes rather than relying on estimates. The active experts need not all reside in VRAM simultaneously.

## 4. Development roadmap

### Phase 1 — Source investigation and build

- Evaluate upstream llama.cpp, ik_llama.cpp, and candidate three-tier expert-caching forks discussed earlier, including the Lidenburg candidate.
- Verify repository availability, licenses, recent commits, GPT-OSS support, CUDA compatibility and actual cache implementation. Earlier claims about fork capabilities and command-line flags are not independently verified in this document.
- Pin an exact commit and preserve an unmodified baseline build.
- Locate GGUF loading, MoE router/top-k operations, expert matrix multiplication, backend allocation and graph scheduling.
- Build a CUDA-enabled version using CMake and Ninja; run a smoke test.

**Exit criterion:** Reproducible build and successful inference on the laptop.

### Phase 2 — Baseline and hardware profiling

- Compare Ollama and unmodified llama.cpp using equivalent model files, prompts, context lengths and generation settings.
- Measure prompt processing and generation separately, time to first token, RAM/VRAM, disk reads, GPU utilization and CPU-to-GPU transfer bandwidth.
- Measure NVMe throughput at expert-sized reads, including random access and different queue depths. Use a safe read-only benchmark or dedicated temporary test file, never destructive raw-device writes.
- Test cold and warm caches separately. Record driver, build commit, quantization, power mode and thermal conditions.
- With 16 GB RAM, use smaller models or conservative context sizes if necessary. After upgrading, isolate GPU caching with the entire GPT-OSS model resident in RAM.

**Exit criterion:** Repeatable benchmark report and measured memory budgets.

### Phase 3 — Expert activation instrumentation

Add optional, buffered tracing around expert selection and execution. Avoid synchronous per-token disk logging or unnecessary GPU synchronization. Measure instrumentation overhead.

Suggested trace fields:

```text
run_id, phase, token_index, layer_index, expert_id, routing_score,
expert_bytes, residency_before, transfer_bytes, transfer_time_us,
compute_time_us, cache_hit, prefetch_hit
```

Use JSONL, binary traces or Parquet after conversion. Distinguish prompt prefill from autoregressive decoding. Capture batched routing correctly. Avoid storing private source code or raw prompts by default.

**Exit criterion:** Validated traces for representative prompts, with tracing disabled by default.

### Phase 4 — Workload profiling and offline simulation

Collect traces for code generation, debugging, refactoring, unit tests, architecture planning, repository analysis and tool calling. Include noncoding control workloads. Separate training/profile tasks from held-out evaluation tasks by repository or task family.

Analyze per-layer expert frequency, reuse distance, activation entropy, temporal locality and cross-layer conditional probabilities. Determine whether coding-specific profiles outperform generic profiles on unseen coding tasks.

Implement a Python cache simulator with byte-based VRAM and RAM budgets. Compare LRU, LFU, decayed LFU, static frequency profiles, adaptive policies and an offline oracle as an upper bound. Simulate prefetch costs, evictions and transfer contention. Sweep cache capacities and include artificially restricted RAM to emulate larger models.

**Exit criterion:** Evidence of meaningful reductions in transferred bytes or estimated stall time on held-out traces. If coding-specific profiles provide no benefit, retain a generic adaptive policy.

### Phase 5 — Adaptive expert cache

Extend an existing implementation where practical. Provide explicit residency tracking, byte-based budgets, in-flight transfer deduplication, safe eviction and fallback handling. Use reference counts or CUDA events to prevent eviction while an expert is executing.

Start with LRU, then compare frequency-based and workload-weighted policies. Keep demand loading higher priority than speculative prefetching. Use bounded pinned host buffers and avoid unbounded allocations.

**Exit criterion:** End-to-end improvement over the best available baseline without missing experts or memory corruption.

### Phase 6 — Predictive prefetching

Start with simple conditional probability tables:

- Predict the next layer's experts from the current layer's selected experts.
- Predict the next token's expert set from recent tokens at the same layer.
- Combine predictions with per-layer workload frequency and recency.

Use asynchronous CUDA transfers and streams to overlap computation and movement. Evaluate mmap, madvise and, where beneficial, io_uring for SSD access. Benchmark against the existing Linux page cache before implementing a custom disk cache.

Limit speculative bandwidth and memory use. Track useful prefetches, late prefetches, wasted transfers and cache pollution. Consider a small predictive neural network only if statistical methods are insufficient and the expected savings exceed its overhead.

**Exit criterion:** Measured wall-clock improvement, not just improved prediction accuracy.

### Phase 7 — Persistent learning and hardware adaptation

Save versioned, model-specific expert statistics across sessions. Include model hash, architecture, quantization, schema version and workload profile. Use atomic writes and provide reset/disable controls. Decay old observations so the engine adapts to changing workloads.

Automatically detect usable VRAM, RAM, storage bandwidth and transfer performance. Reserve headroom for the OS, KV cache and computation. Re-evaluate budgets when context size or hardware changes. Provide manual overrides and a safe fallback policy.

**Exit criterion:** The same engine adapts to different memory budgets without source changes.

### Phase 8 — Scaling and agentic integration

Test larger supported MoE models, including Kimi-family and MiniMax-family candidates, after verifying architecture support, quantization availability, disk capacity and licensing. Large models may remain impractically slow on this hardware even if they fit on SSD.

Expose or retain an OpenAI-compatible API for coding agents. Validate tool calling, structured output, streaming, long-context behavior and multi-turn repository workflows. Test concurrent requests only after single-request correctness and performance are established.

**Exit criterion:** A usable local coding-agent backend with documented hardware limits.

## 5. Evaluation metrics

| Metric | Goal |
|---|---|
| Decode tokens/sec | Increase |
| Prefill tokens/sec | Maintain or increase |
| Time to first token | Reduce or maintain |
| VRAM/RAM cache hit rate | Increase |
| SSD and PCIe bytes per token | Reduce |
| GPU idle/stall time | Reduce |
| Useful prefetch rate | Increase |
| Peak RAM/VRAM | Stay within configured budgets |
| Coding task success | Preserve |
| Maximum practical model size | Increase |

Validate correctness with fixed prompts, deterministic settings where possible, router trace comparisons and logits within numerical tolerance. Also run coding tests with executable unit tests. Different kernels may produce small floating-point differences; do not promise bit-identical output across backends.

Report medians and variability over repeated runs. Compare against the strongest existing caching baseline, not only an intentionally slow configuration.

## 6. Suggested repository organization

```text
project/
  engine/           # Pinned llama.cpp fork or submodule
  tools/            # Hardware probes and trace collection
  analysis/         # Python profiling and cache simulation
  benchmarks/       # Workloads and reproducible benchmark scripts
  tests/            # Correctness and cache lifecycle tests
  docs/             # Architecture and experimental results
```

This is a proposed organization, not an existing repository.

## 7. First development session checklist

- [ ] Confirm GPU, VRAM, RAM, CPU, SSD and Linux versions.
- [ ] Verify CUDA toolkit and compiler compatibility.
- [ ] Inspect candidate repositories and select a pinned baseline.
- [ ] Compile and run a CUDA-enabled inference engine.
- [ ] Benchmark existing Ollama and the baseline engine.
- [ ] Locate the MoE routing and expert execution operations.
- [ ] Add minimal optional expert activation tracing.
- [ ] Collect a small set of coding and noncoding traces.
- [ ] Build a Python LRU/LFU simulator and compare initial results.

## 8. Key risks and open questions

- Are coding expert activations sufficiently predictable on unseen tasks?
- Does prefetching save more time than it costs in bandwidth and cache pollution?
- Can the selected engine dynamically manage expert tensors without major graph-scheduling changes?
- How much VRAM remains after attention, KV cache and runtime allocations?
- Is CPU execution faster than GPU transfer for some cache misses?
- How much SSD traffic is unavoidable for models larger than RAM?

For a rough bandwidth ceiling, divide measured effective transfer bandwidth by uncached bytes required per generated token. This ignores compute and latency, so actual throughput may be lower. Capacity alone does not establish practical inference speed.

**Primary research milestone:** Demonstrate that expert activation profiling and adaptive caching materially improve agentic coding inference on the existing laptop while preserving model capabilities. Do not commit to a performance target until baseline measurements are available.
