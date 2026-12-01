"""Builds the coding prompt set for expert tracing: benchmarks/prompts.jsonl.

python3 -I benchmarks/build_prompts.py /root/moe-engine/engine benchmarks/prompts.jsonl

Every prompt asks for code. Tasks that need existing code use files from the
pinned llama.cpp tree (MIT), embedded whole, so prompts carry real code of real
length. Families (for held-out splits in Phase 4): generate, debug, refactor,
tests, translate, diff, multifile.
"""
import json, sys
from pathlib import Path

ENGINE = Path(sys.argv[1])
OUT = Path(sys.argv[2])


def f(path, lang=None):
    text = (ENGINE / path).read_text()
    lang = lang or {"py": "python", "c": "c", "cpp": "cpp", "h": "cpp", "sh": "bash",
                    "ts": "typescript", "js": "javascript"}[path.rsplit(".", 1)[1]]
    return f"`{path}`:\n\n```{lang}\n{text.rstrip()}\n```"


P = []
def add(id, family, lang, text):
    P.append({"id": id, "family": family, "lang": lang, "text": text.strip()})


# --- generate: new code from a spec -------------------------------------------------
add("gen-c-can-filter", "generate", "c", """
Write a C99 module for a 32-bit microcontroller that keeps the latest value of up to 32 CAN
signals. Frames arrive in an interrupt as (id, dlc, data[8]). A table maps a CAN id, start
bit, length, scale and offset to a signal index (Intel byte order). Provide
can_signals_on_frame() for the ISR and can_signal_get(index, float *out, uint32_t *age_ms)
for the main loop, safe against the ISR without disabling interrupts for long. Header and source.""")
add("gen-c-debounce", "generate", "c", """
Write a C function that debounces 16 digital inputs read as a uint16_t every 1 ms. An input
changes state only after it has been stable for 20 consecutive reads. Use a vertical counter
(bitwise) approach, not a loop per input. Include a short test main() for a PC.""")
add("gen-cpp-lru", "generate", "cpp", """
Implement a C++17 LRU cache template `LruCache<K, V>` with capacity in bytes rather than item
count: each insert passes the value's size. get() returns std::optional<std::reference_wrapper<V>>
and marks it recently used; put() evicts least recently used items until it fits. O(1) operations.
Also add a pin(key)/unpin(key) count so pinned items are never evicted.""")
add("gen-cpp-threadpool", "generate", "cpp", """
Write a small C++20 thread pool: fixed number of worker threads, submit() returning a std::future,
graceful shutdown that finishes queued work, and a wait_idle() method. No external libraries.""")
add("gen-py-cli-csv", "generate", "python", """
Write a Python 3 command-line tool that reads a CSV of engine data logs (columns: time_s, rpm,
map_kpa, afr, coolant_c) and prints, per 500 rpm band, the mean AFR and the count of samples
where AFR was leaner than 15.0 under load (map_kpa > 80). Use argparse and only the standard
library. Handle missing values.""")
add("gen-py-asyncio", "generate", "python", """
Write an asyncio Python client that keeps a WebSocket connection to a device open, sends a JSON
RPC request {"id": n, "method": ..., "params": ...} and matches responses by id, reconnects with
exponential backoff, and exposes `await client.call(method, params, timeout=5)`. Use the
`websockets` package.""")
add("gen-ts-debounce-hook", "generate", "typescript", """
Write a TypeScript utility `createPoller(fetchFn, intervalMs)` for an Electron renderer that polls
an async function, skips a tick if the previous call is still running, backs off to 4x the interval
after 3 consecutive failures, pauses while document.hidden, and returns {start, stop, onData}. Strict types.""")
add("gen-rust-parser", "generate", "rust", """
Write a Rust function that parses lines like `G1 X10.5 Y-3 F1200 ; comment` (G-code) into a struct
with the command and an ordered map of axis letters to f64, ignoring comments and blank lines, and
returning a descriptive error type for malformed words. Include unit tests.""")
add("gen-go-server", "generate", "go", """
Write a Go HTTP server with one endpoint POST /jobs that accepts JSON {"name": string, "seconds": int},
runs a fake job in a bounded worker pool of 4, and GET /jobs/{id} that returns its status. Use only
the standard library (net/http with Go 1.22 routing patterns). Graceful shutdown on SIGINT.""")
add("gen-sql-report", "generate", "sql", """
Given PostgreSQL tables orders(id, customer_id, created_at, total_cents, status) and
order_items(order_id, sku, qty, price_cents), write a query returning, per month of 2026, the
number of paid orders, revenue, the top-selling SKU by quantity and the share of revenue from
returning customers (customers whose first paid order was in an earlier month). One query, CTEs allowed.""")
add("gen-bash-backup", "generate", "bash", """
Write a bash script that backs up a list of directories to a dated tar.zst archive on a mounted
drive, keeps the last 7 daily and 4 weekly archives, refuses to run if the drive is not mounted or
has less than 10 GB free, and logs to a file. Use set -euo pipefail.""")
add("gen-cuda-reduce", "generate", "cuda", """
Write a CUDA kernel and host wrapper that computes, for a [rows x cols] float matrix, the top-4
values and their column indices per row (cols <= 64). One warp per row using warp shuffles.
Include a CPU reference check in main().""")

# --- debug: find and fix a bug ------------------------------------------------------
add("dbg-c-ringbuf", "debug", "c", """
This ring buffer sometimes returns a stale byte after the buffer has wrapped around. Find the bug and
give the corrected code.

```c
#define CAP 64
static uint8_t buf[CAP];
static volatile uint32_t head, tail;   /* head: write index, tail: read index */

int rb_push(uint8_t b) {
    uint32_t next = (head + 1) % CAP;
    if (next == tail) return -1;
    head = next;
    buf[head] = b;
    return 0;
}

int rb_pop(uint8_t *out) {
    if (tail == head) return -1;
    *out = buf[tail];
    tail = (tail + 1) % CAP;
    return 0;
}
```""")
add("dbg-py-mutable-default", "debug", "python", """
Calls to add_reading() for different sensors end up sharing readings. Fix it and explain in one line.

```python
class Sensor:
    def __init__(self, name, readings=[]):
        self.name = name
        self.readings = readings

    def add_reading(self, value):
        self.readings.append(value)
        return sum(self.readings) / len(self.readings)
```""")
add("dbg-js-closure", "debug", "javascript", """
Every button logs "clicked 5" instead of its own index, and the fetch error is never caught. Fix both.

```javascript
var buttons = document.querySelectorAll('.light');
for (var i = 0; i < buttons.length; i++) {
  buttons[i].addEventListener('click', async function () {
    console.log('clicked ' + i);
    const res = fetch('/api/light/' + i, { method: 'POST' });
    const data = await res.json();
    render(data);
  });
}
```""")
add("dbg-cpp-iterator", "debug", "cpp", """
This crashes intermittently. Explain why and fix it without changing the function's behaviour.

```cpp
void drop_expired(std::vector<Session>& sessions, std::chrono::steady_clock::time_point now) {
    for (auto it = sessions.begin(); it != sessions.end(); ++it) {
        if (it->expires < now) {
            sessions.erase(it);
        }
    }
}
```""")
add("dbg-go-race", "debug", "go", """
`go test -race` reports a data race and the count is sometimes wrong. Fix it.

```go
type Counter struct{ hits map[string]int }

func (c *Counter) Hit(path string) { c.hits[path]++ }

func Serve(c *Counter, paths []string) {
    var wg sync.WaitGroup
    for _, p := range paths {
        wg.Add(1)
        go func() { defer wg.Done(); c.Hit(p) }()
    }
    wg.Wait()
}
```""")
add("dbg-c-adc-overflow", "debug", "c", """
The averaged ADC value is wrong once more than about 16 samples are summed. The ADC is 12-bit.
Fix the function.

```c
uint16_t adc_average(const uint16_t *s, uint8_t n) {
    uint16_t sum = 0;
    for (uint8_t i = 0; i <= n; i++) sum += s[i];
    return sum / n;
}
```""")
add("dbg-py-async-blocking", "debug", "python", """
This aiohttp handler makes the whole server unresponsive while a report builds. Fix it.

```python
async def report(request):
    rows = await db.fetch_all(QUERY)
    pdf = build_pdf(rows)        # CPU heavy, ~3 s
    time.sleep(0.5)              # wait for the printer spooler
    return web.Response(body=pdf, content_type="application/pdf")
```""")
add("dbg-ts-types", "debug", "typescript", """
TypeScript reports "Object is possibly 'undefined'" and at runtime totals are NaN when an item has
no discount. Fix the code properly (no non-null assertions).

```typescript
interface Item { price: number; qty: number; discount?: { pct: number } }
export function total(items: Item[]): number {
  return items.reduce((s, it) => s + it.price * it.qty * (1 - it.discount.pct / 100), 0);
}
```""")

# --- refactor: existing files ---------------------------------------------------------
for i, (path, ask) in enumerate([
    ("gguf-py/gguf/scripts/gguf_hash.py", "Refactor this script for readability: split it into smaller functions, add type hints, keep the behaviour and CLI identical. Give the full new file."),
    ("common/ngram-mod.cpp", "Refactor this file to be clearer: better names, smaller functions, comments where the logic is not obvious. Same behaviour. Give the full new file."),
    ("scripts/hf.sh", "Refactor this script: make error handling consistent, quote everything, and remove duplication. Same behaviour and options. Give the full new script."),
    ("ui/apps/chat/src/lib/utils/server-config.ts", "Refactor this module for clarity and stronger types without changing its exported API. Give the full new file."),
    ("ggml/src/ggml-hexagon/htp/dma-queue.c", "Refactor this C file for readability and fewer magic numbers, keeping the ABI and behaviour. Give the full new file."),
    ("tools/fit-params/fit-params.cpp", "Refactor main() into smaller functions with clear responsibilities. Same behaviour and output. Give the full new file."),
]):
    add(f"ref-{i}-{Path(path).stem}", "refactor", path.rsplit('.', 1)[1], f"{ask}\n\n{f(path)}")

# --- tests: write unit tests for existing files ---------------------------------------
for i, (path, ask) in enumerate([
    ("examples/model-conversion/scripts/utils/compare_tokens.py", "Write pytest unit tests for this script's functions, mocking anything that loads models or reads files."),
    ("common/ngram-mod.cpp", "Write unit tests for this code with a minimal assert-based C++ test main (no framework). Cover edge cases."),
    ("ui/lib/voice/src/speech-detector.ts", "Write Vitest unit tests for this module, faking the audio inputs and timers."),
    ("ggml/src/ggml-et/et-kernels/src/clamp_f32.c", "Write a C test harness that checks this kernel against a straightforward reference implementation, including NaN and infinity inputs."),
    ("ui/apps/chat/src/lib/utils/diagram-viewport.ts", "Write Vitest unit tests for the functions in this file."),
    ("scripts/ci-status.sh", "Write bats-core tests for this script, stubbing the commands it calls."),
]):
    add(f"tst-{i}-{Path(path).stem}", "tests", path.rsplit('.', 1)[1], f"{ask}\n\n{f(path)}")

# --- translate: port to another language ----------------------------------------------
for i, (path, to) in enumerate([
    ("gguf-py/gguf/scripts/gguf_hash.py", "Rust"),
    ("examples/model-conversion/scripts/utils/compare_tokens.py", "TypeScript (Node)"),
    ("ggml/src/ggml-et/et-kernels/src/mean_f32.c", "CUDA"),
    ("scripts/ci-status.sh", "Python 3 (standard library only)"),
    ("tools/server/bench/script.js", "Python using the locust library"),
    ("ui/lib/voice/src/speech-detector.ts", "Python"),
]):
    add(f"tr-{i}-{Path(path).stem}", "translate", path.rsplit('.', 1)[1], f"Port this code to {to}, keeping the same behaviour and structure where it makes sense. Give the complete code.\n\n{f(path)}")

# --- diff: agent-style edits ----------------------------------------------------------
for i, (path, ask) in enumerate([
    ("tools/cli/cli.cpp", "Add a --quiet flag that suppresses the banner. "),
    ("gguf-py/gguf/scripts/gguf_hash.py", "Add a --json option that prints the hashes as a JSON object. "),
    ("scripts/hf.sh", "Add a --dry-run option that prints the commands instead of running them. "),
    ("ui/apps/chat/src/lib/utils/server-config.ts", "Cache the parsed config for 30 seconds. "),
    ("tools/server/bench/script.js", "Make the request timeout configurable through an environment variable. "),
    ("src/llama-chat.h", "Add a new template enum value LLM_CHAT_TEMPLATE_EXAMPLE next to the others. "),
]):
    add(f"diff-{i}-{Path(path).stem}", "diff", path.rsplit('.', 1)[1], f"{ask}Reply with a unified diff only (```diff), against the file below, no explanation.\n\n{f(path)}")

# --- multifile: longer context across files -------------------------------------------
add("multi-0-server-stream", "multifile", "cpp", f"""
Here are two files from a C++ server. Add a heartbeat: when a stream has sent nothing for 15 s,
send an SSE comment line ": ping". Show the changes to each file as unified diffs.

{f("tools/server/server-stream.h")}

{f("tools/cli/cli-context.h")}""")
add("multi-1-chat-ui", "multifile", "typescript", f"""
These are modules from a Svelte/TypeScript chat UI. Add a setting that limits how many models the
Hugging Face store lists (default 50), read through the server config module. Give the full updated
files that change.

{f("ui/apps/chat/src/lib/utils/server-config.ts")}

{f("ui/apps/chat/src/lib/stores/huggingface.svelte.ts")}

{f("ui/lib/huggingface/src/index.ts")}""")
add("multi-2-conversion", "multifile", "python", f"""
These model-conversion classes repeat similar tensor-renaming logic. Propose a shared helper and show
the updated code for all three files.

{f("conversion/gpt2.py")}

{f("conversion/openelm.py")}

{f("conversion/dream.py")}""")
add("multi-3-et-kernels", "multifile", "c", f"""
These kernels share loop and bounds-checking code. Write a common header with inline helpers and
rewrite the kernels to use it. Give the header and each updated file.

{f("ggml/src/ggml-et/et-kernels/src/clamp_f32.c")}

{f("ggml/src/ggml-et/et-kernels/src/set_f32.c")}

{f("ggml/src/ggml-et/et-kernels/src/diag_f32.c")}""")

with OUT.open("w") as fh:
    for p in P:
        fh.write(json.dumps(p) + "\n")
fam = {}
for p in P:
    fam[p["family"]] = fam.get(p["family"], 0) + 1
print(len(P), "prompts", fam, "longest", max(len(p["text"]) for p in P), "chars")
