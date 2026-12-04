"""Sends the coding bench prompts to a running llama-server and reports generation speed.

python3 bench_client.py PORT PROMPTS.jsonl OUT.json [max_tokens]
Greedy, one request at a time, through the OpenAI-style chat endpoint (the server applies the
model's chat template). Reads llama-server's own timings, and the NVMe bytes read meanwhile.
"""
import hashlib, json, sys, time, urllib.request

port, prompts, out = sys.argv[1], sys.argv[2], sys.argv[3]
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 512


def nvme_read_bytes():
    for line in open("/proc/diskstats"):
        f = line.split()
        if f[2] == "nvme0n1":
            return int(f[5]) * 512
    return 0


rows = []
for line in open(prompts):
    p = json.loads(line)
    body = json.dumps({
        "messages": [{"role": "user", "content": p["text"]}],
        "max_tokens": max_tokens, "temperature": 0, "seed": 1, "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    d0, t0 = nvme_read_bytes(), time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    d1, t1 = nvme_read_bytes(), time.time()
    t = r.get("timings", {})
    msg = r["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    row = {
        "id": p["id"], "n_prompt": t.get("prompt_n"), "n_gen": t.get("predicted_n"),
        "prefill_tps": t.get("prompt_per_second"), "gen_tps": t.get("predicted_per_second"),
        "ms_gen": t.get("predicted_ms"), "wall_s": t1 - t0, "nvme_read_mb": (d1 - d0) / 1e6,
        "text_head": text[:200], "text_sha": hashlib.sha256(text.encode()).hexdigest()[:12],
    }
    rows.append(row)
    print(f"  {p['id']:24} prompt {row['n_prompt']:5} gen {row['n_gen']:4} {row['gen_tps']:6.1f} t/s gen "
          f"{row['prefill_tps']:7.1f} t/s prefill  nvme {row['nvme_read_mb']:8.0f} MB", flush=True)

g = sum(r["n_gen"] for r in rows)
ms = sum(r["ms_gen"] for r in rows)
summary = {"tokens": g, "gen_tps": 1000 * g / ms, "nvme_read_mb": sum(r["nvme_read_mb"] for r in rows), "rows": rows}
json.dump(summary, open(out, "w"), indent=1)
print(f"  TOTAL {g} tokens, {summary['gen_tps']:.1f} t/s generation, {summary['nvme_read_mb']:.0f} MB read from the NVMe")
