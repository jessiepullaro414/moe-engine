"""Prompt-reading speed of a running llama-server: python3 prefill_client.py PORT TOKENS REPS
Sends a prompt of about TOKENS tokens (text of the repository's docs, cut with /tokenize) with the prompt cache off,
generates 1 token, and prints the server's prompt_per_second for each repetition."""
import json, sys, urllib.request
port, n, reps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
base = f"http://127.0.0.1:{port}"
def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
text = open(sys.argv[4], encoding="utf-8", errors="replace").read() if len(sys.argv) > 4 else ""
toks = post("/tokenize", {"content": text})["tokens"][:n]
prompt = toks
for r in range(reps):
    t = post("/completion", {"prompt": prompt, "n_predict": 1, "cache_prompt": False, "temperature": 0})["timings"]
    print(f"  rep {r}: {t['prompt_n']} tokens in {t['prompt_ms']/1000:.2f} s = {t['prompt_per_second']:.1f} t/s", flush=True)
