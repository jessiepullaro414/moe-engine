"""Speed of any OpenAI-compatible server, measured from the client side only, so two engines can be compared
with the same yardstick (llama.cpp's own timings are not used).

python3 -I openai_speed.py BASE_URL MODEL SOURCE PROMPT_TOKENS [OUT.json]

BASE_URL is the API root, e.g. http://127.0.0.1:8080/v1 or http://127.0.0.1:10100/inference/v1.
1. gen:    a short prompt, about 600 tokens of output, thinking off. Rate = tokens after the first / time after it.
2. cold:   a long prompt of about PROMPT_TOKENS (slices of SOURCE), 64 tokens out. Prompt rate = prompt tokens / time
           to the first token.
3. warm:   the same long prompt plus a short new question, so a prefix cache can reuse it. Time to first token.
4. longgen: after the warm prompt, about 400 tokens of output: generation speed with a long context.
Token counts are the server's own usage numbers.
"""
import json, sys, time, urllib.request

base, model, src, n_prompt = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], int(sys.argv[4])
out = sys.argv[5] if len(sys.argv) > 5 else None
text = open(src, encoding="utf-8", errors="replace").read()

def run(messages, max_tokens, label):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "temperature": 0.7, "top_p": 0.8, "stream_options": {"include_usage": True}}
    # thinking off: Magnitude takes reasoning_effort and refuses it beside chat_template_kwargs; llama.cpp takes the latter
    if "/inference/" in base:
        body["reasoning_effort"] = "none"
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0, first, chunks, usage = time.time(), None, 0, None
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:300]
        print("  %-8s FAILED: HTTP %d %s" % (label, e.code, msg))
        return {"label": label, "error": "HTTP %d %s" % (e.code, msg)}
    with r:
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("error"):
                print("  %-8s FAILED in the stream: %s" % (label, json.dumps(ev["error"])[:300]))
                return {"label": label, "error": ev["error"]}
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    chunks += 1
                    if first is None:
                        first = time.time()
    end = time.time()
    u = usage or {}
    p, c = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    ttft = (first or end) - t0
    gen = (c - 1) / (end - first) if first and c > 1 and end > first else 0
    res = {"label": label, "prompt_tokens": p, "completion_tokens": c, "ttft_s": round(ttft, 2),
           "prompt_tps": round(p / ttft, 1) if ttft > 0 else 0, "gen_tps": round(gen, 2),
           "wall_s": round(end - t0, 2)}
    print("  %-8s prompt %6d tok, first token %7.2f s (%6.1f t/s), %4d out at %5.2f t/s" % (
        label, p, ttft, res["prompt_tps"], c, gen))
    return res

results = []
results.append(run([{"role": "user", "content": "Write a detailed, step-by-step explanation of how a four-stroke "
                     "petrol engine works, about 500 words."}], 600, "gen"))
# about 3.6 characters per token for this source; trimmed by the server's count afterwards
doc = text[: int(n_prompt * 3.6)]
long_msgs = [{"role": "system", "content": "You are a careful code reviewer."},
             {"role": "user", "content": "Here is a source file:\n\n" + doc + "\n\nIn one sentence: what does it do?"}]
results.append(run(long_msgs, 64, "cold"))
warm = long_msgs[:1] + [{"role": "user", "content": long_msgs[1]["content"].replace(
    "In one sentence: what does it do?", "In one sentence: what is the riskiest part?")}]
results.append(run(warm, 64, "warm"))
results.append(run(warm[:1] + [{"role": "user", "content": warm[1]["content"].replace(
    "In one sentence: what is the riskiest part?", "Explain the riskiest part in detail, about 350 words.")}],
    400, "longgen"))
if out:
    json.dump(results, open(out, "w"), indent=1)
