"""A Markdown table of codecheck.py results: one row per task, one column per result directory.

python3 codecheck_table.py LABEL=DIR [LABEL=DIR ...]

A cell is `pass`, `wrong` (code came back and a test failed), `cap` (the token limit was reached with no
code block) or `loop` (the same, and the answer ends repeating one line). The last rows give the totals.
"""
import collections, json, os, sys

cols = [a.split("=", 1) for a in sys.argv[1:]]
data, tasks = {}, []
for label, d in cols:
    rows = json.load(open(os.path.join(d, "results.json")))
    for r in rows:
        if r["task"] not in tasks:
            tasks.append(r["task"])
        cell = "pass" if r["ok"] else "wrong"
        if not r["ok"] and r.get("why") == "no code block":
            text = open(os.path.join(d, r["task"] + ".md"), encoding="utf-8").read()
            tail = [l for l in text[-3000:].splitlines() if l.strip() and "</think>" not in l][1:-1]
            top = collections.Counter(tail).most_common(1)
            cell = "loop" if top and len(tail) >= 8 and top[0][1] >= 0.6 * len(tail) else "cap"
        r["cell"] = cell
    data[label] = {r["task"]: r for r in rows}

print("| Task | " + " | ".join(l for l, _ in cols) + " |")
print("|---|" + "---|" * len(cols))
for t in tasks:
    print("| %s | " % t + " | ".join(data[l].get(t, {}).get("cell", "") for l, _ in cols) + " |")
tot = lambda l, f: f(list(data[l].values()))
print("| **passed** | " + " | ".join("**%d of %d**" % tot(l, lambda rs: (sum(r["ok"] for r in rs), len(rs))) for l, _ in cols) + " |")
print("| seconds for all | " + " | ".join("%d" % tot(l, lambda rs: sum(r["wall_s"] for r in rs)) for l, _ in cols) + " |")
print("| tokens generated | " + " | ".join("{:,}".format(tot(l, lambda rs: sum(r["n_gen"] or 0 for r in rs))) for l, _ in cols) + " |")
