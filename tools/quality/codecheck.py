"""A small pass/fail coding check for a running llama-server: 12 Python tasks, each with tests that are run.

python3 codecheck.py PORT OUT_DIR [MAX_TOKENS=8000] [only,these,tasks]
python3 codecheck.py --regrade OUT_DIR          grades the saved answers again (after a change to the tests)

Each task goes to /v1/chat/completions on its own (no cache), the last ```python block of the
answer is taken as the solution, and it is run with the task's tests in a separate `python3 -I` process
(60 s limit). Saves the full answers, the test files and results.json in OUT_DIR. The tests compare with
library oracles or brute force where they can; a task passes only if every assert holds.
Sampling: greedy unless TEMP is set; TEMP=default sends no temperature, so the server's own sampling
settings apply (the ones in the GGUF, if it has any). SEED sets the seed (1). Greedy makes thinking models
loop in their reasoning; use TEMP=default to see them as they are used.
This is a first look, not a benchmark: 12 tasks, one run per seed.
"""
import json, os, re, subprocess, sys, time, urllib.request

PREFIX = ("Write Python 3 code for the task below. Use only the standard library. Reply with the complete "
          "solution in one ```python code block. Do not include tests or example usage.\n\n")

TASKS = {}

TASKS["intervals"] = ("""Write `merge_intervals(intervals)`. `intervals` is a list of `[start, end]` pairs of integers with
start <= end, in any order; the intervals are closed, so `[1, 2]` and `[2, 3]` overlap. Return a new list of
`[start, end]` lists, sorted by start, where all overlapping intervals are merged. Do not modify the input.""", r"""
import random, copy
def _ref(iv):
    out = []
    for s, e in sorted(list(x) for x in iv):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
L = lambda r: [list(x) for x in r]
assert L(merge_intervals([])) == []
assert L(merge_intervals([[1,3],[2,6],[8,10],[15,18]])) == [[1,6],[8,10],[15,18]]
assert L(merge_intervals([[1,4],[4,5]])) == [[1,5]]
assert L(merge_intervals([[5,7],[1,2],[2,2],[6,6],[0,0]])) == [[0,0],[1,2],[5,7]]
a = [[3,4],[1,2],[1,9]]; b = copy.deepcopy(a); merge_intervals(a); assert a == b, "input modified"
rnd = random.Random(1)
for _ in range(300):
    iv = []
    for _ in range(rnd.randint(0, 9)):
        s = rnd.randint(-10, 20); iv.append([s, s + rnd.randint(0, 6)])
    assert L(merge_intervals(copy.deepcopy(iv))) == _ref(iv), iv
""")

TASKS["expr"] = ("""Write `eval_expr(s)` that evaluates an arithmetic expression given as a string and returns a float.
It supports numbers (integers and decimals such as `3.5` and `.5`), the binary operators `+ - * /` and `**`,
unary `+` and `-`, parentheses and spaces. Precedence and associativity are Python's: `**` is right-associative
and binds tighter than a unary minus on its left (`-2**2` is -4) but its exponent may have a unary sign
(`2**-1` is 0.5). Raise `ValueError` for malformed input (empty string, unbalanced parentheses, unknown
characters, a missing operand, two numbers in a row). Division by zero raises `ZeroDivisionError`.
Do not use `eval`, `exec`, `compile` or the `ast` module: write the parser yourself.""", r"""
import random, math
import re as _re
assert not _re.search(r"(?<![\w.])(eval|exec|compile)\s*\(|^\s*(import|from)\s+ast\b", __CODE__, _re.M), "uses eval, exec, compile or ast"
for s, v in [("1+2*3", 7), ("(1+2)*3", 9), ("-2**2", -4), ("2**-1", 0.5), ("2**3**2", 512), (" 7 / 2 ", 3.5),
             (".5+.5", 1), ("--3", 3), ("-(2+3)*-4", 20), ("2*-3", -6), ("10-4-3", 3), ("100/10/5", 2),
             ("+3", 3), ("3.25", 3.25), ("(((4)))", 4), ("2**2**-1", 2 ** 0.5), ("-3**2+1", -8)]:
    r = eval_expr(s); assert isinstance(r, (int, float)) and math.isclose(r, v, rel_tol=1e-9, abs_tol=1e-9), (s, r, v)
for s in ["", "   ", "1+", "(1+2", "1+2)", "2 3", "1 + * 2", "abc", "1 $ 2", "()", "1..2", "*3", "(1+)2"]:
    try: eval_expr(s)
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % s)
try: eval_expr("1/(2-2)")
except ZeroDivisionError: pass
else: raise AssertionError("no ZeroDivisionError")
rnd = random.Random(2)
def gen(d):
    if d == 0 or rnd.random() < 0.25:
        return rnd.choice(["%d" % rnd.randint(0, 9), "%d.%d" % (rnd.randint(0, 9), rnd.randint(0, 99)), ".%d" % rnd.randint(1, 9)])
    k = rnd.random()
    if k < 0.15: return "(" + gen(d - 1) + ")"
    if k < 0.30: return rnd.choice("+-") + gen(d - 1)
    if k < 0.42: return "(" + gen(d - 1) + ")**" + rnd.choice(["0", "1", "2", "3", "-1", "2**1"])
    sp = rnd.choice(["", " "])
    return gen(d - 1) + sp + rnd.choice(["+", "-", "*", "/"]) + sp + gen(d - 1)
n = 0
while n < 400:
    s = gen(4)
    try: v = eval(s)
    except ZeroDivisionError: continue
    if isinstance(v, complex) or abs(v) > 1e12: continue
    r = eval_expr(s); n += 1
    assert math.isclose(r, v, rel_tol=1e-7, abs_tol=1e-9), (s, r, v)
""")

TASKS["ttlcache"] = ("""Write a class `TTLCache(capacity, ttl, clock)`. `clock` is a function returning the current time as a
float; never call `time.time()` yourself. An entry expires when `clock() - t >= ttl`, where `t` is the time of
the last `put` of that key. Methods:
- `get(key)`: return the value, or `None` if the key is missing or expired. A successful get makes the key the
  most recently used; it does not renew its expiry.
- `put(key, value)`: insert or overwrite; this resets the key's expiry and makes it the most recently used.
  If a new key is inserted while the cache already holds `capacity` unexpired entries, the least recently used
  unexpired entry is evicted first. Expired entries never count toward the capacity.
- `__len__()`: the number of unexpired entries.
`capacity` is at least 1.""", r"""
import random
class _Ref:
    def __init__(s, cap, ttl, clock): s.cap, s.ttl, s.clock, s.d = cap, ttl, clock, []   # [key, value, t], LRU first
    def _purge(s): s.d = [e for e in s.d if s.clock() - e[2] < s.ttl]
    def get(s, k):
        s._purge()
        for e in s.d:
            if e[0] == k: s.d.remove(e); s.d.append(e); return e[1]
        return None
    def put(s, k, v):
        s._purge()
        for e in s.d:
            if e[0] == k: s.d.remove(e); break
        else:
            if len(s.d) >= s.cap: s.d.pop(0)
        s.d.append([k, v, s.clock()])
    def __len__(s): s._purge(); return len(s.d)
now = [0.0]
c = TTLCache(2, 10, lambda: now[0])
c.put("a", 1); c.put("b", 2); assert c.get("a") == 1; c.put("c", 3)
assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3 and len(c) == 2
now[0] = 9.5; assert c.get("a") == 1; now[0] = 10.0; assert c.get("a") is None and len(c) == 0
c.put("x", 1); now[0] = 15; c.put("y", 2); now[0] = 20; assert len(c) == 1; c.put("z", 3); assert c.get("y") == 2 and c.get("z") == 3
rnd = random.Random(3)
for trial in range(200):
    now = [0.0]; cap = rnd.randint(1, 4); ttl = rnd.choice([1, 3, 5])
    a, b = TTLCache(cap, ttl, lambda: now[0]), _Ref(cap, ttl, lambda: now[0])
    for step in range(60):
        now[0] += rnd.choice([0, 0, 0.5, 1, 2.5]); k = rnd.randint(0, 5); op = rnd.random()
        if op < 0.45: a.put(k, step); b.put(k, step)
        elif op < 0.9: assert a.get(k) == b.get(k), (trial, step, "get", k)
        else: assert len(a) == len(b), (trial, step, "len")
""")

TASKS["cron"] = ("""Write `next_cron(expr, after)`. `expr` is a cron expression with five space-separated fields: minute (0-59),
hour (0-23), day of month (1-31), month (1-12), day of week (0-6, 0 is Sunday). Each field is `*`, a number, a
range `a-b`, a step `*/n` or `a-b/n`, or a comma-separated list of those. `after` is a naive
`datetime.datetime`. Return the first datetime strictly after `after`, with seconds and microseconds zero,
that matches. As in standard cron: if both the day-of-month and the day-of-week fields are restricted (neither
is `*`), a day matches when either field matches; otherwise every field must match. Raise `ValueError` for an
invalid expression (wrong number of fields, values out of range, a range with a > b, a step of 0, garbage).""", r"""
import datetime as _dt
def _field(f, lo, hi):
    out = set()
    for part in f.split(","):
        step = 1
        if "/" in part: part, st = part.split("/"); step = int(st)
        if part == "*": a, b = lo, hi
        elif "-" in part: a, b = map(int, part.split("-"))
        else: a = b = int(part)
        out.update(range(a, b + 1, step))
    return out
def _ref(expr, after):
    mi, ho, dom, mo, dow = expr.split()
    M, H, D, MO, W = _field(mi, 0, 59), _field(ho, 0, 23), _field(dom, 1, 31), _field(mo, 1, 12), _field(dow, 0, 6)
    t = after.replace(second=0, microsecond=0) + _dt.timedelta(minutes=1)
    for _ in range(60 * 24 * 366 * 9):
        dm, dw = t.day in D, (t.weekday() + 1) % 7 in W
        day = (dm or dw) if (dom != "*" and dow != "*") else (dm and dw)
        if t.month in MO and day:
            if t.hour in H and t.minute in M: return t
            t += _dt.timedelta(minutes=1)
        else:
            t = (t + _dt.timedelta(days=1)).replace(hour=0, minute=0)
    raise RuntimeError
D = _dt.datetime
assert next_cron("* * * * *", D(2024, 1, 1, 0, 0, 30)) == D(2024, 1, 1, 0, 1)
assert next_cron("* * * * *", D(2024, 1, 1, 0, 0, 0)) == D(2024, 1, 1, 0, 1)
assert next_cron("0 0 * * *", D(2024, 12, 31, 0, 0)) == D(2025, 1, 1, 0, 0)
assert next_cron("0 0 29 2 *", D(2024, 3, 1)) == D(2028, 2, 29)
assert next_cron("0 9 13 * 5", D(2024, 6, 1)) == D(2024, 6, 7, 9, 0)
cases = ["*/15 * * * *", "5 4 * * 0", "0 22 * * 1-5", "23 0-20/2 * * *", "0 0 1,15 * 3", "30 6 31 * *", "0 12 * 2,7 6",
         "59 23 31 12 *", "10-20/5 8,18 * 1-6/2 *", "0 0 30 4,6 1", "*/7 */5 */3 * *", "1 2 3 4 *", "0 0 * * 0,6", "45 13 10-12 * 2-4"]
starts = [D(2024, 2, 28, 23, 59), D(2023, 12, 31, 23, 59, 59), D(2025, 6, 15, 12, 7, 3), D(2024, 10, 31, 8, 0)]
for e in cases:
    for s in starts:
        r = next_cron(e, s); assert r == _ref(e, s), (e, s, r, _ref(e, s))
for bad in ["* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * * 13 *", "* * * * 8", "5-1 * * * *", "*/0 * * * *", "a * * * *", ""]:
    try: next_cron(bad, D(2024, 1, 1))
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % bad)
""")

TASKS["toposort"] = ("""Write `topo_sort(deps)`. `deps` maps a node name (a string) to an iterable of the names it depends on.
A name that appears only as a dependency is also a node, with no dependencies. Return a list containing every
node exactly once, each one after all of its dependencies. When several nodes could come next, always take
the alphabetically smallest, so the result is unique. Raise `ValueError` if there is a cycle (a node depending
on itself counts).""", r"""
import heapq, random
def _ref(deps):
    nodes = set(deps)
    for v in deps.values(): nodes.update(v)
    need = {n: set(deps.get(n, ())) for n in nodes}; users = {n: [] for n in nodes}
    for n in nodes:
        for d in need[n]: users[d].append(n)
    h = [n for n in nodes if not need[n]]; heapq.heapify(h); out = []
    while h:
        n = heapq.heappop(h); out.append(n)
        for u in users[n]:
            need[u].discard(n)
            if not need[u]: heapq.heappush(h, u)
    if len(out) != len(nodes): raise ValueError
    return out
assert topo_sort({}) == []
assert topo_sort({"b": ["a"], "c": ["a"], "a": []}) == ["a", "b", "c"]
assert topo_sort({"app": ["lib", "util"], "lib": ["core"], "util": ["core"]}) == ["core", "lib", "util", "app"]
assert topo_sort({"z": [], "a": ["z"], "m": []}) == ["m", "z", "a"]
assert topo_sort({"a": ["b", "b"], "c": ("b",)}) == ["b", "a", "c"]
for bad in [{"a": ["a"]}, {"a": ["b"], "b": ["a"]}, {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}]:
    try: topo_sort(bad)
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % bad)
rnd = random.Random(5)
for _ in range(300):
    names = ["n%02d" % i for i in range(rnd.randint(1, 9))]; rnd.shuffle(names); deps = {}
    for i, n in enumerate(names):
        if rnd.random() < 0.8: deps[n] = [m for m in names[:i] if rnd.random() < 0.35]
    if rnd.random() < 0.2 and len(names) > 1: deps.setdefault(names[0], []); deps[names[0]] = list(deps[names[0]]) + [names[-1]]
    try: want = _ref(deps)
    except ValueError: want = None
    try: got = topo_sort({k: list(v) for k, v in deps.items()})
    except ValueError: got = None
    assert got == want, (deps, got, want)
""")

TASKS["roman"] = ("""Write `int_to_roman(n)` and `roman_to_int(s)`. `int_to_roman` accepts integers 1 to 3999 and raises
`ValueError` otherwise. `roman_to_int` accepts only the canonical uppercase numeral of a number from 1 to 3999
(the exact string `int_to_roman` produces) and raises `ValueError` for anything else, for example `"IIII"`,
`"VX"`, `"IC"`, `"iv"`, `"MMMM"` or the empty string.""", r"""
import random
canon = {}
for n in range(1, 4000):
    r = int_to_roman(n); assert isinstance(r, str); canon[r] = n
assert len(canon) == 3999
assert int_to_roman(1994) == "MCMXCIV" and int_to_roman(3888) == "MMMDCCCLXXXVIII" and int_to_roman(4) == "IV" and int_to_roman(49) == "XLIX"
for r, n in canon.items(): assert roman_to_int(r) == n, r
for bad in (0, 4000, -1):
    try: int_to_roman(bad)
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % bad)
rnd = random.Random(6)
strs = ["", "IIII", "VX", "IC", "iv", "MMMM", "IM", "XM", "VV", "LL", "DD", "IXI", "IVI", "XCX", "CMC", "XLX", "CDC", "IXV", "MCMC", " X", "X ", "A", "IIX", "XXXX", "CCCC", "VIV", "LXL", "IXX", "IXL"]
for _ in range(3000): strs.append("".join(rnd.choice("IVXLCDM") for _ in range(rnd.randint(1, 6))))
for s in strs:
    try: v = roman_to_int(s)
    except ValueError: v = None
    assert v == canon.get(s), (s, v, canon.get(s))
""")

TASKS["justify"] = ("""Write `justify(words, width)`. `words` is a non-empty list of non-empty strings without spaces, none longer
than `width`. Pack as many words as fit into each line, greedily, and return the list of lines, each exactly
`width` characters long. Lines are fully justified: the spaces between words are distributed as evenly as
possible, and if they do not divide evenly the gaps on the left get one more space than those on the right.
A line with a single word, and the last line, are left-justified (single spaces between words) and padded
with spaces on the right.""", r"""
import random
def _ref(words, width):
    out, line, n = [], [], 0
    for w in words + [None]:
        if w is not None and n + len(w) + len(line) <= width:
            line.append(w); n += len(w); continue
        if w is None or len(line) == 1: out.append(" ".join(line).ljust(width))
        else:
            gaps = len(line) - 1; q, r = divmod(width - n, gaps)
            out.append("".join(x + " " * (q + (i < r)) for i, x in enumerate(line[:-1])) + line[-1])
        line, n = [w], len(w or "")
    return out
assert justify(["This", "is", "an", "example", "of", "text", "justification."], 16) == ["This    is    an", "example  of text", "justification.  "]
assert justify(["What", "must", "be", "acknowledgment", "shall", "be"], 16) == ["What   must   be", "acknowledgment  ", "shall be        "]
assert justify(["a"], 1) == ["a"] and justify(["a", "b", "c"], 1) == ["a", "b", "c"]
rnd = random.Random(7)
for _ in range(400):
    width = rnd.randint(1, 24)
    words = ["x" * rnd.randint(1, min(width, 9)) for _ in range(rnd.randint(1, 14))]
    assert justify(list(words), width) == _ref(words, width), (words, width)
""")

TASKS["diff"] = ("""Write `diff(a, b)` for two lists of strings. Return a list of `(op, item)` tuples where `op` is `"="` (the item
is in both), `"-"` (only in `a`) or `"+"` (only in `b`). Reading the `"="` and `"-"` items in order must give
`a`, reading the `"="` and `"+"` items in order must give `b`, and the number of `"="` entries must be as
large as possible (a longest common subsequence).""", r"""
import random
def _lcs(a, b):
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            d[i + 1][j + 1] = d[i][j] + 1 if a[i] == b[j] else max(d[i][j + 1], d[i + 1][j])
    return d[-1][-1]
def _check(a, b):
    r = diff(list(a), list(b))
    assert all(len(t) == 2 and t[0] in ("=", "-", "+") for t in r), r
    assert [x for o, x in r if o in "=-"] == a and [x for o, x in r if o in "=+"] == b, (a, b, r)
    assert sum(o == "=" for o, _ in r) == _lcs(a, b), (a, b, r)
_check([], []); _check(["a"], []); _check([], ["a", "b"]); _check(["a", "b", "c"], ["a", "b", "c"])
_check(list("ABCBDAB"), list("BDCABA")); _check(["x"] * 5, ["x"] * 3); _check(list("abcdef"), list("fedcba"))
rnd = random.Random(8)
for _ in range(400):
    _check([rnd.choice("abcd") for _ in range(rnd.randint(0, 12))], [rnd.choice("abcd") for _ in range(rnd.randint(0, 12))])
_check([str(i % 7) for i in range(300)], [str(i % 5) for i in range(300)])
""")

TASKS["base64"] = ("""Write `b64decode(s)` that decodes a standard Base64 string (alphabet `A-Z a-z 0-9 + /`, with `=` padding) to
`bytes`. The input length must be a multiple of 4 and padding is required. Raise `ValueError` for any invalid
input: a wrong length, a character outside the alphabet (including spaces and newlines), or `=` anywhere
except as the last one or two characters. The empty string decodes to `b""`. Do not import `base64`,
`binascii` or `codecs`.""", r"""
import base64 as _b, random
import re as _re
assert not _re.search(r"^\s*(import|from)\s+(base64|binascii|codecs)\b|__import__", __CODE__, _re.M), "imports a decoder"
assert b64decode("") == b"" and b64decode("TWFu") == b"Man" and b64decode("TWE=") == b"Ma" and b64decode("TQ==") == b"M"
rnd = random.Random(9)
for _ in range(500):
    data = bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 40)))
    r = b64decode(_b.b64encode(data).decode()); assert isinstance(r, (bytes, bytearray)) and bytes(r) == data, data
for bad in ["abc", "abcde", "ab=c", "a===", "====", "ab$d", "abcd=", "=abc", "a b=", "TWFu\n", "TQ=", "T===", "TWE=TWE=", "ab==cd==", "a-b_", "=", "TWFu====", "T=Q="]:
    try: b64decode(bad)
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % bad)
""")

TASKS["sudoku"] = ("""Write `solve_sudoku(grid)`. `grid` is a 9x9 list of lists of integers, 0 for an empty cell. Return a new 9x9
list of lists with the solved puzzle, or `None` if it has no solution (including when the given digits
already conflict with each other). Do not modify the input. It must solve hard puzzles in a few seconds.""", r"""
import copy
def _valid(g, given):
    assert isinstance(g, list) and len(g) == 9 and all(len(r) == 9 for r in g)
    full = set(range(1, 10))
    for i in range(9):
        assert set(g[i]) == full and {g[r][i] for r in range(9)} == full
        assert {g[3 * (i // 3) + r][3 * (i % 3) + c] for r in range(3) for c in range(3)} == full
    assert all(given[r][c] in (0, g[r][c]) for r in range(9) for c in range(9))
P = lambda s: [[int(ch) for ch in s[9 * r: 9 * r + 9]] for r in range(9)]
puzzles = ["530070000600195000098000060800060003400803001700020006060000280000419005000080079",
           "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
           "000000000000003085001020000000507000004000100090000000500000073002010000000040009",
           "000000000000000000000000000000000000000000000000000000000000000000000000000000000"]
for s in puzzles:
    g = P(s); keep = copy.deepcopy(g); r = solve_sudoku(g); assert g == keep, "input modified"; _valid(r, keep)
bad = P(puzzles[0]); bad[0][2] = 5; assert solve_sudoku(bad) is None
bad = P(puzzles[0]); bad[8][0] = 5; assert solve_sudoku(bad) is None
nosol = P("123456780000000009" + "0" * 63); assert solve_sudoku(nosol) is None
""")

TASKS["csv"] = ("""Write `parse_csv(text)` returning a list of rows, each a list of strings, following RFC 4180: fields are
separated by commas; a field may be enclosed in double quotes, and then it may contain commas, line breaks
and double quotes written as two double quotes; records end with `\\n` or `\\r\\n`. A line break at the very end
of the text does not start another row, and the empty string gives `[]`. An empty line in the middle is a row
with one empty field. Raise `ValueError` for a quoted field that is never closed, or when a closing quote is
followed by anything other than a comma, a line break or the end of the text. Do not import `csv`.""", r"""
import random
import re as _re
assert not _re.search(r"^\s*(import|from)\s+csv\b|__import__", __CODE__, _re.M), "uses csv"
assert parse_csv("") == []
assert parse_csv("a,b,c") == [["a", "b", "c"]] and parse_csv("a,b,c\n") == [["a", "b", "c"]] and parse_csv("a,b\r\nc,d\r\n") == [["a", "b"], ["c", "d"]]
assert parse_csv('"a,1","b ""q"" c",\n"line\nbreak",x,') == [["a,1", 'b "q" c', ""], ["line\nbreak", "x", ""]]
assert parse_csv("a\n\nb\n") == [["a"], [""], ["b"]] and parse_csv(",") == [["", ""]] and parse_csv('""') == [[""]]
assert parse_csv('"a\r\nb",c\r\n') == [["a\r\nb", "c"]]
for bad in ['"abc', 'a,"b\n', '"a"b,c', '"a" ,b']:
    try: parse_csv(bad)
    except ValueError: pass
    else: raise AssertionError("no ValueError for %r" % bad)
rnd = random.Random(11)
for _ in range(400):
    rows = [["".join(rnd.choice('ab ,"\n1') for _ in range(rnd.randint(0, 5))) for _ in range(rnd.randint(1, 4))] for _ in range(rnd.randint(1, 5))]
    def enc(f, alone):
        return '"' + f.replace('"', '""') + '"' if (any(ch in f for ch in ',"\n') or rnd.random() < 0.3 or (alone and f == "")) else f
    nl = rnd.choice(["\n", "\r\n"])
    text = nl.join(",".join(enc(f, len(r) == 1) for f in r) for r in rows) + rnd.choice(["", nl])
    assert parse_csv(text) == rows, (text, rows)
""")

TASKS["utf8"] = ("""Write `utf8_decode(data)` that converts a `bytes` object holding UTF-8 into a `str`, strictly: raise
`ValueError` for any invalid input, which includes truncated sequences, unexpected continuation bytes,
overlong encodings (such as `C0 80` or `E0 80 80`), encoded surrogates (U+D800 to U+DFFF), code points above
U+10FFFF and the bytes `F8` to `FF`. Do the decoding yourself, byte by byte: do not call `.decode`, `str(data,
...)`, `codecs` or any other library decoder.""", r"""
import random
import re as _re
assert not _re.search(r"\.decode\s*\(|^\s*(import|from)\s+codecs\b|\bstr\s*\(\s*\w+\s*,|__import__", __CODE__, _re.M), "uses a library decoder"
for s in ["", "hello", "héllo", "€", "\U0001f600", "퟿", "\U0010ffff", "a\u0080߿ࠀ￿\U00010000"]:
    assert utf8_decode(s.encode("utf-8")) == s, s
rnd = random.Random(12)
pool = [0x00, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc1, 0xc2, 0xdf, 0xe0, 0xe1, 0xec, 0xed, 0xee, 0xef, 0xf0, 0xf1, 0xf3, 0xf4, 0xf5, 0xf7, 0xf8, 0xff]
for i in range(20000):
    data = bytes(rnd.choice(pool) if rnd.random() < 0.9 else rnd.randrange(256) for _ in range(rnd.randint(1, 5)))
    if i % 4 == 0:
        data = "".join(chr(rnd.choice([rnd.randrange(0x80), rnd.randrange(0x80, 0x800), rnd.randrange(0x800, 0xd800), rnd.randrange(0xe000, 0x10000), rnd.randrange(0x10000, 0x110000)])) for _ in range(rnd.randint(1, 4))).encode("utf-8")
        if rnd.random() < 0.3: data = data[:-1]
    try: want = bytes.decode(data, "utf-8")
    except UnicodeDecodeError: want = None
    try: got = utf8_decode(data)
    except ValueError: got = None
    assert got == want, (data, got, want)
""")


def extract(text):
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\r?\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None   # the longest block: the solution, not a usage snippet


def grade(out, name, code):
    """Runs the solution with the task's tests. __CODE__ is the solution without its # comments, for the
    checks on what it uses."""
    path = os.path.join(out, name + ".test.py")   # not NAME.py: base64.py or csv.py would shadow the library
    open(path, "w", encoding="utf-8").write("__SOLUTION__ = %r\n__CODE__ = %r\n" % (code, re.sub(r"#[^\n]*", "", code)) + code
                                             + "\n\n# ---- tests ----\n" + TASKS[name][1] + '\nprint("PASS")\n')
    try:
        p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=60)
        ok = p.returncode == 0 and p.stdout.strip().endswith("PASS")
        return dict(ok=ok, why="" if ok else (p.stderr.strip().splitlines() or ["?"])[-1][:300])
    except subprocess.TimeoutExpired:
        return dict(ok=False, why="timeout (60 s)")


def regrade(out):
    """Grades the answers already saved in OUT_DIR again (after a change to the tests), without asking the model."""
    old = {r["task"]: r for r in json.load(open(os.path.join(out, "results.json")))}
    rows = []
    for name in TASKS:
        if not os.path.exists(os.path.join(out, name + ".md")):
            continue
        text = open(os.path.join(out, name + ".md"), encoding="utf-8").read().split("</think>")[-1]
        code = extract(text)
        row = dict(old.get(name, {"task": name}))
        row.update(grade(out, name, code) if code is not None else dict(ok=False, why="no code block"))
        rows.append(row)
        print(f"  {name:10} {'PASS' if row['ok'] else 'FAIL':4} {row.get('wall_s', 0):7.1f} s {row.get('n_gen') or 0:6} tokens  {row['why']}")
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"  TOTAL {sum(r['ok'] for r in rows)} of {len(rows)} passed, {sum(r.get('wall_s', 0) for r in rows):.0f} s, "
          f"{sum(r.get('n_gen') or 0 for r in rows)} tokens generated")


def main():
    if sys.argv[1] == "--regrade":
        return regrade(sys.argv[2])
    port, out = sys.argv[1], sys.argv[2]
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(TASKS)
    os.makedirs(out, exist_ok=True)
    rows = []
    for name in only:
        task, tests = TASKS[name]
        params = {"messages": [{"role": "user", "content": PREFIX + task}], "max_tokens": max_tokens,
                  "seed": int(os.environ.get("SEED", 1)), "cache_prompt": False}
        if os.environ.get("TEMP", "0") != "default":   # TEMP=default: send no temperature, the server's own sampling applies
            params["temperature"] = float(os.environ.get("TEMP", "0"))
        body = json.dumps(params).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
        t0 = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=7200))
        wall = time.time() - t0
        msg = r["choices"][0]["message"]
        think, text = msg.get("reasoning_content") or "", msg.get("content") or ""
        tm = r.get("timings", {})
        open(os.path.join(out, name + ".md"), "w", encoding="utf-8").write(
            (("<think>\n" + think + "\n</think>\n\n") if think else "") + text)
        code = extract(text)
        row = {"task": name, "wall_s": round(wall, 1), "n_gen": tm.get("predicted_n"), "gen_tps": tm.get("predicted_per_second"),
               "think_chars": len(think), "finish": r["choices"][0].get("finish_reason")}
        if code is None:
            row.update(ok=False, why="no code block")
        else:
            row.update(grade(out, name, code))
        rows.append(row)
        print(f"  {name:10} {'PASS' if row['ok'] else 'FAIL':4} {row['wall_s']:7.1f} s {row['n_gen'] or 0:6} tokens  {row['why']}", flush=True)
        json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"  TOTAL {sum(r['ok'] for r in rows)} of {len(rows)} passed, {sum(r['wall_s'] for r in rows):.0f} s, "
          f"{sum(r['n_gen'] or 0 for r in rows)} tokens generated")


if __name__ == "__main__":
    main()
