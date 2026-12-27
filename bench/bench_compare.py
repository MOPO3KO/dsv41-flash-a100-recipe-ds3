#!/usr/bin/env python3
"""Common sequential single-stream benchmark for the DS3 recipe.

Usage: bench_compare.py URL LABEL [OUTFILE]

Set MODEL in the environment if the served model name differs from dsv41-flash.
Runs a health check, two warmups, decode1 (200 tokens), decode2 (250 tokens),
nine seeded 250/300-token T=0.2 runs, four T=1.0 runs, two greedy code runs,
and cold/warm 2540-token prefills.
"""
import json
import os
import statistics
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
OUT = sys.argv[3] if len(sys.argv) > 3 else None
MODEL = os.environ.get("MODEL", "dsv41-flash")

P1 = "Write one short paragraph (about 120 words) about the history of computing."
P2 = "Explain in about 150 words how a CPU pipeline works."
P3 = "Explain in about 300 words how a modern CPU pipeline works, including hazards and branch prediction."
P4 = "Write a Python function to compute the nth Fibonacci number with memoization. Return only code."
PRE = "Summarize the following text in one sentence.\n\n" + ("The quick brown fox jumps over the lazy dog. " * 250)

lines = []
def emit(s=""):
    print(s, flush=True)
    lines.append(s)

def chat(prompt, mt, temp, seed=None, timeout=600):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": temp}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(URL + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    return dt, d

def rate(dt, d):
    return d.get("usage", {}).get("completion_tokens", 0) / max(dt, 1e-9)

emit(f"=== {LABEL}  URL={URL}  {time.strftime('%Y-%m-%d %H:%M:%S')}")
try:
    with urllib.request.urlopen(URL + "/health", timeout=10) as r:
        emit(f"health={r.status}")
except Exception as e:
    emit(f"health ERROR {e}")
    sys.exit(1)

try:
    dt, d = chat("Reply with exactly: OK", 16, 0.0)
    emit(f"warmup: ok {dt*1000:.0f}ms")
except Exception as e:
    emit(f"warmup ERROR {e}")
    sys.exit(1)
for i in range(2):
    dt, d = chat(P3, 300, 0.2, seed=50+i)
    emit(f"warm{i}: {rate(dt,d):.1f} tok/s ({dt:.3f}s)")

# decode1 / decode2, 3 rounds each
for name, prompt, mt in (("decode1", P1, 200), ("decode2", P2, 250)):
    vals = []
    for i in range(3):
        dt, d = chat(prompt, mt, 0.2)
        r = rate(dt, d)
        vals.append(r)
        emit(f"{name}[{i}]: completion={d.get('usage',{}).get('completion_tokens',0)} time={dt:.3f}s {r:.1f} tok/s")
    emit(f"{name} MEAN={statistics.mean(vals):.1f} min={min(vals):.1f} max={max(vals):.1f}")

# seeded 250/300-token distribution, T=0.2 (9 runs)
vals = []
for i in range(9):
    p = [P3, P1, P2][i % 3]
    mt = [300, 250, 250][i % 3]
    dt, d = chat(p, mt, 0.2, seed=200+i)
    r = rate(dt, d)
    vals.append(r)
    emit(f"seeded[{i}] mt={mt}: {r:.1f} tok/s ({dt:.3f}s)")
emit(f"seeded T=0.2: mean={statistics.mean(vals):.1f} median={statistics.median(vals):.1f} min={min(vals):.1f} max={max(vals):.1f} >200={sum(v>200 for v in vals)}/{len(vals)}")

# T=1.0
vals = []
for i in range(4):
    dt, d = chat(P3, 300, 1.0, seed=300+i)
    r = rate(dt, d)
    vals.append(r)
    emit(f"T1.0[{i}]: {r:.1f} tok/s")
emit(f"T=1.0: mean={statistics.mean(vals):.1f} min={min(vals):.1f} max={max(vals):.1f}")

# greedy code
vals = []
for i in range(2):
    dt, d = chat(P4, 300, 0.0)
    vals.append(rate(dt, d))
emit(f"greedy code: {statistics.mean(vals):.1f} tok/s")

# prefill 2540 tokens: cold-ish then warm
for i in range(2):
    dt, d = chat(PRE, 8, 0.0)
    u = d.get("usage", {})
    pt = u.get("prompt_tokens", 0)
    emit(f"prefill[{i}]: prompt={pt} time={dt:.3f}s {pt/max(dt,1e-9):.0f} tok/s")

if OUT:
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
