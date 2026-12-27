#!/usr/bin/env python3
"""64K-token Engram PTE warm-up prefill for the DSV-4.1 serving recipes.

Loading the 189 GiB Engram tables leaves the worker page-table entries on the
/engram-shm mmaps cold.  One ~64K-token prefill after /health populates them
(the recipe README's operational note).  Called automatically by serve.sh
start; can also be run manually:

    python3 warm_pte.py 127.0.0.1 8001 dsv41-flash
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: warm_pte.py ADDR PORT SERVED_MODEL_NAME", file=sys.stderr)
        return 2
    addr, port, model = sys.argv[1], sys.argv[2], sys.argv[3]
    chunk = "DeepSeek Engram PTE warmup sequence alpha beta gamma delta epsilon zeta eta theta. "
    prompt = (chunk * 3600) + "Reply OK."
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VLLM_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout = int(os.environ.get("WARM_PTE_TIMEOUT", "600"))
    base = f"http://{addr}:{port}"
    # Wait briefly for the API server to accept the request after /health.
    deadline = time.perf_counter() + 30
    while True:
        try:
            req = urllib.request.Request(
                f"{base}/health", headers=headers if api_key else {}
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if time.perf_counter() >= deadline:
            break
        time.sleep(1)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dt = time.perf_counter() - t0
            d = json.loads(r.read().decode())
            pt = d.get("usage", {}).get("prompt_tokens", 0)
            print(
                f"HTTP {r.status} prompt_tokens={pt} in {dt:.2f}s "
                f"({pt / max(dt, 1e-6):.0f} tok/s)"
            )
            return 0
    except Exception as exc:
        print(f"warm_pte failed after {time.perf_counter() - t0:.1f}s: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
