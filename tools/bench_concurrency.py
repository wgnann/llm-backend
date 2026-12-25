#!/usr/bin/env python3
"""Teste de concorrência: 4 requests com resposta real (128 tokens)."""
import json, random, string, threading, time, urllib.request

CHAT = "http://127.0.0.1:8080/v1/chat/completions"
COLORS = ["red", "blue", "green", "gold"]

def nonce(n=12):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))

def worker(i, out):
    color = COLORS[i % len(COLORS)]
    content = (f"[{nonce()}] Request {i}: describe the color {color} "
               f"in two or three sentences.")
    body = {"messages": [{"role": "user", "content": content}],
            "max_tokens": 128, "stream": True, "temperature": 0.0}
    req = urllib.request.Request(CHAT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); t_first = None; n = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except json.JSONDecodeError:
                continue
            for ch in ev.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    n += 1
    out[i] = (t0, time.monotonic() - t0,
              (t_first - t0) if t_first else 0.0, n)

res = [None] * 4
t_start = time.monotonic()
ths = [threading.Thread(target=worker, args=(i, res)) for i in range(4)]
for t in ths:
    t.start()
for t in ths:
    t.join()
wall = time.monotonic() - t_start
tot = sum(r[3] for r in res)
print(f"4 concorrentes, ate 128 tokens cada (wall total {wall:.1f}s):")
order = sorted(range(4), key=lambda i: res[i][0])
for i in order:
    t0, w, ttft, n = res[i]
    dec = max(n - 1, 1) / max(w - ttft, 0.001) if n > 1 else 0.0
    print(f"  req{i} (chegou #{order.index(i) + 1}): wall {w:.1f}s | "
          f"TTFT {ttft:.1f}s | {n} tokens | {dec:.1f} tok/s ao decode")
print(f"  agregado: {tot / wall:.1f} tok/s de saida total")
