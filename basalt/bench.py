#!/usr/bin/env python3
"""Benchmark OpenAI-compatible LLM servers (works against Basalt and llama.cpp).

Testes:
  1. Decode single-user (amostra longa via streaming, conta tokens/s)
  2. Prefill de ~17.5K tokens (max_tokens=1, tempo ~ prefill)
  3. N requests concorrentes (mede fila/batching: TTFTs escalonados = fila)

Uso:
  python3 bench.py [URL_BASE]

Variaveis de ambiente:
  BENCH_USERS=N      usuarios simultaneos no teste [3] (default 4)
  BENCH_MAXTOK=N     tokens maximos por resposta nos testes [1] e [3] (default 128)
  BENCH_KEY_FILE=PATH arquivo de API key (default /home/SEU_USUARIO/basalt/api_key.txt;
                     ausente = sem header Authorization, ok para llama.cpp)

Conta content E reasoning_content/racionais: modelos de raciocinio (Qwen4)
pensam por default e o streaming manda o thinking em delta.reasoning_content.
"""
import json
import os
import random
import string
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
CHAT = BASE + "/v1/chat/completions"
# Tokens maximos por request nos testes 1 e 3 (amostras longas = tok/s estavel).
MAXTOK = int(os.environ.get("BENCH_MAXTOK", "128"))
# Numero de usuarios simultaneos no teste [3].
NUSERS = int(os.environ.get("BENCH_USERS", "4"))

# API key (Basalt exige em /v1/*; llama.cpp aceitava vazio).
KEY_FILE = os.environ.get("BENCH_KEY_FILE", "/home/SEU_USUARIO/basalt/api_key.txt")
HEADERS = {"Content-Type": "application/json"}
if os.path.exists(KEY_FILE):
    with open(KEY_FILE) as f:
        HEADERS["Authorization"] = "Bearer " + f.read().strip()


def nonce(n=12):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def post(body, timeout=600):
    req = urllib.request.Request(
        CHAT, data=json.dumps(body).encode(), headers=HEADERS)
    return urllib.request.urlopen(req, timeout=timeout)


def stream_chat(messages, max_tokens=128, temperature=0.0):
    """Retorna (ttft_s, decode_tok_s, n_tokens, n_reasoning) medindo o SSE."""
    body = {"messages": messages, "max_tokens": max_tokens,
            "stream": True, "temperature": temperature}
    t0 = time.monotonic()
    t_first = None
    n_tok = 0
    n_reason = 0
    with post(body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                content = d.get("content")
                reasoning = d.get("reasoning_content") or d.get("reasoning")
                if content or reasoning:
                    if reasoning and not content:
                        n_reason += 1
                    if t_first is None:
                        t_first = time.monotonic()
                    n_tok += 1
    t_end = time.monotonic()
    if t_first is None or n_tok < 2:
        return (t_end - t0), 0.0, n_tok, n_reason
    return (t_first - t0), (n_tok - 1) / (t_end - t_first), n_tok, n_reason


def nonstream_usage(messages, max_tokens=1):
    body = {"messages": messages, "max_tokens": max_tokens,
            "stream": False, "temperature": 0.0}
    with post(body) as r:
        ev = json.load(r)
    return ev.get("usage", {}), time.monotonic()


def main():
    print(f"alvo: {BASE}")
    req = urllib.request.Request(BASE + "/v1/models", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as r:
        models = json.load(r)
    print("modelos:", [m.get("id") for m in models.get("data", [])])

    # --- 1. decode single-user -------------------------------------------
    msgs = [{"role": "user", "content":
             f"[{nonce()}] Write a detailed four-paragraph essay about the ocean, "
             f"its currents, its wildlife and its importance to climate."}]
    ttft, tps, n, nr = stream_chat(msgs, max_tokens=MAXTOK)
    print(f"\n[1] decode single-user: {tps:.1f} tok/s "
          f"(TTFT ate 1º token {ttft:.2f}s, {n} tokens, {nr} de thinking)")

    # --- 2. prefill ~17.5K tokens ------------------------------------------
    par = ("The quick brown fox jumps over the lazy dog while the sun sets "
           "behind the mountains and the river flows steadily toward the sea. ")
    big = (f"[{nonce()}] Reading test. " + par * 700 +
           "\nIn one word: what animal?")
    t0 = time.monotonic()
    usage, t_end = nonstream_usage([{"role": "user", "content": big}])
    dt = t_end - t0
    pt = usage.get("prompt_tokens", 0)
    print(f"[2] prefill: {pt} tokens em {dt:.2f}s -> "
          f"{pt / dt:.0f} tok/s de prompt processing")

    # --- 3. N concorrentes ---------------------------------------------------
    results = [None] * NUSERS

    def worker(i):
        m = [{"role": "user", "content":
              f"[{nonce()}] Request {i}: describe the color in two or three sentences. "
              f"Then continue with a longer reflection on what that color evokes."}]
        t0 = time.monotonic()
        ttft, tps, n, nr = stream_chat(m, max_tokens=MAXTOK)
        results[i] = (t0, time.monotonic() - t0, ttft, tps, n, nr)

    t_start = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(NUSERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t_start
    tot_tok = sum(r[4] for r in results)
    print(f"\n[3] {NUSERS} concorrentes (wall {wall:.1f}s):")
    for i, r in enumerate(results):
        print(f"    req{i}: wall {r[1]:.1f}s | TTFT {r[2]:.1f}s | "
              f"{r[3]:.1f} tok/s | {r[4]} tokens ({r[5]} thinking)")
    print(f"    agregado: {tot_tok / wall:.1f} tok/s")


if __name__ == "__main__":
    main()
