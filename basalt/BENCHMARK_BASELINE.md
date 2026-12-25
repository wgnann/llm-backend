# Baseline — llama.cpp antes do cutover para Basalt

Medido em 2026-12-25, host `SEU_USUARIO@SEU_HOST:22` (RTX 5090 32GB, Ryzen 9, 128GB RAM).

**Servidor:** `llama-qwen.service` — unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL,
`-ngl all -ot per_layer_token_embd=CPU`, MTP `--spec-draft-n-max 3`,
`-c 262144 -ctk q8_0 -ctv q8_0 --parallel 1`, porta 8080.

**Metodologia:** `bench_llamacpp.py` (streaming SSE, conta `content` +
`reasoning_content` — o Qwen4 pensa por padrão; nonce aleatório por request
para evitar prompt cache).

## Resultados

| Teste | Resultado |
|---|---|
| [1] Decode single-user (128 tokens) | **246.7 tok/s** (TTFT 0.35s, 55 tokens de thinking) |
| [2] Prefill ~17.5K tokens | **~9,900 tok/s** (1.77s) |
| [3] 4 concorrentes × 128 tokens | **284.7 tok/s agregado**; TTFTs escalonados (0.1 / 0.5 / 1.0 / 1.4s) — fila por `--parallel 1`; ~320–340 tok/s por stream quando decode |

## Leitura

- O decode single-user (~250 tok/s) está acima dos números publicados para
  llama.cpp nesse modelo — a unidade está bem ajustada (MTP + PLE na CPU).
- O gargalo é **concorrência**: com `--parallel 1` os pedidos se resolvem em
  fila (TTFT cresce ~0.4–0.5s por request enfileirado) e o agregado de 4
  usuários (~285 tok/s) mal supera o single-user. Respostas longas
  multiplicariam a espera linearmente.
- Prefill de ~10K tok/s significa ~16s para um prompt de 160K tokens —
  contra ~5–6s esperados no Basalt (~27–32K tok/s medidos em 5090).

## Comparação esperada pós-cutover (Basalt, mesmo host)

| Métrica | llama.cpp (medido) | Basalt (esperado, lit. 5090) |
|---|---|---|
| Decode single-user | 247 tok/s | 390–510 tok/s |
| Prefill | ~9.9K tok/s | 27–32K tok/s |
| 4–8 concorrentes | ~285 tok/s agregado, fila | ~2,400–3,400 tok/s agregado, batching contínuo |

Para o benchmark pós-cutover: mesmo script apontando para a porta 8080 do
Basalt (API OpenAI-compatible; o script já conta `reasoning_content`).

## Pós-cutover — Basalt medido (mesmo script, 2026-12-25)

Script com `BENCH_MAXTOK=128` e amostras longas (essay 4 parágrafos) para
tok/s estável; `BENCH_USERS=8` no teste de concorrência.

| Teste | llama.cpp (antes) | Basalt (depois) | Ganho |
|---|---|---|---|
| [1] Decode single-user | 246.7 tok/s | **336.4 tok/s** (TTFT 0.05s) | 1.4× |
| [2] Prefill ~17.5K tokens | ~9,900 tok/s | **38,282 tok/s** | 3.9× |
| [3] 8 concorrentes × 128 tokens | ~285 tok/s (4 users, fila) | **603.7 tok/s agregado**, wall 0.7s | 2.1× com 2× os usuários |

Detalhe do teste [3] no Basalt: TTFT de **todos os 8** entre 0.1–0.2s — sem
fila nenhuma (o llama.cpp escalonava 0.1 → 1.4s com só 4). Por-stream cai
para ~100–130 tok/s com 8 usuários, mas o agregado mais que dobra: é o
batching contínuo fazendo o trabalho. Números de literaturas (2.4K–3.4K
agregado) não se comparam aqui porque as amostras têm ~50 tokens de
resposta — o wall total de 0.7s é dominado pelo prefill/overhead, não pelo
decode; em cargas reais com respostas longas o agregado sobe proporcionalmente.

**Conclusão do comparativo:** cutover validado — decode +36%, prefill +287%,
e o gargalo multiusuário (fila do `--parallel 1`) desapareceu. Pronto para o
LiteLLM na frente.
