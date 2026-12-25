# llm-backend

Self-hosted LLM serving: one directory per inference engine, each with its
own deployment procedure and a README explaining **when that engine is the
right choice** (hardware, model support, workload).

| Engine | Directory | When it wins | Status |
|---|---|---|---|
| Basalt | [basalt/](basalt/) | Blackwell GPU (RTX 5090) + model pack available; multi-user / long-context throughput | Deployed — Qwen4-35B-A3B NVFP4, 256K ctx, 8 slots |
| llama.cpp | _planned_ | Broad hardware/model support (GGUF), simple single-user setups | — |
| Strata | _planned_ | — | — |

Conventions:

- Each engine directory is self-contained: Ansible playbook (prep + service
  install phases), image definition, service unit, config, benchmark script.
- Each engine ships a benchmark script and its measured numbers in that
  engine's README, so engine choice can be re-validated on new hardware.
