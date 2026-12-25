# llm-backend

Servidor de LLM self-hosted: um diretório por engine de inferência, cada um
com seu próprio procedimento de deployment e um README explicando **quando
aquela engine é a escolha certa** (hardware, suporte a modelos, workload).

| Engine | Diretório | Quando usar | Status |
|---|---|---|---|
| Basalt | [basalt/](basalt/) | GPU Blackwell (série RTX 50 / GB10) + pack de modelo disponível; throughput multiusuário / contexto longo | Em produção — Qwen4-35B-A3B NVFP4, ctx 256K, 8 slots |
| llama.cpp | _planejado_ | Amplo suporte a hardware/modelos (GGUF), setups single-user simples | — |
| Strata | _planejado_ | — | — |

Convenções:

- Cada diretório de engine é autossuficiente: playbook Ansible (fases de
  preparação + instalação do serviço), definição da imagem, unit de
  serviço, config e script de benchmark.
- Nenhum dado de host é versionado: o inventory real é gitignored (o repo
  traz apenas um `*.example`), e os detalhes do deployment (usuário do
  serviço, diretórios) vêm do ambiente Ansible — `host_vars/` local,
  env vars da engine ou `-e` na linha de comando.
- Cada engine traz seu script de benchmark e os números medidos no README
  da própria engine, para que a escolha possa ser revalidada em hardware
  novo.
