# Basalt — engine de inferência nativa para Blackwell

Deployment do Basalt servindo Qwen4-35B-A3B (pack NVFP4) em uma GPU
Blackwell (verificado numa RTX 5090), do zero: multiusuário (continuous
batching, até 64 slots) com até 1M de contexto por slot, empacotado como
imagem Apptainer + unit systemd, deployado via Ansible. Pensado para um
host limpo — o playbook gerencia apenas o `basalt.service`.

## Quando usar o Basalt

O Basalt cabe quando **todas** as condições abaixo se verificam:

| Requisito | Verificação |
|---|---|
| **GPU NVIDIA Blackwell** — qualquer uma com compute capability **12.0** (série RTX 50) ou **12.1** (GB10: DGX Spark / RTX Spark); este deployment verificado numa RTX 5090 | `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `12.0` ou `12.1` |
| **Driver a partir do branch R580** | cabeçalho do `nvidia-smi` |
| **Existe pack de modelo em formato Basalt** no Hugging Face e a arquitetura está compilada na imagem (este deployment compila `BASALT_MODELS=qwen4exp`; verificado: `jesdga/Qwen4-35B-A3B-Basalt` NVFP4, 34,4 GB) | página do pack no HF |
| **O workload é multiusuário ou de contexto longo** — é onde o throughput e o KV pool elástico se pagam | — |

**Prefira outra engine quando:**

- A GPU não for Blackwell → llama.cpp (GGUF, amplo suporte a
  hardware/modelos) ou Strata.
- O modelo não tiver pack Basalt → llama.cpp.
- O uso for single-user, com setup mínimo → o llama.cpp é mais simples; os
  ganhos do Basalt (batching, agendamento de slots) ficariam sem uso.
- O driver for mais antigo que R580 e não puder ser atualizado.

## Dados do host: o que fica fora do repo

Nenhum dado de host (usuário, caminhos, SSH) é versionado:

- **Conexão SSH** (host, porta, usuário): fica no `inventory.ini` **local**
  (gitignored). O repo traz apenas `inventory.ini.example` — copie e edite.
- **Detalhes do deployment** (usuário do serviço, diretório-base): vêm do
  ambiente Ansible, nesta ordem de precedência:
  1. `-e` na linha de comando (`-e service_user=... -e base_dir=...`)
  2. env vars `BASALT_SERVICE_USER` e `BASALT_BASE_DIR`
  3. variáveis em `host_vars/<host>.yml`, ao lado do inventory (local,
     gitignored) — ex.: `BASALT_SERVICE_USER: seu_usuario`

  O usuário do serviço **não tem fallback**: sem nenhuma das fontes
  acima, o playbook falha no preflight — o `ansible_user` do inventory
  é só para SSH. O diretório-base tem default: `/home/<service_user>`.
- **Fase 2 no run padrão**: `INSTALL_SERVICE: true` em host_vars (ou
  `-e install_service=true`) faz o playbook também instalar o serviço —
  nesse caso rode com `--ask-become-pass`.
- A **porta de serving** (8080) não é dado de host, é configuração do
  serviço: vive no `basalt_config.json` (bloco `server`) e na var
  `basalt_port` do playbook — mantenha as duas em sincronia.

## Performance medida (RTX 5090, esta configuração)

Medido em 25/12/2026 no host de deployment (KV int8, 8 slots, PLE em RAM)
com o `bench.py`:

| Teste | Resultado |
|---|---|
| Decode single-user | **336 tok/s** (TTFT 0,05s) |
| Prefill, prompt de ~17,5K tokens | **38.300 tok/s** |
| 8 usuários concorrentes × 128 tokens | **604 tok/s agregado**, TTFTs de 0,1–0,2s — continuous batching, sem fila |

Para reproduzir: `python3 bench.py` (defaults) ou `BENCH_USERS=8 python3
bench.py`. Com Basalt, aponte a key: `BENCH_KEY_FILE=<caminho do
api_key.txt>`. A taxa por stream cede lugar ao agregado conforme a
concorrência cresce — é o batching trabalhando; respostas longas do mundo
real ampliam o agregado ainda mais (o wall time de menos de 1s acima é
dominado pelo prefill/overhead das amostras curtas).

## Arquivos

| Arquivo | Função |
|---|---|
| `deploy_basalt.yml` | **Playbook Ansible — o procedimento autoritativo** (duas fases, veja abaixo) |
| `inventory.ini.example` | Template do inventory (copie para `inventory.ini`, gitignored, e edite) |
| `basalt.def` | Definição Apptainer; compila o Basalt a partir do fonte no runtime CUDA 13 (que carrega o cuBLAS, a única lib CUDA que a engine usa) |
| `basalt_config.json` | Config v2 do servidor: KV int8, contexto 262.144, 8 slots concorrentes, tabela PLE em RAM |
| `basalt.service.j2` | Template da unit systemd (renderizada com o usuário do serviço e os caminhos; note que `apptainer exec` NÃO roda o runscript da imagem) |
| `bench.py` | Benchmark: decode single-user, prefill de ~17,5K tokens, N usuários concorrentes (`BENCH_USERS=N BENCH_MAXTOK=N`, `BENCH_KEY_FILE=...`) |

## Deployment em duas fases (playbook)

As fases se dividem por privilégio, não pelo estado do host — a fase 1 é o
trabalho longo e sem root; a fase 2 é a parte rápida que exige root:

**Fase 1 — preparação (sem root):**

```sh
# inventory.ini local apontando para o host (veja inventory.ini.example)
ansible-playbook -i inventory.ini deploy_basalt.yml
```

Preflight (GPU/driver/disco) → criação dos diretórios → compilação do
`basalt.sif` → download do pack NVFP4 de 34,4 GB (resumível, log:
`/tmp/basalt-download.log`) → geração da API key → instalação do config.
Idempotente: pode re-executar quando quiser.

**Fase 2 — instalação do serviço (precisa de sudo no destino):**

```sh
ansible-playbook -i inventory.ini deploy_basalt.yml \
    -e install_service=true --ask-become-pass
```

Com `INSTALL_SERVICE: true` no host_vars, o run padrão já inclui esta
fase — basta acrescentar `--ask-become-pass`.

Renderiza o `basalt.service.j2` → instala em `/etc/systemd/system/` →
habilita + inicia na porta :8080 → aguarda o `/health` com `loaded: true`
(até 15 min). Em caso de falha, o play termina com orientação de debugging;
o serviço fica no lugar para inspeção (`journalctl -u basalt.service`).
Para remover completamente:

```sh
sudo systemctl disable --now basalt
sudo rm /etc/systemd/system/basalt.service
sudo systemctl daemon-reload
```

### Passando os dados do host

```sh
# Opção 1 (recomendada): host_vars/basalt_host.yml ao lado do inventory
#   BASALT_SERVICE_USER: seu_usuario
#   INSTALL_SERVICE: true        # faz o run também instalar o serviço
ansible-playbook -i inventory.ini deploy_basalt.yml --ask-become-pass

# Opção 2: env vars
BASALT_SERVICE_USER=seu_usuario BASALT_BASE_DIR=/home/seu_usuario \
  ansible-playbook -i inventory.ini deploy_basalt.yml

# Opção 3: -e na linha de comando
ansible-playbook -i inventory.ini deploy_basalt.yml \
  -e service_user=seu_usuario -e base_dir=/home/seu_usuario

# Sem usuário (host_vars, env ou -e), o playbook falha no preflight —
# propositalmente.
```

## Requisitos do host (resumo)

- Driver NVIDIA **a partir do branch R580**.
- GPU Blackwell: série RTX 50 (sm_120 — verificada numa RTX 5090) ou GB10
  (sm_121 — DGX Spark / RTX Spark). O preflight do playbook aceita
  qualquer uma das duas; a lista completa está nos requirements do
  repositório do Basalt.
- ~128 GB de RAM é confortável: a tabela n-gram (~10,7 GiB, `ple-io: ram`),
  os experts que derramam da VRAM e o KV pool elástico vivem na RAM.
- Disco: o pack NVFP4 tem **34,4 GB** (+ ~3,8 GB da imagem).

## Deployment manual (sem Ansible)

```sh
BASE=/home/seu_usuario   # diretório-base do deployment

# 1. Compila a imagem (alguns minutos; clona o Basalt main e compila os
#    kernels CUDA)
apptainer build "$BASE/basalt.sif" basalt.def

# 2. Baixa o pack do modelo (arquivo único no HF; nada é buscado no start
#    do serviço)
mkdir -p "$BASE/basalt/models"
wget -c -O "$BASE/basalt/models/Qwen4-35B-A3B-NVFP4.basalt" \
    https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt

# 3. API key
openssl rand -hex 32 > "$BASE/basalt/api_key.txt"
chmod 600 "$BASE/basalt/api_key.txt"

# 4. Config + unit
cp basalt_config.json "$BASE/basalt/"
# a unit é um template: copie basalt.service.j2 preenchendo os placeholders
# {{ service_user }}, {{ data_dir }} e {{ sif_path }}, e instale o resultado
# como /etc/systemd/system/basalt.service
sudo systemctl daemon-reload
sudo systemctl enable --now basalt
```

## Verificação

```sh
python3 -c "import urllib.request,json; print(json.load(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=10)))"
# aguarde "loaded": true e então:

BENCH_KEY_FILE="$BASE/basalt/api_key.txt" python3 bench.py
# ou: BENCH_USERS=8 BENCH_KEY_FILE=... python3 bench.py
```

O `/health` não exige key (readiness probe); tudo sob `/v1/*` exige
`Authorization: Bearer $(cat "$BASE/basalt/api_key.txt")`. As APIs OpenAI-
e Anthropic-compatible compartilham a porta; web UI em `/`, Swagger em
`/docs`.

## Notas de tuning

- **Mais usuários:** aumente `max-running` (1–64). As janelas de batch e os
  buffers de slot são dimensionados no start, então mais slots reservam um
  pouco mais de memória. O log de start reporta
  `engine.batch_slots_granted` vs `_asked` em `/metrics` se a placa não
  comportar.
- **Contexto maior:** `max-context` vai até 1.048.576 (janela nativa, sem
  truques de rope). O KV pool é elástico — cada slot paga apenas pelas
  células que a conversa realmente preenche. Decode com 1M cheio é ~156
  tok/s vs ~390 com prompts curtos.
- **Formatos de KV:** `int8` (atual) é a recomendação. `nvfp4` corta o KV
  pela metade e mantém todos os experts na VRAM mesmo com 1M cheio na 5090,
  com ~+0,004–0,008 de KLD e leitura de prompt ligeiramente mais lenta;
  teste antes de trocar.
- **Sampling:** os defaults do pack já servem bem para chat (temp 1.0,
  top-p 0.95, top-k 20, min-p 0), então nada é definido no config.
- **Drafting:** DFlash 2 com `--spec 8` vem ligado por default —
  speculative decoding com saída greedy bitwise idêntica ao decoding
  simples.
- **Comportamento de fila:** requests além dos slots entram em fila e são
  admitidos conforme o KV pool tem espaço; não há 429 rígido a menos que
  você defina `max-queue` no bloco `server`.
- **Alternativa loopback-only:** se nada fora do host jamais se conectar,
  defina `"host": "127.0.0.1"` no `basalt_config.json` e remova o
  argumento `--api-key-file` da unit.

## Caveats vs um servidor GGUF

O Basalt serve o pack **NVFP4** (experts em 4 bits nas tensor cores de
Blackwell, projeções densas em int8), não um GGUF. A qualidade é comparável
(KLD medido publicado na documentação de precisão do Basalt), mas as saídas
não são bitwise idênticas a um servidor GGUF.
