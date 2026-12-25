# Basalt — Blackwell-native inference engine

Deployment of Basalt serving Qwen4-35B-A3B (NVFP4 pack) on one RTX 5090:
multi-user (continuous batching, up to 64 slots) with 256K context per slot,
packaged as an Apptainer image + systemd unit, deployed via Ansible.

## When to use Basalt

Basalt fits when **all** of these hold:

| Requirement | Check |
|---|---|
| **NVIDIA Blackwell GPU (sm_120)** — RTX 5090 verified; Basalt does not run on other GPUs | `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `12.0` |
| **Driver R580 branch or newer** | `nvidia-smi` header |
| **A Basalt-format model pack exists** on Hugging Face and the architecture is built into the image (this deployment builds `BASALT_MODELS=qwen4exp`; verified: `jesdga/Qwen4-35B-A3B-Basalt` NVFP4, 34.4 GB) | pack page on HF |
| **Workload is multi-user or long-context** — that's where the ~2–4× throughput and the elastic KV pool pay off | — |

**Prefer a different engine when:**

- The GPU is not Blackwell → llama.cpp (GGUF, broad hardware/model support)
  or Strata.
- The model has no Basalt pack → llama.cpp.
- Single-user, minimal-setup use → llama.cpp is simpler; Basalt's gains
  (batching, slot scheduling) go unused.
- The driver is older than R580 and cannot be upgraded.

## Measured performance (this deployment, RTX 5090)

Same host, same model class, before (llama.cpp UD-Q4_K_XL) vs after (Basalt
NVFP4) — full methodology in [BENCHMARK_BASELINE.md](BENCHMARK_BASELINE.md),
reproducible with `bench.py`:

| Test | llama.cpp | Basalt | Gain |
|---|---|---|---|
| Decode single-user | 246.7 tok/s | **336.4 tok/s** | 1.4× |
| Prefill ~17.5K tokens | ~9.9K tok/s | **38.3K tok/s** | 3.9× |
| 8 concurrent users | ~285 tok/s aggregate (4 users, queued, TTFTs 0.1→1.4s) | **603.7 tok/s aggregate, TTFTs all 0.1–0.2s, zero queue** | 2.1× with 2× the users |

## Files

| File | Purpose |
|---|---|
| `deploy_basalt.yml` | **Ansible playbook — the authoritative procedure** (two phases, see below) |
| `inventory.ini` | Target host definition (edit `ansible_host`/`ansible_port`/`ansible_user` per machine) |
| `basalt.def` | Apptainer definition; builds Basalt from source on the CUDA 13 runtime (carries cuBLAS, the only CUDA lib the engine loads) |
| `basalt_config.json` | Server config v2: int8 KV, 262,144 context, 8 concurrent slots, PLE table in RAM |
| `basalt.service` | systemd unit (`apptainer exec` + explicit binary — note `exec` does *not* run the image runscript) |
| `bench.py` | Benchmark: single-user decode, ~17.5K-token prefill, N concurrent users (`BENCH_USERS=N BENCH_MAXTOK=N`) |
| `BENCHMARK_BASELINE.md` | Measured llama.cpp baseline + Basalt post-cutover numbers |

## Two-phase deployment (playbook)

The prep and the cutover are split because the incumbent engine may hold the
GPU and the serving port:

**Phase 1 — preparation (no root, safe while another LLM service runs):**

```sh
ansible-playbook -i inventory.ini deploy_basalt.yml
```

Preflight (GPU/driver/disk) → copy files → build `basalt.sif` → download the
34.4 GB NVFP4 pack (resumable, log: `/tmp/basalt-download.log`) → generate
API key → install config. Nothing running is touched.

**Phase 2 — cutover (needs sudo on the target):**

```sh
ansible-playbook -i inventory.ini deploy_basalt.yml \
    -e cutover=true --ask-become-pass
```

Stops + disables the incumbent service (kept installed for rollback) →
installs `basalt.service` → starts it on :8080 → waits for `/health`
`loaded: true` (up to 15 min). **Any failure triggers the rescue block,
which restarts the incumbent service before failing.** SSH is never touched
by any task. Manual rollback at any time: restart the incumbent unit (it was
only disabled, not removed).

## Host requirements recap

- NVIDIA driver **R580 branch or newer**.
- RTX 5090 (sm_120 Blackwell).
- ~128 GB RAM comfortable: the n-gram table (~10.7 GiB, `ple-io: ram`),
  spilled experts and the elastic KV pool all live in RAM.
- Disk: the NVFP4 pack is **34.4 GB** (+ ~3.8 GB image).

## Manual deployment (without Ansible)

```sh
# 1. Build the image (several minutes; clones Basalt main and compiles CUDA)
apptainer build basalt.sif basalt.def

# 2. Download the model pack (single file on HF; nothing is fetched at service start)
mkdir -p /home/SEU_USUARIO/basalt/models
wget -c -O /home/SEU_USUARIO/basalt/models/Qwen4-35B-A3B-NVFP4.basalt \
    https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt

# 3. API key
openssl rand -hex 32 > /home/SEU_USUARIO/basalt/api_key.txt
chmod 600 /home/SEU_USUARIO/basalt/api_key.txt

# 4. Config + unit
cp basalt_config.json /home/SEU_USUARIO/basalt/
sudo cp basalt.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now basalt
```

## Verify

```sh
python3 -c "import urllib.request,json; print(json.load(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=10)))"
# wait for "loaded": true, then:

python3 bench.py                      # or: BENCH_USERS=8 python3 bench.py
```

`/health` needs no key (readiness probe); everything under `/v1/*` requires
`Authorization: Bearer $(cat /home/SEU_USUARIO/basalt/api_key.txt)`. OpenAI- and
Anthropic-compatible APIs share the port; web UI at `/`, Swagger at `/docs`.

## Tuning notes

- **More users:** raise `max-running` (1–64). Batch windows and slot buffers
  are sized at start, so more slots reserve a bit more memory. The start log
  reports `engine.batch_slots_granted` vs `_asked` in `/metrics` if the card
  can't hold them.
- **Bigger context:** `max-context` goes up to 1,048,576 (native window, no
  rope tricks). The KV pool is elastic — slots only pay for cells their
  conversation actually fills. Full-1M decode is ~156 tok/s vs ~390 short-prompt.
- **KV formats:** `int8` (current) is the recommendation. `nvfp4` halves KV
  memory and lets every expert stay in VRAM even at full 1M on the 5090, at
  ~+0.004–0.008 KLD and slightly slower prompt reads; test before switching.
- **Sampling:** the pack defaults already suit chat use
  (temp 1.0, top-p 0.95, top-k 20, min-p 0), so nothing is set in the config.
- **Drafting:** DFlash 2 with `--spec 8` is on by default — speculative
  decoding with greedy output bitwise identical to plain decoding.
- **Queue behavior:** requests beyond the slots queue and are admitted as the
  KV pool has room; there's no hard 429 unless you set `max-queue` in the
  `server` block.
- **Loopback-only alternative:** if nothing outside the host ever connects,
  set `"host": "127.0.0.1"` in `basalt_config.json` and drop the
  `--api-key-file` argument from the unit.

## Caveats vs a GGUF server

Basalt serves the **NVFP4** pack (4-bit experts on Blackwell tensor cores,
int8 dense projections), not a GGUF. Quality is comparable (measured KLD
published in Basalt's precision docs), but outputs are not bitwise identical
to a GGUF server.
