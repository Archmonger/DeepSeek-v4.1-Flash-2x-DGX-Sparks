<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0181`).

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 180 CUDA/Zig patches (`zig/patches-upstream/0001`–`0181`, no `0089`; `0001`–`0135` are upstream v1.6.1; `0136`–`0140` and `0144`–`0149` are this fork's: `0136` tool-call wrapper recovery, `0137` prefill checkpoints and keep-on-cancel, `0138`–`0139` `logprobs`/`prompt_logprobs`, `0140` short-request lane reserve, `0144` prefix-only NVMe restore for `SESSION_REWIND`, `0145` `O_DIRECT` reusable slab reader for prepared weights, `0146` `trimRam` covered-first eviction & 512-entry removed ring, `0147` SM121 `router_gemv` launch contracts & host unit test sync, `0148` batch-invariant zero-workspace `plain_blas` for decode `M<=64`, `0149` classify `SHORT_RESERVE_LANES` by uncached prompt tokens only; `0141`–`0143` are upstream PRs #315, #317 and #316, not yet in upstream main; `0150`–`0181` are upstream PRs merged in the 2026-12-28 sync, see CHANGELOG), TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision` on rank 0).
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, replicated `KV_SPLIT=0` (default): `1,790 B/token`, `2.62 GiB/rank`; split `KV_SPLIT=1`: `1,060 B/token`, `1.55 GiB/rank`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving **`~7.8–11.5 GiB` free RAM per Spark after load** (including GPU vision sidecar, with `v1.5.2` memory reclaim defaults).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, `SPARK_ATTIC=1`, `VISION=1`), all opt-in settings at their defaults. Each value is the median of 3 runs.

### Decode — SparkDash Structured (`400 tokens`, `temp 0.0`, thinking off, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **149.3** | **149.3** | `164ms` |
| **×2** | **219.8** | **114.1** | `297ms` |
| **×3** | **231.9** | **81.8** | `456ms` |
| **×4** | **275.0** | **74.7** | `625ms` |

### Decode — SparkDash Code (`2048 tokens`, `temp 1.0`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **106.0** | **106.0** | `345ms` |
| **×2** | **110.6** | **63.5** | `426ms` |
| **×3** | **128.0** | **47.2** | `555ms` |
| **×4** | **139.9** | **43.5** | `740ms` |

### Decode — SparkDash Prose (`2048 tokens`, `temp 1.0`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **63.4** | **63.4** | `252ms` |
| **×2** | **89.7** | **45.9** | `441ms` |
| **×3** | **106.7** | **36.6** | `447ms` |
| **×4** | **123.1** | **31.5** | `616ms` |

### Prefill — SparkDash

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **2K** | `2,069` | **3091.9** | `892ms` |
| **256K** | `262,164` | **2512.5** | `104.56s` |

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~2.62 GiB FP8 KV pool per Spark (`~7.8–11.5 GiB` free RAM after load with `v1.5.2` defaults).
- **Limit GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`) **if your sparks crash during use** due to thermal protection. The real fix is switching to better thermal paste and adding an [external blower chassis](https://www.stlfinder.com/3dmodels?search=dgx+spark+fan) with a [high static pressure fan](https://www.amazon.com/dp/B0DJDC74BP).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Docker BuildKit** on the head for heredocs and cache mounts. Builds may contact Docker Hub to resolve `docker/dockerfile:1` even with cached layers. The builder can reuse Zig caches across patch changes and keeps them and the Zig toolchain out of the runtime image.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
# Download the EXL3 mul1 checkpoint (198 GiB) to MODEL_DIR on the head; prepare.sh does not fetch it, only syncs it to the worker
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
./scripts/prepare.sh   # builds Docker image (0001-0181), syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test

# Or serve the DERISKED EXL3 variant (reuses the same packed Engram shards):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED=1 ./scripts/prepare.sh && DERISKED=1 ./start.sh
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./start.sh vision                                  # replace only the vision sidecar at the current endpoint
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
python3 tools/vision_order.py                       # optional, requires vision and eight images per request
python3 tools/vision_order.py --reuse               # optional, requires vision, two images and prompt caching
```

The optional order check sends 22 requests one at a time to the running server. It compares six single-color
controls with two sets of eight rotated galleries, including repeated colors. Use `--url`, `--model` and
`--api-key-file` as needed. No external images or downloads are involved. Each line is JSON. The summary
counts exact mappings by group and how often every slot names the first card's color. Exit status 0 means
all checks passed, 1 means at least one answer failed, and 2 signals a request error. An incorrect order
does not identify which part of the vision path caused it.

With `--reuse`, the check instead sends a fresh two-card prompt, repeats it exactly, then swaps only the
images. Run it on an idle server with sessions enabled. It checks the colors on all three requests and
requires at least 90% cached prompt tokens on the repeat. Missing or invalid usage on the repeat also
exits 1. The swap can reuse shared text, so only the colors determine its result. This measures the
server's reported prompt reuse, independently of the sidecar embedding cache.

### Run at boot (systemd user unit)

`systemd/dsv41-tensorfold.service` is an optional systemd **user** unit that starts and supervises the pair through `systemd/supervise.sh`. The wrapper waits up to 10 minutes for Docker on both Sparks after a cold boot, and adopts a pair that is already running instead of stopping it.

```bash
mkdir -p ~/.config/systemd/user
cp systemd/dsv41-tensorfold.service ~/.config/systemd/user/
# edit WorkingDirectory in ~/.config/systemd/user/dsv41-tensorfold.service to the absolute path of this checkout
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now dsv41-tensorfold.service
```

The user needs to run `docker` without `sudo` and reach the worker over SSH with keys (`ssh -o BatchMode=yes "$WORKER" docker info`). Run `scripts/prepare.sh` and one normal `./start.sh` boot first: the unit starts with `PREPARE=0` and expects the Docker image and prepared images to exist.

- Stop with `systemctl --user stop dsv41-tensorfold` (the unit's `ExecStop` runs `./stop.sh`); restart both ranks with `systemctl --user restart dsv41-tensorfold`.
- Exit codes pass through `supervise.sh`: `0` (graceful `./stop.sh`) leaves the unit stopped; non-zero (for example `137` from `memguard`, or `75` from a broken RoCE pair) restarts both ranks after `RestartSec=60s`.
- From power-on to an answering API: about 80–105 s on a warm cache, about 380 s on the first start after an image rebuild.

---

## Updating to v1.5.2 (Memory Reclaim Defaults)

All five `v1.5.2` engine memory reclaim fixes and the `#284` vision streaming/lazy-load fix are **enabled by default** and require **no Docker/Zig image rebuild** and **no `scripts/local.sh` edits** (reclaiming **`~3.5–5.2 GiB` per Spark** / `~7–10 GiB` cluster-wide with zero quality or speed loss).

### 1. Pull and restart

```bash
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
git pull
./start.sh restart
```

> **Note:** If you are upgrading from **before `v1.5.1`** (older patches than `0118`), `./start.sh restart` will automatically trigger `./scripts/prepare.sh` to rebuild the engine image. If you are already on `v1.5.1`, `./start.sh restart` skips the build completely and only restarts both containers + the vision sidecar.

### 2. Check `scripts/local.sh` for conflicting overrides (if any)

If you previously added manual overrides in `scripts/local.sh`, make sure none of these disable the new defaults:

- `ENGINE_NCCL_TRIM=0` (default `1` — caps NCCL from 128 to 8 NET/IB connections, saving `~1.13 GiB` shmem/Spark)
- `ENGINE_MALLOC_TUNING=0` (default `1` — returns `~1.4 GiB` of temporary boot heap back to Linux on both ranks)
- `ARENA=0` / `TF_DSV41_ARENA=0` (default `pack` — packs `~3,090` permanent boot GPU buffers into 1 contiguous mapping)
- `EX_STACKS=0` / `TF_DSV41_EX_STACKS=0` (default `1` — reads 258 expert `suh`/`svh` stacks in place, saving `0.55 GiB` GPU RAM/Spark)
- `STREAM_LAZY=0` / `TF_DSV41_STREAM_LAZY=0` (default `1` — releases `256 MiB` 1M-context stream top-k scratch when not streaming long prefills)
- Explicit `NCCL_MAX_NCHANNELS`, `NCCL_BUFFSIZE`, or `NCCL_PROTO` in your shell/`local.sh` override the corresponding `ENGINE_NCCL_TRIM` default cleanly.

### 3. Verify all fixes are active after restart

```bash
docker logs dsv41-1017-exl3-tf 2>&1 | grep -E "NCCL transport|expert stacks|device arena:|boot growth"
```

Expected output on each rank:
- `NCCL transport ... NET/IB (8 connections)` *(was `128 connections`)*
- `expert stacks (TF_DSV41_EX_STACKS): 258 stacks read in place, 0.55 GiB not allocated`
- `device arena: ... 3090 boot buffers packed, ... in 1 mapping(s)`
- `boot growth ... worst serving point` *(~`+2.3 GiB` higher `MemAvailable` per Spark vs `v1.5.1`)*

To opt out of any individual fix for A/B debugging, set its variable to `0` in `scripts/local.sh` (e.g. `ENGINE_NCCL_TRIM=0` or `ARENA=0`) and run `./start.sh restart`.

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

### General

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER` | *(set in `local.sh`)* | Worker SSH target |
| `FABRIC_PEER` | *(set in `local.sh`)* | Worker's ConnectX-7 IPv4 address |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on the head Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `WORKER_MODEL_DIR` | same as `MODEL_DIR` | Checkpoint directory on the worker Spark |
| `PREPARED_ONLY` | `0` | Opt-in prepared-only boot (`TF_DSV41_PREPARED_ONLY=1`): boot from verified `/prepared` images and `manifest.json` without raw checkpoint shards |
| `PREPARED_KEY` | unset | 64-hex-character key choosing one prepared image set when `/prepared` holds several (used with `PREPARED_ONLY=1`) |
| `BUILD_JOBS` | `4` | Parallel jobs for the native stages of the `zig/Dockerfile` image build (`libjpeg-turbo`, `libwebp`, `dsv41-serve`, `dsv41-assets`/`dsv41-engram-pack`, `grammar`); validated as a positive integer by `scripts/prepare.sh`, does not change `image_hash()`. Lower it (e.g. `1`) to keep RAM/CPU headroom on a serving host, raise it on a bigger builder |
| `HOST` | `0.0.0.0` | API bind address |
| `PORT` | `8888` | API port |
| `SERVED_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model name |
| `API_KEY` | `0` | `1` requires a bearer key read from `API_KEY_FILE` (`--api-key-file`) |
| `API_KEY_FILE` | `~/.local/state/dsv41-tensorfold/api-key` | Key file used when `API_KEY=1` (kept at mode `600`) |
| `CACHE_ROOT` | `~/.cache/dsv41-tensorfold` | Root for assets, runtime caches, sessions and logs |
| `LOG_KEEP` | `10` | Saved engine logs kept per Spark |
| `STALL_EXIT_S` | `300` | Seconds without progress before the engine exits so it can be restarted (`TF_DSV41_STALL_EXIT_S`) |

### Context and scheduling

| Setting | Default | Description |
| --- | --- | --- |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**; independent of `POOL_TOKENS` — lowering `CONTEXT` alone does not free KV pool RAM) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `2.62 GiB/rank` with the default `KV_SPLIT=0`, `1.55 GiB/rank` with `KV_SPLIT=1`); lower this explicitly (e.g. `1048576` or `786432`) to reclaim KV memory |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `MAX_TOKENS` | `262144` | Largest `max_tokens` a request may ask for (`--max-tokens`) |
| `KV_SPLIT` | `0` | `0` replicates the compressed MLA KV on both ranks. `1` splits it across ranks (`1,060` vs `1,790 B/token`, about `1.1 GiB/rank` less for the 1.5M pool) at a speed cost measured on this pair: prefill unchanged, decode about `0.5–2%` lower at C1 and `1–5%` lower at C4, and C4 decode during a 64K prefill `5–8%` lower (`148–155` vs `161–164 tok/s`) |
| `TOP_CACHE` | `0` | Cache up to 4,096 keys per row during final selection and terminate radix passes once the winners are known. Sort 512 positions with warp shuffles. |
| `STREAM_DIRECT` | `0` | Skip the gather for 2–32 splits of 512 winners. Requires `TOP_CACHE=1`. Other cases retain the existing layout. |
| `SHORT_RESERVE_LANES` | unset (`0`) | Lanes kept for short requests (`0140`+`0149`): a long request waiting for lanes or KV pool pages lets short ones behind it start (`0` = FIFO) |
| `SHORT_MAX_TOKENS` | `8000` | Largest uncached prompt token count that counts as short for `SHORT_RESERVE_LANES` (`0149`: ignores `max_tokens` so cached resumes with default `max_tokens` are not blocked) |
| `PREFILL_OLDEST_PCT` | unset (`0`) | Optional minimum share (`0`–`100`) of an eligible prefill round kept for the oldest admitted prompt (try `25` if long prompts starve behind repeated short ones; larger values can delay short prompts; see [#238](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/238)) |
| `PREFILL_SHARE` | unset (`0.5`) | Share of the time a prompt being read gets while other streams decode (above `0`, at most `1`; higher = prompts are read faster, the other streams write slower; `1` = one decode step per piece, as before `0120`) |

### Reasoning and output

| Setting | Default | Description |
| --- | --- | --- |
| `THINKING` | `1` | Thinking on by default (a request can turn it off) |
| `REASONING_EFFORT` | `high` | Default effort when a request omits `reasoning_effort`: `low`, `medium`, `high`, `xhigh` or `max`. Each sets the share of the thinking budget: `low`=0.50, `medium`=0.75, `high`=0.75, `xhigh`=0.75, `max`=1.00 (requests may also send `minimal`=0.50, `none` = thinking off, or a number `1`–`100`) |
| `THINKING_BUDGET_LOW` | `0` | Opt-in reasoning token cap for `low` effort (`--thinking-budget-low`) when a request omits `thinking_budget` (`0` disables) |
| `THINKING_BUDGET_MEDIUM` | `0` | Opt-in reasoning token cap for `medium` effort (`--thinking-budget-medium`) when a request omits `thinking_budget` (`0` disables) |
| `LOOP_GUARD` | `1` | Adds the engine's `--loop-guard`: closes an open think block that repeats itself verbatim (`0` leaves replies unchanged) |
| `LOOP_GUARD_STOP` | `0` | `1` adds `--loop-guard-stop` (requires `LOOP_GUARD=1`): finishes generation where a reasoning loop fires instead of forcing `</think>` and answering (`#330`) |
| `TOOL_GRAMMAR` | `0` | `1` exports `TENSORFOLD_TOOL_GRAMMAR=1` to enable grammar enforcement on `tool_choice: "auto"` requests (`0` keeps auto tool calls unconstrained; `TENSORFOLD_TOOL_GRAMMAR` env also supported) |
| `TOOL_NONE_GRAMMAR` | `0` | Opt-in (`#336`): `1` exports `TENSORFOLD_TOOL_NONE_GRAMMAR=1` to suppress DSML openers during decode under `tool_choice: "none"` (uses whole-reply `excludes` on `｜DSML｜` / `< | DSML |`, so literal DSML mentions in prose and code fences are also blocked; `0` strips suppressed envelopes post-hoc) |
| `TOOL_NAME_ALIAS` | `0` | Opt-in `0141`: `1` exports `TENSORFOLD_TOOL_NAME_ALIAS=1` to map an unoffered DSML invoke name to the unique offered `<prefix>_<name>` or synonym (`bash`/`shell`, `read_file`/`read`, `write_file`/`write`, `edit_file`/`edit`) when its arguments fit `parameters` (`0` keeps unoffered invokes as text). Off by default: a guessed name can run a tool the model did not mean |
| `TEMPERATURE`, `TOP_P`, `TOP_K`, `MIN_P` | unset | Optional server-default sampling flags (`--temperature`, `--top-p`, `--top-k`, `--min-p`) used when requests omit them (e.g. `TEMPERATURE=0.6`, `TOP_P=0.95`, `TOP_K=20` for long-context tool-heavy sessions; unset keeps engine defaults) |
| `GRAMMAR` | `1` | Grammar-constrained output for `response_format` / tool schemas (`TF_DSV41_GRAMMAR`) |

### Prompt cache (sessions)

| Setting | Default | Description |
| --- | --- | --- |
| `SESSIONS` | `1` | Prefix KV caching across requests |
| `SESSION_SLOTS` | `1` | Keep cached prefixes for all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`) |
| `SESSION_RAM_MIB` | `256` | Host RAM (MiB) for spilled session state (`TF_DSV41_SESSION_RAM_MIB`) |
| `SESSION_DISK_GIB` | `64` | NVMe space (GiB) under `/sessions` for spilled session state (`TF_DSV41_SESSION_DISK_GIB`) |
| `SESSION_DISK` | `1` | NVMe session tier (`1`: mounts `/sessions` on both Sparks; `.tfs` files store unencrypted prompt token IDs and persist across `./stop.sh`; `0` keeps sessions RAM-only with no disk writes or `/sessions` mount) |
| `SESSION_DISK_KEEP` | `2` | Startup folder retention (`2` newest identity folders kept on each Spark while both ranks are stopped; deletes older ones, and more down to 1 if a full new folder plus 8 GiB headroom would not fit; `all` disables deletion) |
| `SESSION_DISK_FLOOR_GIB` | unset (`8`) | Free space in GiB that the session store leaves alone on each Spark (`0164`). Below it, or when the disk is full, a chat is dropped from the cache instead of failing the request (`0`: no check) |
| `SESSION_ASYNC` | unset (`0`) | `1` (opt-in): chats evicted from RAM are written to NVMe in the background, and a chat being resumed is read before queued writes (`0169`, `0170`). `0` (default): each write finishes before the request that caused it goes on. Background writes trade crash durability and I/O contention for lower eviction latency |
| `PREFILL_OWE_ALONE` | `0` | `0`: prompt pieces read while no other stream is decoding owe no fairness debt to streams that join later (`0167`); `1`: legacy behavior |
| `SESSION_REWIND` | `1` | `0143`+`0144`: a prompt that changed in the middle (edited, shortened or forked chat) resumes at the page where it parts from a saved RAM or NVMe state, after re-running 2,672 rows, instead of being read again from an older state or the start; only used when it saves more than twice those rows; `0` disables |
| `SESSION_SKIP_COVERED` | `1` | Drop already-covered intermediate turns from RAM instead of parking redundant full snapshots to NVMe (`TF_DSV41_SESSION_SKIP_COVERED`; with `0146`, `trimRam` drops covered turns before evicting uncovered idle chats) |
| `SESSION_DELTA` | `1` | Park growing conversations as NVMe deltas stacked on their restored base file (`TF_DSV41_SESSION_DELTA`; `0` writes full standalone `.tfs` files) |
| `SESSION_MARKS` | `1` | `1` saves extra prompt snapshots at the system block and a rewind point (`0090`; `0` disables) |
| `SESSION_RESIDENT_GIB` | unset | Optional limit in GiB on idle session state kept in the KV pool (unset = unlimited, `0` = none idle; overrides `--prompt-cache-gib`; lower values leave more pool headroom and may increase restores) |

### Vision

| Setting | Default | Description |
| --- | --- | --- |
| `VISION` | `1` | GPU vision/video sidecar (`dsv41-vision`) |
| `VISION_ON_WORKER` | `0` | `0` runs the sidecar on the head; `1` always on the worker; `auto` offloads to the worker over CX7 whenever the worker has at least `VISION_AUTO_MARGIN_GIB` more available RAM than the head |
| `VISION_AUTO_MARGIN_GIB` | `1.0` | RAM margin (GiB) the worker must have over the head for `VISION_ON_WORKER=auto` to offload |
| `VISION_MAX_IMAGES` | `50` | Images/video frames per request; on tight hosts with large multi-image batches, `32` bounds peak rank-0 embedding memory |
| `VISION_MAX_ROWS` | `40000` | Vision embedding rows per request (sidecar `--max-rows`) |
| `VISION_WARMUP` | `1` | `1` encodes one synthetic 640×480 image before listening so the engine's startup memory check sees first-use RSS (allow extra time in `VISION_WAIT`; no effect while `VISION_IDLE_UNLOAD_S>0`, and an explicit `VISION_WARMUP=1` then warns) |
| `VISION_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to the vision sidecar only to reduce retained host memory (`0` disables) |
| `VISION_EMBED_CACHE_MIB` | `0` | Opt-in bounded CPU LRU embedding cache in `vision_encoder.py` (`0`–`4096` MiB of BF16 payloads; `0` disables; cleared on idle unload; retained across requests in sidecar process memory) |
| `VISION_ADAPTIVE_TOKENS` | `0` | Opt-in (`1` passes `--adaptive-tokens`): lowers every image's token cap to an equal share of the request's `max_rows` instead of failing with `too_many_rows`. Off by default because the equal share can downscale images that would have fit at full detail |
| `VISION_IDLE_UNLOAD_S` | `0` (`60` on worker) | Idle timeout in seconds (`0`–`999999`) before `vision_encoder.py` unloads vision weights (`60` by default whenever placed on the worker via `VISION_ON_WORKER=1` or `auto`, `0` on head unless set explicitly; nonzero also skips startup `VISION_PRELOAD` so weights stay off the host during boot; forwarded as `--idle-unload-s`) |

### Speculative decoding

| Setting | Default | Description |
| --- | --- | --- |
| `DRAFTS` | `1` | DSpark speculative decoding (`DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `CALIB_FILE` | unset | Pin a draft cost table for a controlled comparison. Use a container path under `/cache/` on rank 0. The default `CALIB=zig` and modes `cached` and `real` honor this setting. Modes `measure` and `default` ignore it. |
| `DSPARK_WIDTH` | `5` | DSpark draft width |
| `DSPARK_NARROW` | `3` | DSpark narrow draft width |
| `COPY_DRAFTER` | `1` | Priced suffix copy-drafting |
| `COPY_FIRST` | `1` | Skip the DSpark drafter on copy hits |
| `PREDICTION` | `1` | OpenAI `prediction` field support |
| `PREDICTION_MAX` | `65536` | Largest accepted `prediction` text (tokens) |
| `LOOKUP` | `1` | Prompt/output lookup drafting (`TF_DSV41_LOOKUP`) |
| `LOOKUP_MIN` | `4` | Shortest match (tokens) that lookup drafting uses (`TF_DSV41_LOOKUP_MIN`) |
| `LOOKUP_MAX_ROWS` | unset (`16`) | Optional per-stream lookup/copy window including current token (`2`–`16`, maps to `TF_DSV41_MAX_ROWS`; smaller windows can trade copy throughput for batch stability) |

### Performance

| Setting | Default | Description |
| --- | --- | --- |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning (lossy; set empty `EXPERT_TOPP=` for full unpruned routing) |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 E4M3 Tensor Core (`QMMA.16832`) EXL3 `mul1` dense prefill (`M >= 128`, `K2=10/12`; lossy, not bit-exact; `0` restores FP16 dense prefill) |
| `PF_MOE_FP8` | `0` | Opt-in `0129` native `sm_89+`/`sm_121` FP8 Tensor Core (`QMMA.16832`) routed MoE EXL3 prefill (`TF_DSV41_PF_MOE_FP8`, all 7 widths `K2 ∈ {3,4,5,6,7,8,10}`; requires `GM_V2 != 0`) |
| `PF_MOE_BF16_Y`, `PF_MOE_FP16_Y` | `0`, `0` | Opt-in narrow `y` (`2 B` instead of `4 B` FP32) for routed MoE prefill `down2` → `combine_add` (`0172`, `PF_MOE_BF16_Y` also covers `0130` BF16 output + `combine_add_bf16`; decoupled from `PF_MOE_FP8=1` on the default FP16 `x3gm3` path; `+2.0%` 100K cold prefill / `-3.2%..-3.8%` 195K needle, `0 B` extra VRAM, **not bit-exact** — prefer `PF_MOE_BF16_Y=1`; see [Opt-in Narrow-`y` MoE Prefill](#opt-in-narrow-y-moe-prefill-pf_moe_bf16_y--pf_moe_fp16_y)) |
| `PF_ROUTER_TC` | `0` | Opt-in `0130`: cuBLASLt BF16→FP32 Tensor Core prefill MoE router |
| `ROUTER_EXACT` | unset (`1`) | `1` (default): bit-exact 2D-tiled FP32 SIMT prefill MoE router GEMM, same router logits as the old path (`0168`); `0` uses the previous path. Active when `PF_ROUTER_TC=0` |
| `PF_WS_KEEP` | `0` | Opt-in `0130`: keep the 4K prefill workspace allocated (`PF_WS_FLOOR_GIB` guard) |
| `PREFILL_ROWS` | unset | Optional prompt segment size for asset generation and both ranks. Use multiples of 16 from 32 to 2048, or 4096 with `PF_4K=1`. Changing this can change which Triton kernels are needed. Leave preparation on automatic and use `./start.sh restart` to rebuild missing kernels. |
| `ENGRAM_WKV_FP8` | `0` | Opt-in `0132` FP8 E4M3 `engram.wkv` (`1` for `2×` Engram decode, `-157 MB/rank`; default `0` keeps BF16) |
| `PREFETCH_LATE` | unset (`0`) | `1`: the Engram rows of a prompt's next piece are asked for behind the running piece's launches instead of in front of them (`0152`; requires `PREFETCH_AHEAD=1`), so the GPU does not wait for that while a prompt is read beside a reply being written; same bits |
| `GM_AHEAD` | unset (`0`) | `1`: the expert kernels that read a prompt fetch their weights into the GPU's L2 4 (gate/up) and 8 (down) stages ahead (`0153`, needs `GM_V3=1`); about 20 % less time a layer's experts at 2,048 rows, same bits |
| `ENGRAM_X8` | unset (`0`) | `1`: also holds the two `engram.wkv` matrices in 8 bits, every value exact, and uses them for windows of 2 to 16 rows (`0154`); same output bytes as cuBLASLt, compared at every start; about `157 MB/rank` more |
| `X3LD_EPI_PD_GU`, `X3LD_EPI_GU_WIDE`, `X3LD_EPI_GU_FILL` | unset (`1`, `0`, `0`) | Gate/up half of the fused expert kernel (`0155`): tiles read ahead (`2`), four columns an access and one atomic (`1`), column blocks of the down half's weights that idle blocks fetch into L2 (`1`, `2` or `4`; needs the other two); same bits |
| `PREPARED_READERS`, `ADMIT_READERS` | unset (`1`, `1`) | Threads for the two serial parts of a start: reading the prepared weights (`0157`, above `1` straight from the drive, past the page cache; try `4`) and checking every quantized group's codebook mark (`0158`; try `16`). Every check stays |
| `CUDA_FUSE_DEC` | `1` | Bit-exact native CUDA `dsv41_engram_fuse_dec` (`7.6×`; `0` uses Triton `_fuse_dec`) |
| `GRAPHS` | `1` | CUDA graphs for decode rounds (`TF_DSV41_GRAPHS`) |
| `GRAPHS_MAX` | `24` | CUDA row/decode graph keys per cache (`24` keys = up to `48` split graphs; `0` disables) |
| `PROGRAMS_MAX` | `64` | Host program arenas per cache (`0` unlimited) |
| `DRAFT_GRAPHS_MAX` | unset (`64`) | DSpark draft graphs per cache (`0` disables) |
| `COMM_BACKEND` | `roce` | Rank-to-rank transport (`TF_COMM_BACKEND`) |

### Memory

| Setting | Default | Description |
| --- | --- | --- |
| `MIN_AVAIL_GIB` | `110` | Available memory (GiB) each Spark needs before startup (`0` skips the check) |
| `FLOOR_GIB` | `3.5` | Memory admission floor (GiB available) |
| `FLOOR_HARD_GIB` | `2.0` | Hard memory admission floor (GiB available) |
| `SERVE_DIP_GIB` | `2.0` | Serve-dip reserve (`4.0 GiB` plus `POST_BOOT_GIB` required after startup) |
| `MEMGUARD_GIB` | `2.0` | `memguard` watchdog threshold (GiB available) |
| `GRAPH_FLOOR_GIB` | `3.5` | Minimum available memory for new CUDA graph captures (`max(3.5, FLOOR_HARD_GIB+0.0625, PF_WS_FLOOR_GIB+0.125)`) |
| `PF_WS_FLOOR_GIB` | `3.0` | Projected remaining memory required for optional 4K/TBO workspace allocations (`max(3.0, FLOOR_HARD_GIB)`); other serving allocations can still reduce available memory below these thresholds |
| `POST_BOOT_GIB` | unset (`0`) | Optional reserve (`TF_DSV41_POST_BOOT_GIB`) for post-boot memory growth (CUDA graphs, host programs, Engram cache, held sessions); checked in the post-boot admission check (`idle - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB`) |
| `ENGINE_NCCL_TRIM` | `1` | `1` (default) caps NCCL from 128 to 8 NET/IB connections (`NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, and `NCCL_PROTO=Simple` under `COMM_BACKEND=roce`), reclaiming `~1.13 GiB` shmem/Spark (`0` disables; explicit `NCCL_*` env vars override) |
| `ENGINE_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to both engine containers so `~1.4 GiB` of boot weight/RoPE scratch returns to Linux (`0` disables) |
| `ARENA` | `pack` | `TF_DSV41_ARENA=pack` (default) packs all permanent boot GPU buffers into 1 contiguous mapping (`0.9–2.1 MiB` slack); set `0` to disable |
| `EX_STACKS` | `1` | `TF_DSV41_EX_STACKS=1` (default) reads 258 routed+shared expert `suh`/`svh` stacks in place, saving `0.55 GiB` GPU RAM/Spark (`0` disables) |
| `STREAM_LAZY` | `1` | `TF_DSV41_STREAM_LAZY=1` (default) allocates the `256 MiB` 1M-context stream top-k scratch only while streaming prefills run and releases it afterward (`0` disables) |
| `STREAM_SEARCH` | `0` | Set to `1` with `STREAM_RB=2` to use `tools/stream_search/stream_search.cu` for long prompts. Preparation compares each eligible Triton kernel on the GPU and stops if any list differs in keys or scores, no eligible kernel exists, or installation fails. Set to `0` and rerun `scripts/prepare.sh` to restore the saved originals after a partial install. |
| `SPARK_ATTIC` | `auto` | Optional [spark-attic](https://github.com/bertholomus/spark-attic) GB10 display carveout (`auto` borrows unused display memory per rank whenever `atticd` is ready; `1` requires it on both ranks; `0` disables it) |
| `SPARK_ATTIC_MIB` | `auto` | Display memory (MiB) to borrow per rank |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

### Prepared-Only Boot (`PREPARED_ONLY=1`)

After the first boot writes prepared images, you can reclaim ~199 GiB of raw checkpoint disk space per Spark:

1. Start once with the full checkpoint present and `PREPARED_ONLY=0` (default) so each rank writes its prepared images and `manifest.json` into `PREPARED_DIR` / `WORKER_PREPARED_DIR`. Repeat this step after any engine or patch update.
2. Keep `config.json` and the tokenizer files in `MODEL_DIR` on rank 0 (the HTTP frontend still reads them). If `VISION=1`, keep `model.safetensors.index.json` and the vision weight shard(s) on the node hosting `dsv41-vision` (or set `VISION=0` for fully checkpoint-free serving on both Sparks).
3. Set `PREPARED_ONLY=1` in `scripts/local.sh` (and optionally `PREPARED_KEY=<64-hex>` when `PREPARED_DIR` contains more than one prepared key). `prepare.sh` skips syncing raw checkpoint shards to the worker, and any manifest or image mismatch fails closed.

### Tool-call troubleshooting

If a required tool repeats until the output limit, try **full expert routing** before changing the parser. Set `EXPERT_TOPP=` (explicitly empty, not omitted) in `scripts/local.sh`, leave `ADAPT_BYPASS` automatic, then restart both ranks. The default threshold is 0.85; the empty override removes backbone pruning and changes automatic `ADAPT_BYPASS` from 0 to 4. Remove the override and restart to revert.

Compare the same one-city weather request with `tool_choice` set to `required` and `auto`, both streamed and non-streamed. Check for one structured call, no literal tool tags in content, and a successful follow-up after returning the tool result. On one fine-tuned 1214 model the default produced 1,260 identical calls in a single required response (32,768 tokens). Full routing passed all four cases through a 30-minute mixed run. This is a diagnostic, not a guarantee across checkpoints. It can cost throughput; measure on your prompts.

### Single-Stream (`C=1`) Low-Latency Profile

If your pair primarily serves a single interactive chat or coding agent stream (`C=1`), see [`scripts/local.sh.c1-example`](scripts/local.sh.c1-example) for an opt-in low-latency preset (keeps the stock `EXPERT_TOPP=0.85` setting; note that backbone expert top-p pruning is lossy, not unpruned bit-exact):

- Uses `PARALLEL=2` (avoid `PARALLEL=1`, which disables `slot_drafts` / `MARKOV_FP8`), `LOOKUP_MIN=3`, `DSPARK_NARROW=0`, `DSPARK_FORCE_W=5`, `MHC_PROJ_MIN_ROWS=2`, `ROCE_BLOCKS=8`, `L2PF_O_NO_IX=1`, `COEF_LATE=1`, `LIN2_CLUSTER=1`, `DENSE_PDL=1`, and `SESSION_RAM_MIB=512` (`+256 MiB` host RAM over stock default).
- Pins `ROCE_CPU=18` to a GB10 Cortex-X925 P-core (verify your host's core map with `lscpu -e=CPU,MODELNAME,MAXMHZ`).
- Enables 4K prefill (`PF_4K=1`, `PF_WS_SHARE=1`, `GM_GU2=1`, `PREFILL_PIECES=0`) on the `1.5M` KV pool — run `./scripts/prepare.sh` once after enabling `PF_4K=1` to compile the 4K Triton AOT cubins (omit `PREFILL_PIECES=0`/`PF_4K` for multi-user `C>=2` interactivity).
- With `PREFILL_PIECES=0`, replay prefill checks for cancellation every 4K rows in this profile (8K with `PF_TBO=1`). A disconnect does not interrupt a running GPU operation or create a new cache checkpoint. Keep `PREFILL_PIECES=1` to let other streams decode during long prompts.
- Author-reported results on 2× DGX Spark (`v1.4.2` + `#236` FP8 scratch fix, driver `595.112.07`, `1.5M` pool, `VISION=1`, passing author's math/code/parallel-tool/`103K` 3-needle gate): `3,010–3,182 tok/s` `50.5K` cold prefill, `3,039 tok/s` `103K` cold prefill, `71.6 tok/s` greedy prose (`T=0`), `82.4 tok/s` sampled prose (`T=1`), `120.5 tok/s` fresh code, `189.6 tok/s` history edit, and `216.8 tok/s` OpenAI `prediction` copy-edit.

#### Hold draft costs fixed while tuning

Changing `L2PF_PACE_GBPS` changes TensorFold's calibration key. A new timing measurement can change the draft depth and the resulting greedy token sequence. To compare prefetch settings with the same costs, start the baseline profile and copy the `/cache/calib/calib-zig-…json` path from the head's `dsv41 draft costs` log line into `CALIB_FILE` in `scripts/local.sh`. The file lives under `$RUNTIME_CACHE_DIR/calib/` on the head.

For a text-heavy workload, try `L2PF_PACE_GBPS=210` and `VISION_IDLE_UNLOAD_S=300` with that table pinned. The first image after an idle unload pays the vision load time. Run `./start.sh restart`, check the logged table path, and repeat the same prompts with `tools/bench.py` and `tools/exact.py`.

An explicit file bypasses automatic table selection. Keep the same model, engine, slot count and transport for the comparison. Remove `CALIB_FILE` and restart to resume automatic selection.

### Many-Agents (`C=6`) Profile

If 5–6 clients work at once (for example coding agents with subagents), set `PARALLEL=6` in `scripts/local.sh` and run `./scripts/prepare.sh` once: the AOT kernels differ for 6 slots (about 18 minutes on a pair whose image, weights and Engram are already in place). With 4 or fewer clients keep `PARALLEL=4`.

- Measured on `v1.5.2` (`f8a3630`), 2× DGX Spark, `DERISKED=1`, recipe defaults except `VISION=0`, with 6 clients (each a multi-turn chat starting at 16K–96K tokens of context, 12 turns with ~600-word answers at `T=1.0`, plus two cold 21K-token prompts arriving during the run).
- Same total output with both settings (`~51–56 tok/s`).
- 95th-percentile time to first token `9.1–9.9 s` instead of `17.2–18.3 s`; worst `11.8 s` instead of `19.7 s`.
- Each stream is ~25% slower while all six write (`12–13` instead of `17 tok/s`); lowest free memory is unchanged (`6.9–7.2 GiB` per Spark).

### Opt-in Narrow-`y` MoE Prefill (`PF_MOE_BF16_Y` / `PF_MOE_FP16_Y`)

By default (`PF_MOE_BF16_Y=0`, `PF_MOE_FP16_Y=0`), routed MoE prefill writes `down2` output `y` in FP32 (`4 B/elem`) and reads it back in `combine_add`, keeping prefill bit-exact against reference. Patch `0172` decouples BF16/FP16 routed `y` from `PF_MOE_FP8=1` and adds dedicated `x3gm3` FP16-compute narrow-epilogue kernels (`dsv41_x3gm3_dn_bf16`, `dsv41_x3gm3_dn_f16`, `tf_exl3_combine_add_bf16`, `tf_exl3_combine_add_f16`; `0` spills on `sm_121`, `0 B` extra VRAM), halving routed `y` DRAM traffic across all 59 MoE layers on the default `PF_MOE_FP8=0` path.

**Why both default OFF:** Narrowing `y` from FP32 to 16-bit rounds each routed expert's down-projection before the weighted top-6 sum in `combine_add` (which still accumulates in FP32). Functional quality passes all checks below, but greedy and batch-invariance reproducibility are **not bit-exact**.

**Measured on 2× DGX Spark (`sm_121`, `PARALLEL=4`, `PF_MOE_FP8=0`, `ROUTER_EXACT=1`):**

| Mode | 100K Cold Prefill | 195K Needle (`needle.py`) | Functional Gates (`validate.py` + `toolcheck.py`) | Exactness (`exact.py` `det23_mis`) | `validate.py` `conc == solo` | Dynamic Range / Overflow | VRAM / Decode Delta |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| **Default (FP32 `y`)** | `2,913 tok/s` | `74.95 s` (`CORRECT`) | PASS (`text/thinking/tool/image/video/long`) | **`0/23`** (`D=1` & `D=0`, bit-exact) | `8/8` | FP32 (`±3.4e38`, 23-bit mantissa) | Baseline |
| **`PF_MOE_BF16_Y=1`** *(recommended opt-in)* | **`2,968 tok/s` (`+2.0%`)** | **`72.53 s` (`-3.2%`, `CORRECT`)** | PASS (`text/thinking/tool/image/video/long`) | `19/23` (`D=1`) — **not bit-exact** | `3/8` | **FP32 exponent (`±3.4e38`, 7-bit mantissa; no FP16 ceiling)** | `0 B` / `0` decode regression |
| **`PF_MOE_FP16_Y=1`** *(experimental)* | **`2,970 tok/s` (`+2.0%`, 4-start ABBA 95% CI `[+1.6%, +2.3%]`, `A/A=0.2%`)** | **`72.13 s` (`-3.8%`, `CORRECT`)** | PASS (`text/thinking/tool/image/video/long`) | `18/23` (`D=1`), `15/23` (`D=0`) — **not bit-exact** | `3/8` | **FP16 ceiling `±65,504`** (10-bit mantissa; saturates/overflows if an expert output exceeds `65,504`) | `0 B` / `0` decode regression |

**How to decide:**

- **Keep both OFF (`0`, default)** if you rely on bit-exact greedy (`T=0`) regression suites, strict `concurrent == solo` batch invariance, or want zero precision drift.
- **Set `PF_MOE_BF16_Y=1`** in `scripts/local.sh` if your workload is prefill-heavy (long coding-agent prompts, 100K–200K+ RAG/document reads), you run sampled decoding (`T>0`) or do not need bit-exact `T=0` parity, and you want `+2.0%` cold prefill (`~3.2%` faster 195K reads) without turning on lossier `PF_MOE_FP8=1`.
- **Prefer `PF_MOE_BF16_Y=1` over `PF_MOE_FP16_Y=1`:** both deliver essentially the same `+2.0%` throughput, while BF16 preserves FP32's full exponent range and avoids FP16's `65,504` overflow ceiling on rare outlier activations.
- **Precedence / interaction:** set only one of the two knobs (if both are `1`, the engine warns and selects FP16 `y`). With `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1` uses the FP8 `down2` BF16 path for `P >= 64` and falls back cleanly to `gm3DownBf16` for small `P < 64`; `PF_MOE_FP16_Y=1` bypasses FP8 `down2` in favor of `gm3DownF16`.

### Sizing `POOL_TOKENS` for Concurrent Chats

The shared KV pool uses `256`-token pages (`POOL_TOKENS` must be divisible by `256`, or by `512` when `KV_SPLIT=1`). Each active request reserves `ceil(min(prompt_tokens + max_tokens + 64, CONTEXT) / 256)` pages:

- **`+64` slack and default `max_tokens`:** `64` extra tokens cover decode/verify overhead. When a request omits `max_tokens`, the server reserves `MAX_TOKENS` (`32768` by default, covering both reasoning and answer tokens). Shared RAM prompt-cache prefixes are not counted twice.
- **When KV pages are full:** If a single request exceeds the whole pool, the server refuses it. Otherwise, idle cached sessions spill to NVMe (`/sessions`) first; active chats are never evicted, and an extra request queues until an active chat finishes.

**Worked examples (`PARALLEL=4` independent chats):**

- **Stock `POOL_TOKENS=1572864` (`6,144` pages, `2.62 GiB/rank` with `KV_SPLIT=0`):** Splits evenly to `1,536` pages (`393,216` tokens) per chat, or `prompt + max_tokens <= 393,152` after the `64`-token slack. With default `MAX_TOKENS=32768`, compacting around **`350K–360K` prompt tokens** (`360,384` max; or `376,768` with `max_tokens=16384`) keeps four independent chats running concurrently without queuing.
- **Four chats at `416,384` tokens each (prompt + reply):** `ceil((416,384 + 64) / 256) = 1,627` pages/chat, so four independent chats at the limit need `6,508` pages (`POOL_TOKENS=1666048`). Setting `4 × 416,384 = 1,665,536` gives `6,506` pages (`2` pages short), so the fourth chat queues at the limit.

| `POOL_TOKENS` | Pages (`256` tok) | `KV_SPLIT=0` (`1,790 B/tok`) | `KV_SPLIT=1` (`1,060 B/tok`) |
| --- | ---: | ---: | ---: |
| `1048576` (`1.0M`) | `4,096` | `1.75 GiB` | `1.04 GiB` |
| `1572864` (`1.5M`, default) | `6,144` | `2.62 GiB` | `1.55 GiB` |
| `1666048` (`4 × 1,627` pages) | `6,508` | `2.78 GiB` | `1.64 GiB` |
| `2097152` (`2.0M`) | `8,192` | `3.50 GiB` | `2.07 GiB` |

## Anthropic Messages API

`POST /v1/messages` accepts Anthropic Messages requests (streamed or not) alongside the OpenAI chat route. Send the key in `x-api-key` or `Authorization: Bearer`.

`thinking` and `output_config.effort` map to the engine's reasoning controls:

- `thinking.type: "disabled"` turns thinking off. If `thinking` is omitted on the Anthropic route, it is treated as `disabled`.
- `thinking.type: "enabled"` turns thinking on. `budget_tokens` is optional: when given it must be a positive integer strictly less than `max_tokens`, otherwise the request is refused with `thinking.budget_tokens must be positive and less than max_tokens`; when omitted or `null` the server default applies, as on the OpenAI route.
- `thinking.type: "adaptive"` turns thinking on without a fixed budget (`budget_tokens` is ignored). Use it when the client lowers `max_tokens` as the prompt grows, as Claude Code and ZCode do: with `enabled`, a fixed `budget_tokens` becomes invalid once the client shrinks `max_tokens` to that value or below.
- `output_config.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) sets `reasoning_effort`; it applies with thinking enabled.

Example:

```json
{
  "model": "DeepSeek-V4.1-Flash-1214",
  "max_tokens": 16384,
  "thinking": { "type": "adaptive" },
  "output_config": { "effort": "high" },
  "messages": [{ "role": "user", "content": "Hello" }]
}
```

---

## Troubleshooting

- **Raw DSML in chat replies** ([#296](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/296)). A generated call can appear in `message.content` or streamed `delta.content` when `tool_choice` is `"none"` or the name is absent from the offered tools. Only dispatch validated native `tool_calls`. Never execute markup copied from text.

  Python clients can optionally use [tools/dsml_guard.py](tools/dsml_guard.py) before displaying a single-choice Chat Completions reply with tools. From the repository root, pass your request dictionary and a function that sends it and returns decoded JSON.

  ```python
  from tools.dsml_guard import guarded_chat

  reply = guarded_chat(body, send, retry=True)
  if reply.suppressed:
      print("Tool markup suppressed. Check any native calls before continuing.")
  # Process reply.data through your usual content and tool validation path.
  ```

  For streaming, `send` returns decoded data chunks without `[DONE]` and must raise on transport failure. The helper buffers one turn before display and returns a list of chunks. It removes visible content from the first DSML marker onward, including literal examples. Leave it off when discussing DSML itself. The optional retry costs one extra generation and only runs when there is no native call or preceding non-whitespace text. It keeps `tool_choice` unchanged. See [offline tests](tools/test_dsml_guard.py) for both response formats.

- **The systemd user unit does not start at boot** — user units start at boot only when lingering is enabled for that user: `loginctl enable-linger "$USER"` (check with `loginctl show-user "$USER" -p Linger`). Without linger the unit is enabled but starts only when the user logs in. Also check that `WorkingDirectory` in `~/.config/systemd/user/dsv41-tensorfold.service` is the absolute checkout path, that the user is in the `docker` group, and that `scripts/local.sh` sets `WORKER`.
- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **Repeated sentence markers in replies** ([#173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173), [#210](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/210)) — on an isolated server, run `python3 -I tools/concurrent_check.py --streams 4 --reps 2` (or with `--distinct`, `--stream`, `--tool --thinking --tokens 512`). Validates tool calls locally without executing them.
- **`start.sh`: `dsv41-vision` exits with `RuntimeError: No CUDA GPUs are available`** ([#256](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/256)) — Docker did not pass the GPU through to the sidecar container (on the head, or on the worker when `VISION_ON_WORKER=1`). Verify host `nvidia-smi`, then test passthrough inside Docker with `docker run --rm --gpus all "$IMAGE" nvidia-smi` on that Spark. After an NVIDIA driver or Docker update, reboot if host `nvidia-smi` reports a driver/library version mismatch, or refresh the NVIDIA Container Toolkit (`sudo nvidia-ctk runtime configure --runtime=docker && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml && sudo systemctl restart docker`).
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **Server exits after ~20–40 minutes of traffic (even with lower `CONTEXT`)** — check `~/.cache/dsv41-tensorfold/logs/memguard.log` on **both** Sparks (a common signature is exit `137` on one rank followed by fail-fast exit `70` on its peer, though neither code uniquely identifies `memguard`) and `journalctl -k -n 40`. Lowering `CONTEXT` alone does not shrink `POOL_TOKENS` (`1572864` = `2.62 GiB/rank`). On tight hosts (no `spark-attic` or desktop services running), lower `POOL_TOKENS` (e.g. `1048576` or `786432`), move vision to the worker (`VISION_ON_WORKER=auto` or `1`, which defaults `VISION_IDLE_UNLOAD_S=60` and skips startup preload) or set `VISION_IDLE_UNLOAD_S=60` on the head / cap `VISION_MAX_IMAGES=32`, and keep the runtime defaults (`GRAPH_FLOOR_GIB=3.5`, `GRAPHS_MAX=24`, `PROGRAMS_MAX=64`, `VISION_MALLOC_TUNING=1`). If `memguard.log` is clean and a node hard-reboots under sustained prefill at `2,200 MHz`, inspect SoC/GPU temperatures and cooling; users have reported `1,700–1,800 MHz` (`nvidia-smi -lgc 0,1800`) as a useful thermal mitigation. These script/sidecar defaults require only `./start.sh restart` (no Docker image rebuild).

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
tools/stream_search/         context search kernel for long prompts, and the script that compares and swaps it
scripts/memguard.sh          OOM memory watchdog on both Sparks
scripts/fleet-doctor.py      2-Spark live health, RoCE, thermal, and image/env parity check
scripts/weights-integrity.py fast/full SHA-256 manifest generator and verifier across both Sparks
scripts/hang-capture.sh      two-node hang diagnostic bundle collector
systemd/                     optional systemd user unit + supervise.sh boot wrapper
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0181 applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0).
- `v1.5.0` lossless engine, vision, and 2-Spark fleet tooling ports draw on the sister 4× DGX Spark recipe ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) / [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) by [`@Picom-code`](https://github.com/Picom-code), MIT), including isolated truncated-JPEG recovery by [`@Suoriks`](https://github.com/Suoriks) (PR `#13`, MIT), `hang-capture.sh` by [`@njs-io`](https://github.com/njs-io) (MIT), and fleet-doctor / weight-integrity concepts inspired by Christopher Owen ([`@christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)). Full contributor list in [`CREDITS.md`](CREDITS.md).
