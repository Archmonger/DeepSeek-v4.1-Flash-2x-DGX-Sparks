<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

This is an opinionated fork of MiaAI-Lab's DeepSeek V4.1 recipe, which includes a custom set of optimizations and bugfixes. This fork was originally spawned out of a need to fix crippling bugs without waiting for upstream PR approvals/merges. Additionally, documentation has also been rewritten to be more human-facing (removes overly verbose LLM generated text).

Use this to serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via 200 GbE ConnectX-7) through an OpenAI-compatible API, using [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/*`).

---

## Performance

### Decode — SparkDash Structured (`400 tokens`, `temp 0.0`, thinking off)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) |    TTFT |
| ----------- | ----------------: | -----------------: | ------: |
| **×1**      |         **149.3** |          **149.3** | `164ms` |
| **×2**      |         **219.8** |          **114.1** | `297ms` |
| **×3**      |         **231.9** |           **81.8** | `456ms` |
| **×4**      |         **275.0** |           **74.7** | `625ms` |

### Decode — SparkDash Code (`2048 tokens`, `temp 1.0`, thinking on)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) |    TTFT |
| ----------- | ----------------: | -----------------: | ------: |
| **×1**      |         **106.0** |          **106.0** | `345ms` |
| **×2**      |         **110.6** |           **63.5** | `426ms` |
| **×3**      |         **128.0** |           **47.2** | `555ms` |
| **×4**      |         **139.9** |           **43.5** | `740ms` |

### Decode — SparkDash Prose (`2048 tokens`, `temp 1.0`, thinking on)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) |    TTFT |
| ----------- | ----------------: | -----------------: | ------: |
| **×1**      |          **63.4** |           **63.4** | `252ms` |
| **×2**      |          **89.7** |           **45.9** | `441ms` |
| **×3**      |         **106.7** |           **36.6** | `447ms` |
| **×4**      |         **123.1** |           **31.5** | `616ms` |

### Prefill — SparkDash

| Context  | Prompt Tokens | Prefill (tok/s) |      TTFT |
| -------- | ------------: | --------------: | --------: |
| **2K**   |       `2,069` |      **3091.9** |   `892ms` |
| **256K** |     `262,164` |      **2512.5** | `104.56s` |

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~2.62 GiB FP8 KV pool per Spark (`~7.8–11.5 GiB` free RAM after load with `v1.5.2` defaults).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Docker BuildKit** on the head for heredocs and cache mounts. Builds may contact Docker Hub to resolve `docker/dockerfile:1` even with cached layers. The builder can reuse Zig caches across patch changes and keeps them and the Zig toolchain out of the runtime image.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).
- **Limit GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`) **if your sparks crash during use** due to thermal protection. The real fix is switching to better thermal paste and adding an [external blower chassis](https://www.stlfinder.com/3dmodels?search=dgx+spark+fan) with a [high static pressure fan](https://www.amazon.com/dp/B0DJDC74BP).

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
./scripts/prepare.sh   # builds Docker image, syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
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
docker logs -f tensorfold-ds41-exl3                # rank 0 logs
ssh <worker> docker logs -f tensorfold-ds41-exl3   # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
python3 tools/vision_order.py                       # optional, requires vision and eight images per request
python3 tools/vision_order.py --reuse               # optional, requires vision, two images and prompt caching
```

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

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh); a few lifecycle controls default in the script that reads them.

Engine-only TensorFold settings that have no recipe alias are listed in [`docs/TENSORFOLD-ENGINE-SETTINGS.md`](docs/TENSORFOLD-ENGINE-SETTINGS.md). Export them from `scripts/local.sh`; `scripts/config.sh` forwards them to both ranks.

### General

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER` | _(set in `local.sh`)_ | Worker SSH target |
| `FABRIC_PEER` | auto (worker link address) | Worker's ConnectX-7 IPv4 address; when not set, derived from `WORKER` and the detected CX7 link |
| `MASTER_ADDR` | auto (detected head link address) | Optional TP rendezvous address (`TF_TP_MASTER`); the detected head link address is used when not set |
| `MASTER_PORT` | `29571` | TP rendezvous port (`TF_TP_PORT`) shared by both ranks |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on the head Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `WORKER_MODEL_DIR` | same as `MODEL_DIR` | Checkpoint directory on the worker Spark |
| `PREPARED_ONLY` | `0` | boot from verified `/prepared` images and `manifest.json` without raw checkpoint shards, reclaim ~199 GiB of raw checkpoint disk space per Spark |
| `PREPARED_KEY` | none | 64-hex-character key choosing one prepared image set when `/prepared` holds several (used with `PREPARED_ONLY=1`) |
| `BUILD_JOBS` | `4` | Parallel jobs for the native stages of the `zig/Dockerfile` image build (`libjpeg-turbo`, `libwebp`, `dsv41-serve`, `dsv41-assets`/`dsv41-engram-pack`, `grammar`); validated as a positive integer by `scripts/prepare.sh`, does not change `image_hash()`. Lower it (e.g. `1`) to keep RAM/CPU headroom on a serving host, raise it on a bigger builder |
| `HOST` | `0.0.0.0` | API bind address |
| `PORT` | `8888` | API port |
| `SERVED_NAME` | `DeepSeek-V4.1-Flash-1214` | Served model name |
| `API_KEY` | `0` | `1` requires a bearer key read from `API_KEY_FILE` (`--api-key-file`) |
| `API_KEY_FILE` | `~/.local/state/dsv41-tensorfold/api-key` | Key file used when `API_KEY=1` (kept at mode `600`) |
| `CONTAINER_NAME` | `tensorfold-ds41-exl3` | Docker container name for both engine ranks |
| `CACHE_ROOT` | `~/.cache/dsv41-tensorfold` | Root for assets, runtime caches, sessions and logs |
| `LOG_KEEP` | `10` | Saved engine logs kept per Spark |
| `STALL_EXIT_S` | `300` | Seconds without progress before the engine exits so it can be restarted (`TF_DSV41_STALL_EXIT_S`) |

### Lifecycle and operations

| Setting | Default | Description |
| --- | --- | --- |
| `DRY_RUN` | `0` | `1` prints what `./start.sh` and `./stop.sh` would do without starting, stopping, or preparing containers |
| `FOREGROUND` | `0` | `1` keeps `./start.sh` attached to rank 0 logs and exits with its status (used by systemd) |
| `PREPARE` | `auto` | `auto` runs `scripts/prepare.sh` when the prepared state does not match the current configuration; `1` always runs it; `0` skips preparation |
| `WAIT_TIMEOUT` | `2400` | Seconds startup waits for the API to answer before failing |
| `STOP_TIMEOUT` | `30` | Seconds Docker gets to stop a running rank |

`scripts/prepare.sh --rebuild` forces the engine image build even when its hash matches and builds it with `--no-cache`.

### Storage, downloads, and mounts

| Setting | Default | Description |
| --- | --- | --- |
| `HF_CACHE` | `${HF_HOME:-~/.cache/huggingface}` | Hugging Face cache used for checkpoint/Engram downloads; mounted at `/hf` on rank 0 when `HEAD_NFS_SERVER` is not set |
| `HF_TOKEN` | none | Optional Hugging Face token exported for `scripts/prepare.sh` downloads (set it in `local.sh` or the environment, not in git) |
| `HF_HUB_OFFLINE` | `1` | Forwarded to engine containers; `1` keeps runtime Hugging Face access offline, `0` allows Hub fallback |
| `NFS_PATH` | `HF_CACHE` | NFS path mounted read-only at `/hf` on the worker (and on rank 0 when `HEAD_NFS_SERVER` is set) |
| `NFS_SERVER` | auto (detected head link address) | NFS server for the worker mount; when not set, uses the detected head address on the worker link |
| `NFS_VOLUME` | `dsv41-1017-exl3-hf` | Docker NFS volume name on the worker |
| `HEAD_NFS_SERVER` | none | Optional NFS server for rank 0; setting it mounts `HEAD_NFS_VOLUME` read-only at `/hf` instead of binding `HF_CACHE` |
| `HEAD_NFS_VOLUME` | `dsv41-hf-head` | Docker NFS volume name used on rank 0 when `HEAD_NFS_SERVER` is set |

### State, logging, and security

| Setting | Default | Description |
| --- | --- | --- |
| `STATE_DIR` | `~/.local/state/dsv41-tensorfold` | Head state directory for locks, `memguard.pid`, the default API key file, and the rank secret |
| `LOG_DIR` | `$CACHE_ROOT/logs` | Head directory for gzipped rank logs saved by `./stop.sh` and `memguard.log` (each worker uses its own default log directory) |
| `LOG_MAX_SIZE` | `100m` | Docker `json-file` log rotation size per engine container; set empty to omit the log options |
| `LOG_MAX_FILE` | `3` | Docker `json-file` log files kept per engine container |
| `SECCOMP_IO_URING` | `1` | `1` applies `scripts/seccomp-io-uring.json` to both engine containers when present (restrictive default-deny seccomp allowlist including io_uring); `0` uses Docker's default profile |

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
| `SHORT_RESERVE_LANES` | `0` | Lanes kept for short requests: a long request waiting for lanes or KV pool pages lets short ones behind it start (`0` = FIFO) |
| `SHORT_MAX_TOKENS` | `8000` | Largest uncached prompt token count that counts as short for `SHORT_RESERVE_LANES` (ignores `max_tokens` so cached resumes with default `max_tokens` are not blocked) |
| `PREFILL_OLDEST_PCT` | `0` | Optional minimum share (`0`–`100`) of an eligible prefill round kept for the oldest admitted prompt (try `25` if long prompts starve behind repeated short ones; larger values can delay short prompts; see [#238](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/238)) |
| `PREFILL_SHARE` | `0.5` | Share of the time a prompt being read gets while other streams decode (above `0`, at most `1`; higher = prompts are read faster, the other streams write slower; `1` = one decode step per piece) |
| `PREFILL_PIECES` | `1` | `1` reads prompts in pieces between decode rounds (full 2048-row pieces while idle, capped to `PREFILL_DECODE_ROWS` while other streams decode); `0` reads each prompt whole at admission; effective with `OWN_PREFILL=1` |
| `PREFILL_DECODE_ROWS` | `512` | Maximum prefill piece rows while other streams are decoding (`TF_DSV41_PREFILL_DECODE_ROWS`, used when `PREFILL_PIECES=1`) |
| `SSE_PACE` | `1` | Bounded adaptive SSE pacer: EMA-paced bursts with at most a 35 ms hold; `0` disables |
| `OWN_PREFILL` | `1` | `1` uses the native prompt-prefill path; `0` runs prompts as 16-row decode windows. Required by `IMAGES_MODE=native` and `PREFILL_PIECES=1` |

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
| `TOOL_NONE_GRAMMAR` | `0` | Opt-in (`#336`): `1` exports `TENSORFOLD_TOOL_NONE_GRAMMAR=1` to suppress DSML openers during decode under `tool_choice: "none"` (uses whole-reply `excludes` on DSML, so literal DSML mentions in prose and code fences are also blocked; `0` strips suppressed envelopes post-hoc) |
| `TOOL_NAME_ALIAS` | `0` | Opt-in: `1` exports `TENSORFOLD_TOOL_NAME_ALIAS=1` to map an unoffered DSML invoke name to the unique offered `<prefix>_<name>` or synonym (`bash`/`shell`, `read_file`/`read`, `write_file`/`write`, `edit_file`/`edit`) when its arguments fit `parameters` (`0` keeps unoffered invokes as text). Off by default: a guessed name can run a tool the model did not mean |
| `TEMPERATURE` | `1.0` | Optional server-default sampling flag (`--temperature`) used when requests omit it (e.g. `TEMPERATURE=0.6` for long-context tool-heavy sessions) |
| `TOP_P` | `1.0` | Optional server-default sampling flag (`--top-p`) used when requests omit it (e.g. `TOP_P=0.95`) |
| `TOP_K` | `0` | Optional server-default sampling flag (`--top-k`) used when requests omit it (`0` disables top-k; e.g. `TOP_K=20`) |
| `MIN_P` | `0.0` | Optional server-default sampling flag (`--min-p`) used when requests omit it (`0` disables min-p; e.g. `MIN_P=0.05`) |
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
| `SESSION_DISK_FLOOR_GIB` | `8` | Free space in GiB that the session store leaves alone on each Spark. Below it, or when the disk is full, a chat is dropped from the cache instead of failing the request (`0`: no check) |
| `SESSION_ASYNC` | `0` | `1` (opt-in): chats evicted from RAM are written to NVMe in the background, and a chat being resumed is read before queued writes. `0` (default): each write finishes before the request that caused it goes on. Background writes trade crash durability and I/O contention for lower eviction latency |
| `PREFILL_OWE_ALONE` | `0` | `0`: prompt pieces read while no other stream is decoding owe no fairness debt to streams that join later; `1`: legacy behavior |
| `PREFILL_SAVE_ROWS` | `0` | Rolling prompt checkpoint every N prefill rows, keeping only the deepest checkpoint so a cancelled prompt can resume on retry; `0` disables; otherwise a multiple of 16, at least 64. A checkpoint inside an image is skipped |
| `SESSION_REWIND` | `1` | A prompt that changed in the middle (edited, shortened or forked chat) resumes at the page where it parts from a saved RAM or NVMe state, after re-running 2,672 rows, instead of being read again from an older state or the start; only used when it saves more than twice those rows; `0` disables |
| `SESSION_SKIP_COVERED` | `1` | Drop already-covered intermediate turns from RAM instead of parking redundant full snapshots to NVMe (`TF_DSV41_SESSION_SKIP_COVERED`; `trimRam` drops covered turns before evicting uncovered idle chats) |
| `SESSION_DELTA` | `1` | Park growing conversations as NVMe deltas stacked on their restored base file (`TF_DSV41_SESSION_DELTA`; `0` writes full standalone `.tfs` files) |
| `SESSION_MARKS` | `1` | `1` saves extra prompt snapshots at the system block and a rewind point; `0` disables |
| `SESSION_RESIDENT_GIB` | unlimited | Optional limit in GiB on idle session state kept in the KV pool (`0` = none idle; overrides `--prompt-cache-gib`; lower values leave more pool headroom and may increase restores) |

### Vision

| Setting | Default | Description |
| --- | --- | --- |
| `VISION` | `1` | GPU vision/video sidecar (`dsv41-vision`) |
| `VISION_ON_WORKER` | `0` | `0` runs the sidecar on the head; `1` always on the worker; `auto` offloads to the worker over CX7 whenever the worker has at least `VISION_AUTO_MARGIN_GIB` more available RAM than the head |
| `VISION_ADDR` | auto (placement-resolved) | Optional `host:port` rank 0 dials for the sidecar; resolved from placement when not set, and it must use `VISION_PORT`, must not be `0.0.0.0`, and cannot be combined with `VISION_ON_WORKER=auto` |
| `VISION_HOST` | auto (placement-resolved) | Optional bind address for the sidecar; resolved from placement when not set, and it must match `VISION_ADDR`'s host or be `0.0.0.0`, and cannot be combined with `VISION_ON_WORKER=auto` |
| `VISION_PORT` | `18950` | Sidecar listening and health-check port |
| `VISION_CONTAINER` | `dsv41-vision` | Docker container name for the sidecar; must differ from `CONTAINER_NAME` |
| `VISION_WAIT` | `300` | Seconds `./start.sh` waits for the sidecar health check before failing |
| `VISION_AUTO_MARGIN_GIB` | `1.0` | RAM margin (GiB) the worker must have over the head for `VISION_ON_WORKER=auto` to offload |
| `VISION_MAX_IMAGES` | `50` | Images/video frames per request; on tight hosts with large multi-image batches, `32` bounds peak rank-0 embedding memory |
| `VISION_MAX_ROWS` | `40000` | Vision embedding rows per request (sidecar `--max-rows`) |
| `VISION_WARMUP` | `1` | `1` encodes one synthetic 640×480 image before listening so the engine's startup memory check sees first-use RSS (allow extra time in `VISION_WAIT`; no effect while `VISION_IDLE_UNLOAD_S>0`, and an explicit `VISION_WARMUP=1` then warns) |
| `VISION_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to the vision sidecar only to reduce retained host memory (`0` disables) |
| `VISION_EMBED_CACHE_MIB` | `0` | Opt-in bounded CPU LRU embedding cache in `vision_encoder.py` (`0`–`4096` MiB of BF16 payloads; `0` disables; cleared on idle unload; retained across requests in sidecar process memory) |
| `VISION_ADAPTIVE_TOKENS` | `0` | Opt-in (`1` passes `--adaptive-tokens`): lowers every image's token cap to an equal share of the request's `max_rows` instead of failing with `too_many_rows`. Off by default because the equal share can downscale images that would have fit at full detail |
| `VISION_IDLE_UNLOAD_S` | `0` (`60` on worker) | Idle timeout in seconds (`0`–`999999`) before `vision_encoder.py` unloads vision weights (`60` by default whenever placed on the worker via `VISION_ON_WORKER=1` or `auto`, `0` on head unless set explicitly; nonzero also skips startup `VISION_PRELOAD` so weights stay off the host during boot; forwarded as `--idle-unload-s`) |
| `IMAGES_MODE` | `native` | Image routing mode: `native` enables native CUDA image routing on both ranks (requires `OWN_PREFILL=1`); `0` disables it |

### Speculative decoding

| Setting | Default | Description |
| --- | --- | --- |
| `DRAFTS` | `1` | DSpark speculative decoding (`DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `CALIB` | `zig` | Draft cost-table mode: `zig`, `cached`, `real`, `measure`, or `default`; `zig`, `cached`, and `real` honor `CALIB_FILE`, while `measure` and `default` ignore it |
| `CALIB_FILE` | none | Pin a draft cost table for a controlled comparison. Use a container path under `/cache/` on rank 0. The default `CALIB=zig` and modes `cached` and `real` honor this setting. Modes `measure` and `default` ignore it. |
| `DSPARK_WIDTH` | `5` | DSpark draft width |
| `DSPARK_NARROW` | `3` | DSpark narrow draft width |
| `COPY_DRAFTER` | `1` | Priced suffix copy-drafting |
| `COPY_FIRST` | `1` | Skip the DSpark drafter on copy hits |
| `PREDICTION` | `1` | OpenAI `prediction` field support |
| `PREDICTION_MAX` | `65536` | Largest accepted `prediction` text (tokens) |
| `LOOKUP` | `1` | Prompt/output lookup drafting (`TF_DSV41_LOOKUP`) |
| `LOOKUP_MIN` | `4` | Shortest match (tokens) that lookup drafting uses (`TF_DSV41_LOOKUP_MIN`) |
| `LOOKUP_MAX_ROWS` | `16` | Optional per-stream lookup/copy window including current token (`2`–`16`, maps to `TF_DSV41_MAX_ROWS`; smaller windows can trade copy throughput for batch stability) |

### Performance

| Setting | Default | Description |
| --- | --- | --- |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning (lossy; set empty `EXPERT_TOPP=` for full unpruned routing) |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 E4M3 Tensor Core (`QMMA.16832`) EXL3 `mul1` dense prefill (`M >= 128`, `K2=10/12`; lossy, not bit-exact; `0` restores FP16 dense prefill) |
| `PF_MOE_FP8` | `0` | Opt-in native `sm_89+`/`sm_121` FP8 Tensor Core (`QMMA.16832`) routed MoE EXL3 prefill (`TF_DSV41_PF_MOE_FP8`, all 7 widths `K2 ∈ {3,4,5,6,7,8,10}`; requires `GM_V2 != 0`) |
| `PF_MOE_BF16_Y` | `0` | Opt-in narrow `y` (`2 B` instead of `4 B` FP32) for routed MoE prefill `down2` → `combine_add`; also covers BF16 output + `combine_add_bf16`; decoupled from `PF_MOE_FP8=1` on the default FP16 `x3gm3` path; `+2.0%` 100K cold prefill / `-3.2%..-3.8%` 195K needle, `0 B` extra VRAM, **not bit-exact** |
| `PF_MOE_FP16_Y` | `0` | Opt-in narrow `y` (`2 B` instead of `4 B` FP32) for routed MoE prefill `down2` → `combine_add`; decoupled from `PF_MOE_FP8=1` on the default FP16 `x3gm3` path |
| `PF_ROUTER_TC` | `0` | Opt-in: cuBLASLt BF16→FP32 Tensor Core prefill MoE router |
| `ROUTER_EXACT` | `1` | `1` (default): bit-exact 2D-tiled FP32 SIMT prefill MoE router GEMM, same router logits as the old path; `0` uses the previous path. Active when `PF_ROUTER_TC=0` |
| `PF_WS_KEEP` | `0` | Opt-in: keep the 4K prefill workspace allocated (`PF_WS_FLOOR_GIB` guard) |
| `PREFILL_ROWS` | `2048` | Prompt segment size for asset generation and both ranks. Use multiples of 16 from 32 to 2048, or 4096 with `PF_4K=1`. Changing this can change which Triton kernels are needed. Leave preparation on automatic and use `./start.sh restart` to rebuild missing kernels. |
| `PF_4K` | `0` | `1` turns on 4,096-row prefill pieces (`TF_DSV41_PF_4K` plus its memory guard); `PREFILL_ROWS`, if set, must be 4096 |
| `ENGRAM_WKV_FP8` | `0` | Opt-in FP8 E4M3 `engram.wkv` (`1` for `2×` Engram decode, `-157 MB/rank`; default `0` keeps BF16) |
| `PREFETCH_AHEAD` | `1` | Prefetch a prompt piece's Engram rows ahead of the running piece's launches; required by `PREFETCH_LATE=1` |
| `PREFETCH_LATE` | `0` | `1`: the Engram rows of a prompt's next piece are asked for behind the running piece's launches instead of in front of them (requires `PREFETCH_AHEAD=1`), so the GPU does not wait for that while a prompt is read beside a reply being written; same bits |
| `GM_V2` | `1` | x3gm expert kernel variant: `0`, `1`, or `split` (default `1`); required by `PF_MOE_FP8=1` (`GM_V2 != 0`) |
| `GM_V3` | `1` | Enables x3gm v3 expert kernels (`0` or `1`, default `1`); required by `GM_AHEAD=1` |
| `GM_AHEAD` | `0` | `1`: the expert kernels that read a prompt fetch their weights into the GPU's L2 4 (gate/up) and 8 (down) stages ahead (needs `GM_V3=1`); about 20 % less time a layer's experts at 2,048 rows, same bits |
| `ENGRAM_X8` | `0` | `1`: also holds the two `engram.wkv` matrices in 8 bits, every value exact, and uses them for windows of 2 to 16 rows; same output bytes as cuBLASLt, compared at every start; about `157 MB/rank` more |
| `X3LD_EPI_PD_GU` | `1` | Gate/up half of the fused expert kernel: tiles read ahead (`2`); same bits |
| `X3LD_EPI_GU_WIDE` | `0` | Gate/up half of the fused expert kernel: four columns an access and one atomic (`1`); same bits |
| `X3LD_EPI_GU_FILL` | `0` | Gate/up half of the fused expert kernel: column blocks of the down half's weights that idle blocks fetch into L2 (`1`, `2` or `4`; needs the other two); same bits |
| `PREPARED_READERS` | `1` | Threads for the serial prepared-weight read at start (above `1` reads straight from the drive, past the page cache; try `4`). Every check stays |
| `ADMIT_READERS` | `1` | Threads for checking every quantized group's codebook mark at start (try `16`). Every check stays |
| `CUDA_FUSE_DEC` | `1` | Bit-exact native CUDA `dsv41_engram_fuse_dec` (`7.6×`; `0` uses Triton `_fuse_dec`) |
| `GRAPHS` | `1` | CUDA graphs for decode rounds (`TF_DSV41_GRAPHS`) |
| `GRAPHS_MAX` | `24` | CUDA row/decode graph keys per cache (`24` keys = up to `48` split graphs; `0` disables) |
| `PROGRAMS_MAX` | `64` | Host program arenas per cache (`0` unlimited) |
| `DRAFT_GRAPHS_MAX` | `64` | DSpark draft graphs per cache (`0` disables) |
| `COMM_BACKEND` | `roce` | Rank-to-rank transport (`TF_COMM_BACKEND`) |
| `ROCE_EXT_VERBS` | `1` | `1` enables RoCE thread-domain extended verbs; `0` restores legacy locked verbs |
| `ROCE_INLINE` | `924` | Negotiated RC inline write limit in bytes (values above `65536` are capped, and zero/negative values select `256`) |
| `L2PF_SKIP_IX` | `1` | `1` omits the unused `ix_wq_b` from site `.x` L2PF when short-context indexer skip is active; `0` keeps it |

### Memory

| Setting | Default | Description |
| --- | --- | --- |
| `MIN_AVAIL_GIB` | `110` | Available memory (GiB) each Spark needs before startup (`0` skips the check) |
| `MIN_AVAIL_WAIT_S` | `120` | Seconds startup waits for both Sparks to reach `MIN_AVAIL_GIB` before refusing (`0` checks once) |
| `FLOOR_GIB` | `3.5` | Memory admission floor (GiB available) |
| `FLOOR_HARD_GIB` | `2.0` | Hard memory admission floor (GiB available) |
| `SERVE_DIP_GIB` | `2.0` | Serve-dip reserve (`4.0 GiB` plus `POST_BOOT_GIB` required after startup) |
| `MEMGUARD_GIB` | `2.0` | `memguard` watchdog threshold (GiB available) |
| `MEMGUARD_HOLD_S` | `4` | Seconds available memory must stay under `MEMGUARD_GIB` before `memguard` kills the rank |
| `MEMGUARD_HARD_GIB` | `1` | Hard available-memory floor that kills the rank when crossed |
| `GRAPH_FLOOR_GIB` | `3.5` | Minimum available memory for new CUDA graph captures (`max(3.5, FLOOR_HARD_GIB+0.0625, PF_WS_FLOOR_GIB+0.125)`) |
| `PF_WS_FLOOR_GIB` | `3.0` | Projected remaining memory required for optional 4K/TBO workspace allocations (`max(3.0, FLOOR_HARD_GIB)`); other serving allocations can still reduce available memory below these thresholds |
| `POST_BOOT_GIB` | `0` | Optional reserve (`TF_DSV41_POST_BOOT_GIB`) for post-boot memory growth (CUDA graphs, host programs, Engram cache, held sessions); checked in the post-boot admission check (`idle - POST_BOOT_GIB - SERVE_DIP_GIB >= FLOOR_HARD_GIB`) |
| `ENGINE_NCCL_TRIM` | `1` | `1` (default) caps NCCL from 128 to 8 NET/IB connections (`NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, and `NCCL_PROTO=Simple` under `COMM_BACKEND=roce`), reclaiming `~1.13 GiB` shmem/Spark (`0` disables; explicit `NCCL_*` env vars override) |
| `ENGINE_MALLOC_TUNING` | `1` | `1` (default) passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072` to both engine containers so `~1.4 GiB` of boot weight/RoPE scratch returns to Linux (`0` disables) |
| `ARENA` | `pack` | `TF_DSV41_ARENA=pack` (default) packs all permanent boot GPU buffers into 1 contiguous mapping (`0.9–2.1 MiB` slack); set `0` to disable |
| `EX_STACKS` | `1` | `TF_DSV41_EX_STACKS=1` (default) reads 258 routed+shared expert `suh`/`svh` stacks in place, saving `0.55 GiB` GPU RAM/Spark (`0` disables) |
| `STREAM_LAZY` | `1` | `TF_DSV41_STREAM_LAZY=1` (default) allocates the `256 MiB` 1M-context stream top-k scratch only while streaming prefills run and releases it afterward (`0` disables) |
| `STREAM_RB` | `2` | Stream top-k kernel variant (`TF_DSV41_STREAM_RB`); `2` (default) processes two rows per program, and `STREAM_SEARCH=1` requires `2` |
| `STREAM_SEARCH` | `0` | Set to `1` with `STREAM_RB=2` to use `tools/stream_search/stream_search.cu` for long prompts. Preparation compares each eligible Triton kernel on the GPU and stops if any list differs in keys or scores, no eligible kernel exists, or installation fails. Set to `0` and rerun `scripts/prepare.sh` to restore the saved originals after a partial install. |
| `SPARK_ATTIC` | `auto` | Optional [spark-attic](https://github.com/bertholomus/spark-attic) GB10 display carveout (`auto` borrows unused display memory per rank whenever `atticd` is ready; `1` requires it on both ranks; `0` disables it) |
| `SPARK_ATTIC_MIB` | `auto` | Display memory (MiB) to borrow per rank |
| `SPARK_ATTIC_MAX_MIB` | `2044` | Maximum display memory (MiB) allowed to borrow per rank |
| `SPARK_ATTIC_SOCKET` | `/run/spark-attic/attic.sock` | Path to `atticd`'s Unix socket; its directory is mounted as `/run/spark-attic` in the engine containers |
| `SPARK_ATTIC_KEY_FILE` | `/etc/spark-attic/key` | Host key file checked for `atticd` and mounted read-only at `/etc/spark-attic/key` in the engine containers |
| `SPARK_ATTIC_STATUS_FILE` | `/run/spark-attic/status.json` | `atticd` status JSON checked before borrowing display memory |
