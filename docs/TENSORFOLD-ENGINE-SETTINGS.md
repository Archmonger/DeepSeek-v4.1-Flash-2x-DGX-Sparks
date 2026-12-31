# TensorFold engine settings

This page lists TensorFold engine settings that have no recipe alias in `scripts/config.sh`. They are read directly by the engine and do not appear in `./start.sh --help`.

Set them with `export` in `scripts/local.sh` (or in the parent environment):

```sh
# scripts/local.sh
export TF_DSV41_PREFILL_CONCURRENT=2
export TF_DSV41_LONG_PROMPT=65536
```

`scripts/config.sh` forwards exported `TF_DSV41_*` and `TENSORFOLD_*` names to both engine ranks and to `scripts/generate_assets.sh`; the three non-prefixed engine globals listed below are forwarded explicitly. Values are passed through unchanged. Unset leaves the engine default, and invalid values are refused at startup. Where the recipe already maps a knob, its value wins and a raw export of that same name is skipped; engine names that combine are described in the table. Apply changes with `./start.sh restart`; if a changed prefill shape needs new kernels, run `scripts/prepare.sh` first.

The tables cover operator-facing settings. Diagnostic, trace, and profiler knobs are intentionally omitted.

## Request scheduling

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DSV41_PREFILL_CONCURRENT` | `1` | Maximum number of long uncached prefills that may run concurrently (`0` = unlimited) |
| `TF_DSV41_LONG_PROMPT` | `32768` | Uncached token threshold above which a prompt is queued as a long prefill and subject to `PREFILL_CONCURRENT` |
| `TF_DSV41_BATCH_SHORT` | `512` | Prompts with at most this many tokens left advance in every prefill round instead of sharing prefill capacity by rotation |
| `TF_DSV41_PREFILL_CHUNK` | unset (falls back to `TF_DSV41_PREFILL_ROWS`, default `2048`) | Caps a prompt segment's rows; multiple of 16 in `32..2048`, or exactly `4096` with `PF_4K=1`. The engine uses the smaller of this and `TF_DSV41_PREFILL_ROWS`; this recipe's `PREFILL_ROWS` sets that value |
| `TF_DSV41_PREFILL_ADAPT` | `1` | Enables adaptive prefill row counts; `0` disables adaptation and uses the fixed row count |
| `TF_DSV41_PREFILL_ADAPT_GIB` | `FLOOR_GIB` | Memory target for adaptive prefill rows (defaults to the recipe's floor target; `3.5` GiB in this recipe) |
| `TF_DSV41_PREFILL_ADAPT_UP_GIB` | `0.5` | Extra free memory required before adaptive prefill steps back up to a larger row count |
| `TF_DSV41_PREFILL_ADAPT_MIN` | `512` | Smallest row count adaptive prefill may step down to (`16` minimum) |

## Memory admission

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DSV41_ADMIT_FREE_FLOOR_GIB` | `0` | Additional immediately free RAM required before admitting new work |
| `TF_DSV41_ADMIT_CACHE_KEEP_GB` | `2` | Page cache kept out of the memory counted as available for admission |
| `TF_DSV41_FLOOR_REFUSE_S` | `30` | How long a request may wait with no live work before being refused for exceeding the memory floor |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `max(4 GiB, 10% of total)` on unified memory; `max(1 GiB, 1/32 of total)` otherwise | Device-memory reserve the engine keeps outside its working pool |
| `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` | unset | Optional positive GiB cap on engine allocations; unset applies no process cap |

## CUDA graph cache

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DSV41_GRAPH_BUCKET` | `2048` | Context bucket size in tokens; at the default, buckets ending at `512` and `1024` precede `2048` and larger buckets |
| `TF_DSV41_GRAPH_BUCKET_GROW` | `1.25` | Growth factor between subsequent context bucket ends (`1` through `16`) |
| `TF_DSV41_GRAPH_ROWS_MAX` | `64` | Maximum rows a single graph capture may use (`1` through `64`) |

## Engram I/O and gate

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DSV41_ENGRAM_URING` | on | Use `io_uring` for Engram table reads; `0` falls back to native AIO (if `ENGRAM_AIO=1`) or reader threads |
| `TF_DSV41_ENGRAM_AIO` | off | When `io_uring` is unavailable, use native AIO; `1` enables it |
| `TF_DSV41_ENGRAM_POLL` | off | With native AIO, `1` polls for completions instead of sleeping in the kernel |
| `TF_DSV41_ENGRAM_QD` | `64` | Reader threads when neither `io_uring` nor AIO is used; `0` reads serially |
| `TF_DSV41_ENGRAM_PREFETCH` | on | Issue all Engram layer reads for a window together; `0` reads them only when each window needs them |
| `TF_DSV41_ENGRAM_GATE_ROWS` | `128` | Maximum rows staged by one forward gate window |
| `TF_DSV41_ENGRAM_GATE_TIMEOUT_S` | `30` | Maximum time the GPU gate waits for a published read before failing the round |
| `TF_DSV41_ENGRAM_WAIT_S` | `60` | Maximum time to wait for a gated window's reads; also scales the AIO/`io_uring` reap timeout to three quarters of this value (at least `1` second) |

## Sessions and prompt cache

| Setting | Default | Effect |
| --- | --- | --- |
| `TF_DSV41_SESSION_RESIDENT` | unset (unlimited) | Number of idle chats whose state is kept resident in RAM; `0` keeps none idle. This is a count; use README's `SESSION_RESIDENT_GIB` for a byte limit |
| `TF_DSV41_SESSION_STAGING_MIB` | `128` | Host staging budget for session disk park/restore, rounded to 8 MiB chunks with at least two |
| `TF_SESSIONS_DISK_URING` | on | Batch session disk id reads on one `io_uring`; `0` keeps sequential chunk preads |
| `TF_CACHE_EVICT` | `main` | Prompt-cache victim policy; `decayed_resume` gives recently resumed RAM snapshots bounded recency credit. `main` is the default; blank stays `main`; other values are refused |

## Server and logging

| Setting | Default | Effect |
| --- | --- | --- |
| `TENSORFOLD_PREFIX_WAIT_MS` | `60000` | Bound for waiting on another prompt's fill at a shared prefix cut; identical prompts join the whole fill; `0` disables waiting |
| `TENSORFOLD_PRIORITY_AGE_MS` | `0` | Background requests queued at least this long may be admitted ahead of foreground requests; `0` keeps foreground-first FIFO |
| `TF_LOAD_PREFETCH` | `0` | Reader threads (`0..16`) that preload layer weights into file cache. This model is opt-in; `16` explicitly enables read-ahead for a qualified checkpoint |
| `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS` | off | Only `1` enables strict JSON limits: nesting depth `64`, string `1 MiB`, object `4096` keys, array `32768` items |
| `TENSORFOLD_REQUEST_LOG` | unset (off) | Optional path for per-request JSON log lines; `TENSORFOLD_REQUEST_LOG_REPLIES=1` also records replies. Use a path under `/cache` |
| `TENSORFOLD_REQUEST_JOURNAL` | unset (off) | Optional owner-only, rotated request journal; unset leaves it off |
