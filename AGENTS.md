# AGENTS.md

This repository is a **recipe**, not the inference engine. It runs
DeepSeek-V4.1-Flash on two DGX Sparks (GB10, `sm_121`, TP=2) by fetching
upstream TensorFold at a pinned commit and applying a numbered patch
series. `README.md` is the canonical setup/settings reference; do not
duplicate it here.

## Build, test, and verification

There are **no CI workflows** (`.github/` contains only issue/PR
templates). Verification is local; never claim CI passed.

Cheap checks (run after any edit):

```bash
bash -n start.sh stop.sh scripts/*.sh
python3 -I -m py_compile tools/*.py scripts/zig_flags.py
shellcheck start.sh stop.sh scripts/*.sh   # only if installed
DRY_RUN=1 ./start.sh                       # prints docker commands; starts/stops nothing
```

Offline tests are Python `unittest` (stdlib only, plus `torch` for two
files). Run one file:

```bash
python3 -IB scripts/test_prefill_rows.py                       # scripts/ tests run directly
python3 -IB -m unittest discover -s tools -p 'test_dsml_guard.py'   # tools/ need discovery
python3 -IB -m unittest discover -s tools/vision -p 'test_vision_cache.py'
```

Do not run `python3 -I tools/<test>.py` directly: several `tools/`
tests fail to import under `-I` outside discovery.

Run the suites:

```bash
python3 -IB -m unittest discover -s scripts -p 'test_*.py'     # ~3 min, 367 tests
python3 -IB -m unittest discover -s tools -p 'test_*.py'       # 75 tests
python3 -IB -m unittest discover -s tools/vision -p 'test_*.py'
bash scripts/port_test.sh   # port.sh mapping/defaults, no Sparks needed
```

Expect, without `torch` installed, exactly one import error in
`scripts` (`test_ablit_stock_dtypes.py`) and one in `tools/vision`
(`test_image_processor.py`), plus a few skips. Do not "fix" a red
suite by deleting, skipping, or masking tests.

Spark-only (head node only; never on a workstation):

```bash
scripts/prepare.sh   # builds image, syncs weights to worker, packs Engram, makes AOT assets
./start.sh           # launches both ranks, smoke-tests
./start.sh restart   # restart both ranks;  ./stop.sh stops both
```

`prepare.sh` does **not** download the checkpoint; fetch it with `hf`
first (see `README.md`). Live-only checks against a running pair:

```bash
python3 -I tools/validate.py            # text, thinking, tools, image, video, concurrency
python3 -I tools/exact.py compare OLD NEW   # token-hash equality of greedy replies
python3 -I tools/bench.py --suite decode,multi --streams 4
```

## Hard boundaries

- Never commit `scripts/local.sh`, `.env`, `logs/`, or `__pycache__/`
  (all gitignored; `local.sh` holds this setup's `WORKER`/`MODEL_DIR`).
- Never push, open a PR, or run `./start.sh`/`scripts/prepare.sh` on a
  non-Spark host unless explicitly asked.
- Ask first before changing pins or bases in `scripts/config.sh` /
  `zig/Dockerfile`: `TF_REF`, `TF_REPO`, `ZIG_VERSION`, `BASE_IMAGE`.
  Any of these changes `image_hash` and forces a rebuild on both Sparks.
- Ask first before adding a dependency. Python code is stdlib-only by
  design; the Dockerfile base already ships PyTorch/Triton.
- Ported work from external repos must keep proper attribution:
  original author as commit author, credited in the commit message and
  PR description (see `CREDITS.md`, `NOTICE`).
- Never delete a failing test to make a suite pass, and never add
  `|| true` to hide a failing command.

## Architectural invariants

- **One source of defaults:** `scripts/config.sh`. Load order is
  environment > `scripts/local.sh` > `.env` > defaults. Do not
  hard-code a default in `start.sh`/`stop.sh`/`scripts/*.sh` that
  `config.sh` already owns. A new setting needs a sane fallback, must
  work out of the box, and any changed default/range/measured number
  requires a matching `README.md` (and usually `CHANGELOG.md`) update.
- **Only `zig/patches-upstream/` is applied.** `zig/Dockerfile`
  fetches `TF_REF` from `TF_REPO`, then applies
  `patches-upstream/*.patch` in filename (glob) order with
  `git apply --check` followed by `git apply`. `scripts/prepare.sh`
  copies only `zig/Dockerfile` and `zig/patches-upstream/` into the
  build context. `zig/patches/` and `zig/patches-inputs/` are the
  legacy 1017 series: **do not add patches there**.
- **New patches take the next unused number.** The next is `0185`
  (the series runs `0001`–`0184`; `0089` is a historical gap).
  Never renumber, reorder, or edit an existing patch to fix a new
  issue — add a new numbered patch instead. The `CHANGELOG.md` and
  the `README.md` patch-range line (`0001-0184`) must be updated with it.
- **Both ranks run identical settings.** Any engine flag/env var
  (`TF_DSV41_*`, `--spill-*`, `--graph-cap`, …) must reach rank 0 and
  rank 1 alike, via `config.sh`/`start.sh`. Never set paired settings
  via rank-0 extra arguments (`./start.sh restart --spill-…`).
- **Drafted replies equal plain replies.** A patch change must keep
  greedy output bit-identical between `DRAFTS=1` and `DRAFTS=0` (same
  prompt, temperature 0 / fixed seed), unless it intentionally changes
  the bits. State which, and how you checked (`tools/exact.py`).
- **Memory is the binding constraint.** Any change touching
  `CONTEXT`, `POOL_TOKENS`, `PARALLEL`, KV/spill settings must be
  checked against `MemAvailable` / `MEMGUARD_GIB` at the default
  settings, not just that the server starts.

## Git and pull requests

- `origin` is the fork (`Archmonger/…`), `upstream` is
  `MiaAI-Lab/…`. Open PRs against the fork's `main`; do not push
  directly to `upstream`.
- Follow `.github/PULL_REQUEST_TEMPLATE.md`. Title must be descriptive
  (not `Update README.md`); include the patch number and/or PR ref in
  the subject when applicable, e.g. `Fix … (0185)` or `… (#86)`.
- The **Testing** section must list the exact commands you ran (syntax
  checks, `DRY_RUN=1 ./start.sh`, the unittest files, a launch or
  re-measurement) and, for patch changes, the bit-equality check.
  PR descriptions describe the final state versus the baseline only —
  no diary of review/build rounds or intermediate states.
- Link related issues as `#XXXX` and say which ones are resolved.

## Progressive disclosure

Read these only when the task touches them:

- `tools/PORT-VALIDATION.md` — GPU-phase validation runbook for the
  ported spill/KV-shard features (tools, pass criteria, run order).
- `tools/gpu_validate.sh` — the validation runbook itself;
  `--dry-run` prints every command.
- `ENGRAM-INPLACE.md` — opt-in Engram in-place release shard reader
  and verifier.
- `systemd/dsv41-tensorfold.service`, `systemd/supervise.sh` —
  optional systemd **user** unit for boot-time start.
- `CREDITS.md`, `NOTICE`, `licenses/` — attribution and license
  notices for ported code; update when adding ported work.

`docs/` is gitignored (local notes only). Do not rely on it or add
tracked files there.
