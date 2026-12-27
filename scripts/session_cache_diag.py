#!/usr/bin/env python3
"""Diagnostic & scenario verification tool for TensorFold's KV session cache.

Subcommands:
  inspect <sessions_dir>
      Audit .tfs files on NVMe: physical/logical size, delta chain stats,
      effective retention window, and prefix-chain amplification ratio.

  verify --url http://127.0.0.1:8000/v1 [--sessions-dir /path/to/rank0]
      Run live multi-turn cache scenarios against a TensorFold server:
        1. idle_survives_churn: idle Chat A survives 28+ growing turns of Chat B
           without being evicted from RAM or writing redundant NVMe files.
        2. nvme_delta_chain: parked NVMe chat resumes, grows, re-parks as delta,
           and resumes again with full cached_tokens.
        3. nvme_prefix_rewind: shortened/edited prompt rewinds inside a longer
           NVMe-parked entry (0144 + SESSION_REWIND=1).
        4. concurrent_cached_resume: exact cached resume with omitted max_tokens
           is admitted immediately while 3 background streams are decoding (0149).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

HEAD_FMT = "<8sII32s16s16s16s10I3Q"
HEAD_SIZE = struct.calcsize(HEAD_FMT)
SEG_FMT = "<40sIIQ4I"
SEG_SIZE = struct.calcsize(SEG_FMT)
MAGIC = b"TFSESS02"
ZERO16 = b"\x00" * 16


@dataclass
class TfsEntry:
    path: str
    mtime: float
    size: int
    version: int
    key: bytes
    base: bytes
    compat: bytes
    tag: int
    kind: int
    page: int
    world: int
    rank: int
    first_page: int
    npages: int
    pos: int
    total: int
    charge: int
    head_prefix_hash: bytes  # hash of leading tokens for grouping non-delta entries

    @property
    def has_base(self) -> bool:
        return self.base != ZERO16


def resolve_rank_dir(path: str) -> str:
    """Accept either a rank dir containing *.tfs or a /sessions root."""
    if glob.glob(os.path.join(path, "*.tfs")):
        return path
    cands = sorted(glob.glob(os.path.join(path, "*", "rank*")))
    best = None
    best_n = -1
    for c in cands:
        n = len(glob.glob(os.path.join(c, "*.tfs")))
        if n > best_n:
            best_n = n
            best = c
    return best or path


def read_tfs(path: str) -> Optional[TfsEntry]:
    try:
        st = os.stat(path)
        with open(path, "rb") as f:
            raw = f.read(HEAD_SIZE)
            if len(raw) < HEAD_SIZE:
                return None
            fields = struct.unpack(HEAD_FMT, raw)
            magic, version, head_bytes, _sha, key, base, compat = fields[:7]
            tag, kind, page, world, rank, first_page, npages, nseg, ndigest, _pad = fields[7:17]
            pos, total, charge = fields[17:20]
            if magic != MAGIC:
                return None
            # Read first 256 tokens (1024 bytes) of ids segment if first_page == 0 for prefix clustering
            prefix_sig = b""
            if first_page == 0 and nseg > 0:
                seg_raw = f.read(SEG_SIZE * nseg)
                for si in range(nseg):
                    s_off = si * SEG_SIZE
                    s_name, s_kind, _fam, s_nbytes, s_data_off, *_ = struct.unpack(
                        SEG_FMT, seg_raw[s_off : s_off + SEG_SIZE]
                    )
                    if s_kind == 1:  # ids
                        f.seek(s_data_off)
                        # Sample tokens [0..64) and [min(pos, 16384)-64..min(pos, 16384))
                        # Actually first 512 tokens + token window around 14000 distinguishes DSH chats
                        # that share a 13.5k system prompt.
                        sample_n = min(s_nbytes, 16384 * 4)
                        data = f.read(sample_n)
                        if len(data) >= 14500 * 4:
                            prefix_sig = data[14000 * 4 : 14500 * 4]
                        else:
                            prefix_sig = data[: min(len(data), 512 * 4)]
                        break
            return TfsEntry(
                path=path,
                mtime=st.st_mtime,
                size=st.st_size,
                version=version,
                key=key,
                base=base,
                compat=compat,
                tag=tag,
                kind=kind,
                page=page,
                world=world,
                rank=rank,
                first_page=first_page,
                npages=npages,
                pos=pos,
                total=total,
                charge=charge,
                head_prefix_hash=prefix_sig,
            )
    except OSError:
        return None


def scan_dir(sessions_dir: str) -> Tuple[str, List[TfsEntry]]:
    rank_dir = resolve_rank_dir(sessions_dir)
    entries: List[TfsEntry] = []
    for p in glob.glob(os.path.join(rank_dir, "*.tfs")):
        e = read_tfs(p)
        if e is not None:
            entries.append(e)
    return rank_dir, entries


def cmd_inspect(args: argparse.Namespace) -> int:
    rank_dir, entries = scan_dir(args.sessions_dir)
    print(f"Directory: {rank_dir}")
    if not entries:
        print("No .tfs files found.")
        return 0

    total_phys = sum(e.size for e in entries)
    total_charge = sum(e.charge for e in entries)
    deltas = [e for e in entries if e.has_base]
    wholes = [e for e in entries if not e.has_base]
    by_key = {e.key: e for e in entries}

    # Compute delta chain depths
    max_depth = 1
    for e in entries:
        d = 1
        cur = e
        seen = {cur.key}
        while cur.has_base and cur.base in by_key and cur.base not in seen:
            d += 1
            seen.add(cur.base)
            cur = by_key[cur.base]
        max_depth = max(max_depth, d)

    mtimes = sorted(e.mtime for e in entries)
    span_min = (mtimes[-1] - mtimes[0]) / 60.0
    p05_span_min = (mtimes[-1] - mtimes[max(0, int(len(mtimes) * 0.05))]) / 60.0

    # Group into chats: delta chains follow their root base; standalone wholes group by prefix_sig
    def root_key(e: TfsEntry) -> bytes:
        cur = e
        seen = {cur.key}
        while cur.has_base and cur.base in by_key and cur.base not in seen:
            seen.add(cur.base)
            cur = by_key[cur.base]
        return cur.head_prefix_hash or cur.key

    clusters: Dict[bytes, List[TfsEntry]] = collections.defaultdict(list)
    for e in entries:
        clusters[root_key(e)].append(e)

    # Estimate leaf-only physical bytes: for each cluster, if delta-chained, sum the single deepest chain;
    # if standalone wholes, the single largest entry is the leaf.
    leaf_total = 0
    cluster_rows = []
    for _, grp in clusters.items():
        grp_phys = sum(x.size for x in grp)
        deepest = max(grp, key=lambda x: x.pos)
        # Sum the chain of deepest
        chain_bytes = deepest.size
        cur = deepest
        seen = {cur.key}
        while cur.has_base and cur.base in by_key and cur.base not in seen:
            seen.add(cur.base)
            cur = by_key[cur.base]
            chain_bytes += cur.size
        leaf_total += chain_bytes
        cluster_rows.append((grp_phys, chain_bytes, len(grp), min(x.pos for x in grp), deepest.pos))

    cluster_rows.sort(reverse=True)
    amp = (total_phys / leaf_total) if leaf_total > 0 else 1.0

    print(f"Files:          {len(entries)} ({len(wholes)} whole, {len(deltas)} delta, max chain depth {max_depth})")
    print(f"Physical size:  {total_phys / (1 << 30):.2f} GiB  (logical charge: {total_charge / (1 << 30):.2f} GiB)")
    print(f"Retention span: {span_min:.1f} min total ({p05_span_min:.1f} min p95 oldest->newest)")
    print(f"Distinct chats: {len(clusters)}")
    print(f"Leaf-only est:  {leaf_total / (1 << 30):.2f} GiB  -> amplification: {amp:.2f}x")
    print("\nTop chats by NVMe usage:")
    print(f"  {'Files':>5}  {'Stored':>9}  {'Leaf':>9}  {'Amp':>6}  {'Pos range'}")
    for grp_phys, leaf_b, cnt, pmin, pmax in cluster_rows[:10]:
        c_amp = grp_phys / leaf_b if leaf_b > 0 else 1.0
        print(
            f"  {cnt:5d}  {grp_phys / (1 << 20):7.1f} M  {leaf_b / (1 << 20):7.1f} M  {c_amp:5.1f}x  {pmin}..{pmax}"
        )
    return 0


def chat_call(url: str, model: str, messages: List[Dict[str, str]], max_tokens: int = 4) -> Tuple[float, Dict]:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return dt, data


def chat_stream_ttft(
    url: str, model: str, messages: List[Dict[str, str]], max_tokens: Optional[int] = None
) -> Tuple[float, float, Dict]:
    payload: Dict = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft: Optional[float] = None
    usage: Dict = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                    ttft = time.monotonic() - t0
    total = time.monotonic() - t0
    return (ttft if ttft is not None else total), total, {"usage": usage}


def make_block(seed_tag: str, words: int) -> str:
    """Deterministic high-entropy text (~1.3-1.5 tokens/word) that won't collide across runs."""
    parts = [f"SESSION_DIAG_TAG={seed_tag}"]
    for i in range(words):
        parts.append(f"{seed_tag}_{i:05d}_v{(i * 2654435761) & 0xFFFF:04x}")
    return " ".join(parts)


def usage_of(resp: Dict) -> Tuple[int, int]:
    u = resp.get("usage") or {}
    pt = int(u.get("prompt_tokens", 0))
    ct = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    return pt, ct


def cmd_verify(args: argparse.Namespace) -> int:
    run_id = f"diag{int(time.time())}"
    url = args.url
    model = args.model
    sdir = args.sessions_dir
    failures: List[str] = []

    def disk_snapshot() -> Optional[Tuple[int, int, int]]:
        if not sdir:
            return None
        _, ents = scan_dir(sdir)
        return (len(ents), sum(1 for e in ents if e.has_base), sum(e.size for e in ents))

    print(f"=== TensorFold Session Cache Verification (run_id={run_id}) ===")
    print(f"Target: {url} (model={model})")
    if sdir:
        print(f"Sessions dir: {resolve_rank_dir(sdir)}")

    # -------------------------------------------------------------------------
    # Scenario 1: Idle Chat A survives 28 growing turns of Active Chat B
    # -------------------------------------------------------------------------
    print("\n[Scenario 1] Idle Chat A survival under Active Chat B churn", flush=True)
    snap_before = disk_snapshot()
    chat_a_sys = make_block(f"{run_id}_A", 140)  # ~2200 tokens
    chat_a = [
        {"role": "system", "content": chat_a_sys},
        {"role": "user", "content": "Acknowledge with OK."},
    ]
    dt_a0, r_a0 = chat_call(url, model, chat_a)
    pt_a0, ct_a0 = usage_of(r_a0)
    print(f"  Seed Chat A: prompt={pt_a0} cached={ct_a0} elapsed={dt_a0:.2f}s", flush=True)

    chat_b = [
        {"role": "system", "content": make_block(f"{run_id}_B", 90)},  # ~1500 tokens
    ]
    turns = args.churn_turns
    for t in range(turns):
        chat_b.append({"role": "user", "content": f"Turn {t}: " + make_block(f"{run_id}_B_t{t}", 12)})
        dt_b, r_b = chat_call(url, model, chat_b)
        pt_b, ct_b = usage_of(r_b)
        chat_b.append({"role": "assistant", "content": "OK"})
        if t in (0, turns // 2, turns - 1):
            print(f"  Chat B turn {t+1:2d}/{turns}: prompt={pt_b} cached={ct_b} elapsed={dt_b:.2f}s", flush=True)

    snap_after_churn = disk_snapshot()
    chat_a.append({"role": "assistant", "content": "OK"})
    chat_a.append({"role": "user", "content": "Follow-up after churn: reply OK."})
    dt_a1, r_a1 = chat_call(url, model, chat_a)
    pt_a1, ct_a1 = usage_of(r_a1)
    print(f"  Resume Chat A: prompt={pt_a1} cached={ct_a1} elapsed={dt_a1:.2f}s", flush=True)
    if snap_before and snap_after_churn:
        df = snap_after_churn[0] - snap_before[0]
        db = (snap_after_churn[2] - snap_before[2]) / (1 << 20)
        print(f"  NVMe delta during Chat B churn: {df:+d} files, {db:+.1f} MiB", flush=True)
        if df > 2:
            failures.append(f"Scenario 1: Chat B churn wrote {df} new NVMe files (expected <= 2 with skip_covered)")
    if ct_a1 < int(pt_a0 * 0.9):
        failures.append(f"Scenario 1: Chat A lost cache (cached={ct_a1} vs seed={pt_a0})")

    # -------------------------------------------------------------------------
    # Scenario 2: NVMe park + resume + delta park + resume
    # -------------------------------------------------------------------------
    print("\n[Scenario 2] NVMe park, resume, delta park, and re-resume", flush=True)
    snap_s2_0 = disk_snapshot()
    chat_d = [
        {"role": "system", "content": make_block(f"{run_id}_D0", 120)},  # ~2000 tokens
        {"role": "user", "content": "Initial message: reply OK."},
    ]
    dt_d0, r_d0 = chat_call(url, model, chat_d)
    pt_d0, _ = usage_of(r_d0)
    chat_d.append({"role": "assistant", "content": "OK"})
    print(f"  Seed Chat D0: prompt={pt_d0} elapsed={dt_d0:.2f}s", flush=True)

    # Push Chat D0 out of 256 MiB RAM (~20-26 snapshots at ~10-14 MiB each) using distinct chats > 1024 tokens
    push_n = args.push_chats
    for i in range(push_n):
        m = [
            {"role": "system", "content": make_block(f"{run_id}_P1_{i}", 80)},  # ~1300 tokens
            {"role": "user", "content": "Reply OK."},
        ]
        chat_call(url, model, m)
    print(f"  Pushed {push_n} distinct chats to force Chat D0 to NVMe", flush=True)

    # Resume Chat D0 from NVMe and extend it
    chat_d.append({"role": "user", "content": "Extend 1: " + make_block(f"{run_id}_D0_e1", 60)})
    dt_d1, r_d1 = chat_call(url, model, chat_d)
    pt_d1, ct_d1 = usage_of(r_d1)
    chat_d.append({"role": "assistant", "content": "OK"})
    print(f"  Resume+Extend Chat D0 (from NVMe): prompt={pt_d1} cached={ct_d1} elapsed={dt_d1:.2f}s", flush=True)
    if ct_d1 < int(pt_d0 * 0.9):
        failures.append(f"Scenario 2: Chat D0 first NVMe resume missed (cached={ct_d1} vs seed={pt_d0})")

    # Push extended Chat D0 back to NVMe (should write a delta file on D0's base!)
    for i in range(push_n):
        m = [
            {"role": "system", "content": make_block(f"{run_id}_P2_{i}", 80)},
            {"role": "user", "content": "Reply OK."},
        ]
        chat_call(url, model, m)
    snap_s2_1 = disk_snapshot()

    # Resume extended Chat D0 through its delta chain
    chat_d.append({"role": "user", "content": "Extend 2: reply OK."})
    dt_d2, r_d2 = chat_call(url, model, chat_d)
    pt_d2, ct_d2 = usage_of(r_d2)
    print(f"  Re-resume Chat D0 (delta chain):   prompt={pt_d2} cached={ct_d2} elapsed={dt_d2:.2f}s", flush=True)
    if ct_d2 < int(pt_d1 * 0.9):
        failures.append(f"Scenario 2: Chat D0 delta-chain resume missed (cached={ct_d2} vs prev={pt_d1})")
    if snap_s2_0 and snap_s2_1:
        new_deltas = snap_s2_1[1] - snap_s2_0[1]
        print(f"  New delta .tfs files created: {new_deltas:+d}", flush=True)
        if new_deltas < 1:
            failures.append("Scenario 2: expected >= 1 new delta .tfs file on NVMe")

    # -------------------------------------------------------------------------
    # Scenario 3: Shortened/edited prompt NVMe prefix rewind (0144 + SESSION_REWIND)
    # -------------------------------------------------------------------------
    print("\n[Scenario 3] Shortened prompt NVMe prefix rewind (0144 + SESSION_REWIND=1)", flush=True)
    shared_prefix = make_block(f"{run_id}_R_shared", 420)  # ~7000 tokens (> 2 * 2672 rewind rows)
    long_tail = make_block(f"{run_id}_R_longtail", 180)    # ~3000 tokens -> total ~10000 tokens
    chat_r_long = [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": long_tail + " Reply OK."},
    ]
    dt_r0, r_r0 = chat_call(url, model, chat_r_long)
    pt_r0, _ = usage_of(r_r0)
    print(f"  Seed Chat R (long): prompt={pt_r0} elapsed={dt_r0:.2f}s", flush=True)

    for i in range(push_n):
        m = [
            {"role": "system", "content": make_block(f"{run_id}_P3_{i}", 80)},
            {"role": "user", "content": "Reply OK."},
        ]
        chat_call(url, model, m)
    print(f"  Pushed {push_n} distinct chats to force Chat R to NVMe", flush=True)

    # Send a SHORTER prompt that matches shared_prefix (~7000 tok) and diverges early
    chat_r_short = [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": "Short edited follow-up: reply OK."},
    ]
    dt_r1, r_r1 = chat_call(url, model, chat_r_short)
    pt_r1, ct_r1 = usage_of(r_r1)
    print(f"  Shortened rewind Chat R: prompt={pt_r1} (< {pt_r0}) cached={ct_r1} elapsed={dt_r1:.2f}s", flush=True)
    if ct_r1 < int(pt_r1 * 0.85):
        failures.append(f"Scenario 3: NVMe prefix rewind missed (cached={ct_r1} of {pt_r1})")

    # -------------------------------------------------------------------------
    # Scenario 4: Concurrent 3-stream cached resume with omitted max_tokens (0149)
    # -------------------------------------------------------------------------
    print("\n[Scenario 4] Concurrent 3-stream cached resume with omitted max_tokens (0149)", flush=True)
    chat_c = [
        {"role": "system", "content": make_block(f"{run_id}_C", 180)},
        {"role": "user", "content": "Reply with OK."},
    ]
    dt_c0, r_c0 = chat_call(url, model, chat_c, max_tokens=8)
    pt_c0, _ = usage_of(r_c0)
    chat_c.append({"role": "assistant", "content": "OK"})
    chat_c_followup = list(chat_c) + [{"role": "user", "content": "Concurrent resume follow-up: reply OK."}]
    print(f"  Seed Chat C: prompt={pt_c0} elapsed={dt_c0:.2f}s", flush=True)

    bg_prompts = [
        [{"role": "user", "content": f"({run_id}_bg{i}) Count from 1 to 250, one number per line, no skipping."}]
        for i in range(3)
    ]
    # 2 omitted-max_tokens streams + 1 capped stream = 3 ongoing streams on a 4-lane server
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        bg_futs = [
            ex.submit(chat_stream_ttft, url, model, bg_prompts[0], None),
            ex.submit(chat_stream_ttft, url, model, bg_prompts[1], None),
            ex.submit(chat_stream_ttft, url, model, bg_prompts[2], 300),
        ]
        time.sleep(1.5)
        res_fut = ex.submit(chat_stream_ttft, url, model, chat_c_followup, None)
        ttft_c1, tot_c1, u_c1 = res_fut.result()
        bg_res = [f.result() for f in bg_futs]
    pt_c1, ct_c1 = usage_of(u_c1)
    bg_max_tot = max(r[1] for r in bg_res)
    print(
        f"  Concurrent resume Chat C: ttft={ttft_c1:.3f}s total={tot_c1:.3f}s prompt={pt_c1} cached={ct_c1} (bg max={bg_max_tot:.2f}s)",
        flush=True,
    )
    if ct_c1 < int(pt_c0 * 0.9):
        failures.append(f"Scenario 4: concurrent resume missed cache (cached={ct_c1} vs seed={pt_c0})")
    if ttft_c1 > 2.5:
        failures.append(f"Scenario 4: concurrent cached resume TTFT too slow ({ttft_c1:.3f}s > 2.5s; likely queued behind SHORT_RESERVE_LANES)")

    print("\n=== Summary ===")
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    print("  ALL SCENARIOS PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TensorFold session cache diagnostics & scenario verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Audit .tfs files in a /sessions directory")
    p_ins.add_argument("sessions_dir", help="Path to /sessions root or <compat>/rankN dir")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Run live session cache scenarios against TensorFold API")
    p_ver.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    p_ver.add_argument("--model", default="DeepSeek-V4.1-Flash", help="Model name")
    p_ver.add_argument("--sessions-dir", default=None, help="Optional local /sessions path for disk assertions")
    p_ver.add_argument("--churn-turns", type=int, default=28, help="Growing turns in Scenario 1 (default: 28)")
    p_ver.add_argument("--push-chats", type=int, default=26, help="Distinct chats to force NVMe park (default: 26)")
    p_ver.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
