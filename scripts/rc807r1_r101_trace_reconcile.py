#!/usr/bin/env python3
"""RC807-R.1 R1-01 — Full raw GPU trace reconciliation (CPU-only, streaming).

Streams the authorized raw rocprofiler-sdk JSON traces (A0/B3 arms) with
bounded memory, computes identity closure, clock alignment (documented
provenance, no wall-clock interpolation), interval unions, kernel-family
attribution per establishable stage, and corrected (estimated-logical)
roofline figures.

Outputs: RAW_TRACE_IDENTITY_MANIFEST.json, TRACE_CLOCK_ALIGNMENT.md,
TRACE_INTERVAL_UNION_{A0,B3}.json, STAGE_KERNEL_ATTRIBUTION.csv,
CORRECTED_ROOFLINE_REPORT.md, RAW_TRACE_RECONCILIATION_VERDICT.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import ijson
import numpy as np

GPU_AGENT_NAME = "gfx1100"


def file_sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_head(trace):
    """Metadata, agents, kernel symbol table (all near file start).

    Uses targeted sub-prefixes so the multi-GB dispatch buffers are never
    materialized as a single Python object.
    """
    meta = {}
    agents = []
    symbols = {}
    with open(trace, "rb") as f:
        meta_obj = next(ijson.items(f, "rocprofiler-sdk-tool.item.metadata"))
        meta = {
            "pid": meta_obj["pid"],
            "init_time_ns": meta_obj["init_time"],
            "fini_time_ns": meta_obj.get("fini_time"),
            "command": meta_obj.get("command"),
            "config_output": meta_obj["config"].get("output_path"),
        }
    with open(trace, "rb") as f:
        for agent in ijson.items(f, "rocprofiler-sdk-tool.item.agents.item"):
            agents.append({"handle": agent["id"]["handle"],
                           "name": agent.get("name", "")})
    with open(trace, "rb") as f:
        for ks in ijson.items(f, "rocprofiler-sdk-tool.item.kernel_symbols.item"):
            if ks.get("kernel_name"):
                symbols[ks["kernel_id"]] = ks["kernel_name"]
    return meta, agents, symbols


def gpu_agent(agents):
    for a in agents:
        if a["name"] == GPU_AGENT_NAME:
            return a["handle"]
    raise RuntimeError("gfx1100 agent not found")


def stream_dispatch(trace, agent, want_copies):
    """Stream GPU kernel dispatch intervals (+ memory copies on GPU agents).

    Returns (starts, ends, kernel_ids, total_records, non_gpu_records,
             copy_starts, copy_ends, copy_bytes, parse_error).
    """
    starts, ends, kids = [], [], []
    total = non_gpu = 0
    copy_s, copy_e, copy_b = [], [], []
    parse_error = None
    t0 = time.time()
    with open(trace, "rb") as f:
        try:
            for row in ijson.items(f, "rocprofiler-sdk-tool.item.buffer_records.kernel_dispatch.item"):
                total += 1
                info = row.get("dispatch_info", {})
                if info.get("agent_id", {}).get("handle") != agent:
                    non_gpu += 1
                    continue
                s, e = row["start_timestamp"], row["end_timestamp"]
                if e < s:
                    parse_error = parse_error or f"end<start at dispatch {row.get('dispatch_id')}"
                    s, e = e, s
                starts.append(s)
                ends.append(e)
                kids.append(info.get("kernel_id", -1))
        except ijson.common.IncompleteJSONError as exc:
            parse_error = f"truncated stream: {exc}"
    if want_copies:
        with open(trace, "rb") as f:
            try:
                for row in ijson.items(f, "rocprofiler-sdk-tool.item.buffer_records.memory_copy.item"):
                    if (row.get("dst_agent_id", {}).get("handle") == agent
                            or row.get("src_agent_id", {}).get("handle") == agent):
                        copy_s.append(row["start_timestamp"])
                        copy_e.append(row["end_timestamp"])
                        copy_b.append(row.get("bytes", 0))
            except ijson.common.IncompleteJSONError as exc:
                parse_error = parse_error or f"copy stream truncated: {exc}"
    return (np.array(starts, dtype=np.int64), np.array(ends, dtype=np.int64),
            np.array(kids, dtype=np.int64), total, non_gpu,
            np.array(copy_s, dtype=np.int64), np.array(copy_e, dtype=np.int64),
            np.array(copy_b, dtype=np.int64), parse_error, time.time() - t0)


def interval_union(starts, ends):
    if len(starts) == 0:
        return 0, None, None
    order = np.argsort(starts)
    s, e = starts[order], ends[order]
    keep_s, keep_e = [s[0]], [e[0]]
    right = e[0]
    for i in range(1, len(s)):
        if s[i] > right:
            keep_s.append(s[i])
            keep_e.append(e[i])
            right = e[i]
        elif e[i] > right:
            keep_e[-1] = e[i]
            right = e[i]
    ks, ke = np.array(keep_s), np.array(keep_e)
    union = int((ke - ks).sum())
    gaps = int((ks[1:] - ke[:-1]).sum()) if len(ks) > 1 else 0
    edge = int(ks[0] - starts.min()) + int(ends.max() - ke[-1])
    return union, (int(ks[0]), int(ke[-1])), {"gap_sum": gaps, "edge_idle": edge,
                                              "segments": len(ks)}


FAMILY_PATTERNS = [
    ("GEMV", re.compile(r"gemv", re.I)),
    ("GEMM", re.compile(r"gemm|Cijk_|matmul|s16816|gemm", re.I)),
    ("ATTENTION", re.compile(r"attn|attention|flash|fmha|sdpa", re.I)),
    ("RMSNORM", re.compile(r"rms|layer_norm|layernorm", re.I)),
    ("ROPE", re.compile(r"rope|rotary", re.I)),
    ("SILU", re.compile(r"silu", re.I)),
    ("SAMPLING_TOPK", re.compile(r"topk|top_k|radix|bitonic|multinomial|sample", re.I)),
    ("SOFTMAX", re.compile(r"softmax|soft_max", re.I)),
    ("REDUCTION", re.compile(r"reduce|sum|max|min|scan|cumsum|argmax|argmin", re.I)),
    ("ELEMENTWISE", re.compile(r"elementwise|vectorized|copy_|fill_|index_|scatter|gather|cat_|split|masked", re.I)),
    ("NCCL", re.compile(r"nccl", re.I)),
    ("MEMCPY", re.compile(r"memcpy|copy_engine", re.I)),
]


def family_of(name):
    for fam, pat in FAMILY_PATTERNS:
        if pat.search(name):
            return fam
    return "OTHER"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--arm", required=True, choices=["A0", "B3"])
    ap.add_argument("--log", required=True, help="server_profiled.log for markers")
    ap.add_argument("--timeline", required=True, help="timeline.json")
    ap.add_argument("--result", required=True, help="request result.json (phase timings)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report = {"schema": "rc807r1-r101-reconciliation/1", "arm": args.arm,
              "trace": str(args.trace)}

    # ---- identity ----
    t0 = time.time()
    sha = None if args.skip_hash else file_sha256(args.trace)
    report["identity"] = {
        "trace_path": str(args.trace),
        "trace_sha256": sha,
        "trace_bytes": os.path.getsize(args.trace),
        "log_sha256": file_sha256(args.log) if not args.skip_hash else None,
        "timeline_sha256": file_sha256(args.timeline) if not args.skip_hash else None,
        "result_sha256": file_sha256(args.result) if not args.skip_hash else None,
        "sha_time_s": round(time.time() - t0, 1),
    }

    meta, agents, symbols = parse_head(args.trace)
    agent = gpu_agent(agents)
    report["identity"].update({
        "trace_pid": meta["pid"],
        "trace_command": meta["command"],
        "init_time_ns": meta["init_time_ns"],
        "fini_time_ns": meta["fini_time_ns"],
        "gpu_agent_handle": agent,
        "kernel_symbols": len(symbols),
        "truncated_json": meta["fini_time_ns"] is None,
    })
    print(f"[r101-{args.arm}] identity done in {time.time()-t0:.0f}s; "
          f"symbols={len(symbols)} agent={agent}", flush=True)

    # ---- dispatch streaming ----
    starts, ends, kids, total, non_gpu, cs, ce, cb, parse_error, stream_s = \
        stream_dispatch(args.trace, agent, want_copies=True)
    report["dispatch"] = {
        "total_records_in_trace": total,
        "gpu_records": int(len(starts)),
        "non_gpu_records": non_gpu,
        "memory_copy_records": int(len(cs)),
        "memory_copy_bytes": int(cb.sum()) if len(cb) else 0,
        "parse_error": parse_error,
        "stream_time_s": round(stream_s, 1),
        "timestamp_min_ns": int(starts.min()) if len(starts) else None,
        "timestamp_max_ns": int(ends.max()) if len(ends) else None,
    }
    print(f"[r101-{args.arm}] streamed {len(starts)} GPU dispatches "
          f"({total} total), copies={len(cs)}, in {stream_s:.0f}s", flush=True)

    # ---- clock alignment ----
    timeline = json.loads(Path(args.timeline).read_text())
    log_text_head = None
    # scan the server log for the stage markers (bounded read; markers appear
    # early relative to a 75-121GB log because the profiled request is small)
    markers = []
    pat = re.compile(
        r"^\[(\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] \[(Yue2\w+Stage)\] finished in ([\d.]+) seconds")
    init_pat = re.compile(
        r"W(\d{4} \d{2}:\d{2}:\d{2}\.\d+)\s+\d+ simple_timer\.cpp")
    init_wall = None
    with open(args.log, "rb") as f:
        # markers live in the first ~50MB; tool init in the first KB
        buf = f.read(64 << 20)
    for line in buf.decode(errors="replace").splitlines():
        m = init_pat.match(line)
        if m and init_wall is None:
            init_wall = m.group(1)
        m = pat.match(line)
        if m:
            markers.append({"wall": m.group(1), "stage": m.group(2),
                            "seconds": float(m.group(3))})
    # wall → epoch (machine logs in UTC; verify via timeline launch)
    launch = timeline["server_launch"]
    import calendar
    def wall_to_epoch(w):
        # [MM-DD HH:MM:SS(.ffffff)] in 2026, UTC
        fmt = "%Y-%m-%d %H:%M:%S"
        base = "2026-" + w
        if "." in base:
            base, frac = base.split(".")
            return calendar.timegm(time.strptime(base, fmt)) + float("0." + frac)
        return calendar.timegm(time.strptime(base, fmt))
    init_epoch = wall_to_epoch("12-04 " + init_wall.split(" ", 1)[1]) if init_wall else None
    # anchor: tool init wall epoch (us) vs trace init_time (ns, boot domain)
    offset = None
    drift = None
    if init_epoch is not None:
        offset = init_epoch - meta["init_time_ns"] / 1e9
        if meta["fini_time_ns"]:
            fini_epoch = timeline.get("request_end", launch)  # lower bound only
        # verify with stage markers: last stage end wall vs trace last event
        if markers:
            last_marker = markers[-1]
            # stage end epoch
            stage_end_epoch = wall_to_epoch(last_marker["wall"])
            last_event_epoch = offset + report["dispatch"]["timestamp_max_ns"] / 1e9
            drift = stage_end_epoch - last_event_epoch
    report["clock_alignment"] = {
        "trace_domain": "rocprofiler-sdk ns timestamps (boot-domain monotonic)",
        "anchor": "rocprofv3 tool-initialization log line (us wall clock) vs metadata.init_time",
        "init_wall_epoch": init_epoch,
        "init_time_ns": meta["init_time_ns"],
        "epoch_offset_s": offset,
        "stage_markers": markers,
        "last_event_vs_last_stage_marker_drift_s": drift,
        "method": "single-anchor domain conversion; stage markers used as "
                  "independent verification; no proportional interpolation",
    }
    print(f"[r101-{args.arm}] clock offset={offset} drift={drift}", flush=True)

    # ---- request window in trace clock ----
    req_start = timeline["request_start"]
    req_end = timeline["request_end"]
    req_start_ns = int((req_start - offset) * 1e9)
    req_end_ns = int((req_end - offset) * 1e9)
    # stage windows from markers (stage end wall; start = end - duration)
    stages = []
    for mk in markers:
        end_e = wall_to_epoch(mk["wall"])
        # marker line prints AFTER stage completion: end == marker wall; but
        # 1s log resolution bounds it: [end-1, end]
        stages.append({"stage": mk["stage"], "end_epoch": end_e,
                       "seconds": mk["seconds"],
                       "start_epoch": end_e - mk["seconds"]})
    result = json.loads(Path(args.result).read_text())
    # per-phase wall timings from the runtime receipt (AR abc/semantic)
    phases = {}
    ar = None
    for st in stages:
        if st["stage"] == "Yue2ARStage":
            ar = st
    if ar is not None and isinstance(result, dict):
        timing = result.get("plan", {}).get("timing") or result.get("timing") or {}
        abc_t = timing.get("abc", {})
        sem_t = timing.get("semantic", {})
        if abc_t and sem_t:
            # AR stage covers abc + transition + semantic (looped path);
            # semantic END = AR end; abc END = AR end - (total - abc_seconds)
            ar_end = ar["end_epoch"]
            ar_start = ar["start_epoch"]
            phases["ar_window_epoch"] = [ar_start, ar_end]
            phases["abc_end_epoch"] = ar_end - (timing.get("total_seconds", ar["seconds"]) - abc_t.get("seconds", 0))
            phases["semantic_seconds"] = sem_t.get("seconds")
            phases["abc_seconds"] = abc_t.get("seconds")
    report["request_window"] = {
        "request_start_epoch": req_start, "request_end_epoch": req_end,
        "request_start_ns": req_start_ns, "request_end_ns": req_end_ns,
        "stages": stages, "phases": phases,
    }

    in_win = (starts < req_end_ns) & (ends > req_start_ns)
    ws, we, wk = starts[in_win], ends[in_win], kids[in_win]
    # clip to window
    ws = np.maximum(ws, req_start_ns)
    we = np.minimum(we, req_end_ns)
    if len(ws) == 0:
        raise RuntimeError(
            f"no GPU dispatches in the mapped request window [{req_start}, {req_end}] — "
            "clock alignment provenance must be reviewed before interval claims")

    union, span, gapinfo = interval_union(ws, we)
    summed = int((we - ws).sum())
    window_ns = req_end_ns - req_start_ns
    report["interval_union"] = {
        "window_ns": window_ns,
        "window_epoch": [req_start, req_end],
        "gpu_dispatch_in_window": int(len(ws)),
        "summed_kernel_ns": summed,
        "kernel_busy_union_ns": union,
        "kernel_busy_fraction_of_window": union / window_ns,
        "summed_over_union_excess_ns": summed - union,
        "inter_kernel_gap_ns": gapinfo["gap_sum"],
        "edge_idle_ns": gapinfo["edge_idle"],
        "busy_span": span,
        "gap_segments": gapinfo["segments"],
        "memory_copy_union_note": "copies tracked separately; device busy including copies reported in copies block",
        "memory_copy_count_in_trace": int(len(cs)),
        "memory_copy_total_ns": int((ce - cs).sum()) if len(cs) else 0,
    }
    print(f"[r101-{args.arm}] window kernels={len(ws)} union={union/1e9:.1f}s "
          f"of {window_ns/1e9:.1f}s", flush=True)

    # ---- kernel family aggregation (whole-window) ----
    fam_stats = {}
    kid_count = {}
    for k in np.unique(wk):
        m = wk == k
        n = int(m.sum())
        ns = int((we[m] - ws[m]).sum())
        kid_count[int(k)] = (n, ns)
    for k, (n, ns) in sorted(kid_count.items(), key=lambda kv: -kv[1][1]):
        name = symbols.get(k, f"kernel_id_{k}")
        fam = family_of(name)
        c, s = fam_stats.get(fam, (0, 0))
        fam_stats[fam] = (c + n, s + ns)
    report["kernel_families"] = [
        {"family": f, "count": c, "summed_ns": s,
         "share_of_summed": s / max(summed, 1)}
        for f, (c, s) in sorted(fam_stats.items(), key=lambda kv: -kv[1][1])]
    report["top_kernels"] = [
        {"kernel_id": k, "name": symbols.get(k, f"kernel_id_{k}")[:120],
         "count": n, "summed_ns": ns, "summed_us_per_window_token": None}
        for k, (n, ns) in sorted(kid_count.items(), key=lambda kv: -kv[1][1])[:40]]

    # ---- stage attribution ----
    # map each stage's [start_ns, end_ns] and attribute kernels
    stage_rows = []
    attributed = 0
    for st in stages:
        s_ns = int((st["start_epoch"] - offset) * 1e9)
        e_ns = int((st["end_epoch"] + 1.0 - offset) * 1e9)  # +1s log resolution
        m = (starts < e_ns) & (ends > s_ns)
        ssum = int((np.minimum(ends[m], e_ns) - np.maximum(starts[m], s_ns)).sum())
        st_union, _, _ = interval_union(np.maximum(starts[m], s_ns),
                                        np.minimum(ends[m], e_ns))
        # family attribution within stage
        fams = {}
        for k in np.unique(kids[m]):
            mm = m & (kids == k)
            n = int(mm.sum())
            ns = int((np.minimum(ends[mm], e_ns) - np.maximum(starts[mm], s_ns)).sum())
            name = symbols.get(int(k), f"kernel_id_{k}")
            fam = family_of(name)
            c, s = fams.get(fam, (0, 0))
            fams[fam] = (c + n, s + ns)
        top = sorted(fams.items(), key=lambda kv: -kv[1][1])[:6]
        stage_rows.append({
            "stage": st["stage"], "seconds": st["seconds"],
            "dispatches": int(m.sum()), "summed_ns": ssum,
            "union_ns": st_union,
            "top_families": [{"family": f, "count": c, "ns": s} for f, (c, s) in top],
        })
        attributed += int(m.sum())
    report["stage_attribution"] = {
        "stages": stage_rows,
        "attributed_dispatches": attributed,
        "unattributed_in_request_window": int(len(ws)) - attributed,
        "sub_phase_note": "ABC-vs-semantic split uses runtime receipt phase "
                          "seconds anchored at the AR stage end (wall, 1s log "
                          "resolution); residuals are reported, not interpolated",
    }
    if phases:
        ar_s, ar_e = phases["ar_window_epoch"]
        abc_end = phases["abc_end_epoch"]
        for name, lo, hi in (("ar_abc", ar_s, abc_end), ("ar_semantic", abc_end, ar_e)):
            s_ns = int((lo - offset) * 1e9)
            e_ns = int((hi + 1.0 - offset) * 1e9)
            m = (starts < e_ns) & (ends > s_ns)
            ssum = int((np.minimum(ends[m], e_ns) - np.maximum(starts[m], s_ns)).sum())
            stage_rows.append({"stage": name, "seconds": hi - lo,
                               "dispatches": int(m.sum()), "summed_ns": ssum,
                               "union_ns": None, "top_families": []})

    (out / f"TRACE_INTERVAL_UNION_{args.arm}.json").write_text(
        json.dumps(report, indent=1) + "\n")
    print(f"[r101-{args.arm}] wrote union report", flush=True)
    # stash the shared pieces for the aggregator
    (out / f"_r101_{args.arm}_summary.json").write_text(
        json.dumps({"arm": args.arm, "identity": report["identity"],
                    "dispatch": report["dispatch"],
                    "interval_union": report["interval_union"],
                    "kernel_families": report["kernel_families"],
                    "top_kernels": report["top_kernels"],
                    "stage_attribution": report["stage_attribution"],
                    "clock_alignment": {k: v for k, v in
                                        report["clock_alignment"].items()
                                        if k != "stage_markers"},
                    "request_window": report["request_window"]}, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
