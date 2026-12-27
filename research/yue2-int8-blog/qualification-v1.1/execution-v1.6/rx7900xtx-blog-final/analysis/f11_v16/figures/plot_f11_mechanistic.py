#!/usr/bin/env python3
"""F11 v1.6 mechanistic / accounting figures 1, 5, 6, 7, 8.

Second F11 script (the first is plot_f11_foundational.py, figures 2/3/4/12).
All outputs go to F/analysis/f11_v16/{figures,chart_data}.  This script also
updates FIGURES_MANIFEST.json (adding the five new figure records and hashes),
reading the manifest written by plot_f11_foundational.py first.

Run with runtime-rocm101 venv:
  source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
  cd F
  python3 analysis/f11_v16/figures/plot_f11_foundational.py
  python3 analysis/f11_v16/figures/plot_f11_mechanistic.py

Inputs (read-only, frozen F evidence):
  - F/analysis/f01_v16/F01_B1_SUMMARY.json, B1_QUANT_VERIFY.json,
    B1_GEMV_VERIFY.json, B1_SYNTHETIC_MATRIX_VERIFY.json, B1_ISA_VERIFICATION.json
  - F/analysis/f03_v16/B2_QUANT_VERIFY.json, B2_REPLAY_VS_REXACT.json,
    B2_SYNTHETIC_MATRIX_VERIFY.json, B2_MICROBENCH_INTERLEAVED.json,
    B2_DECISION_INPUT.json
  - F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json
  - F/analysis/f02_v16/compare_R_B0.csv, compare_B0_B1.csv, compare_R_B1.csv,
    compare_R_B0.json, compare_B0_B1.json, compare_R_B1.json,
    top1_tie_audit.json
  - F/generation_runs_B.jsonl (time-share labels for the chain diagram)
No GPU is used; no threshold is changed. Values are quoted, not invented; any
quantity that was not measured is labelled NOT MEASURED.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch, Circle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
F11 = HERE.parent
F = HERE.parents[2]
CD = F11 / "chart_data"
FIG = HERE
DPI = 300


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rel(p):
    return Path(p).resolve().relative_to(F).as_posix()


# =========================================================== FIGURE 1 DATA
def build_fig1_tables(gen):
    """Chain nodes + optimization positions; share numbers recomputed from the 384 ledger."""
    wall = sum(float(r["client_wall_s"]) for r in gen)
    sec = {
        "abc": sum(float(r["yue2_timing"]["abc"]["seconds"]) for r in gen),
        "semantic": sum(float(r["yue2_timing"]["semantic"]["seconds"]) for r in gen),
        "nar": sum(float(r["yue2_stage_seconds"]["yue2_nar_seconds"]) for r in gen),
        "vae_decode": sum(float(r["yue2_stage_seconds"]["yue2_vae_decode_seconds"]) for r in gen),
        "vae_write": sum(float(r["yue2_stage_seconds"]["yue2_vae_write_seconds"]) for r in gen),
    }
    sec["other"] = wall - sum(sec.values())
    if sec["other"] < 0:
        raise SystemExit("negative stage residual in figure-1 time shares")

    def pct(x):
        return 100.0 * x / wall

    nodes = [
        {"order": 0, "stage_id": "prompt", "stage_label": "Prompt: text + lyrics + style",
         "detail": "HTTP request input; tokenizer prompt; not a timed stage in the generation ledger",
         "share_of_client_wall_pct": "", "seconds": "", "evidence": "INPUT"},
        {"order": 1, "stage_id": "abc", "stage_label": "ABC symbolic plan — AR decode",
         "detail": "HIP Graph step graph; DeepSelect top-k; FlashAttention; 165 INT8 linear layers",
         "share_of_client_wall_pct": pct(sec["abc"]), "seconds": sec["abc"],
         "evidence": "yue2_timing.abc.seconds"},
        {"order": 2, "stage_id": "semantic", "stage_label": "Semantic acoustic tokens (25 Hz) — AR decode",
         "detail": "HIP Graph step graph; DeepSelect top-k; FlashAttention; 165 INT8 linear layers",
         "share_of_client_wall_pct": pct(sec["semantic"]), "seconds": sec["semantic"],
         "evidence": "yue2_timing.semantic.seconds"},
        {"order": 3, "stage_id": "nar", "stage_label": "NAR flow matching — 32 midpoint steps",
         "detail": "64 velocity replays per request (2 per ODE step); NAR velocity graph",
         "share_of_client_wall_pct": pct(sec["nar"]), "seconds": sec["nar"],
         "evidence": "yue2_stage_seconds.yue2_nar_seconds"},
        {"order": 4, "stage_id": "vae_decode", "stage_label": "Legacy VAE decode — FP32",
         "detail": "core 1024, halo 16; V1 fast path (MIOPEN_FIND_MODE=FAST) in v1.5 timing",
         "share_of_client_wall_pct": pct(sec["vae_decode"]), "seconds": sec["vae_decode"],
         "evidence": "yue2_stage_seconds.yue2_vae_decode_seconds"},
        {"order": 5, "stage_id": "vae_write", "stage_label": "48 kHz stereo WAV → PCM24 FLAC write",
         "detail": "audio write to disk", "share_of_client_wall_pct": pct(sec["vae_write"]),
         "seconds": sec["vae_write"], "evidence": "yue2_stage_seconds.yue2_vae_write_seconds"},
        {"order": 6, "stage_id": "other", "stage_label": "Other / HTTP overhead",
         "detail": "client_wall_s − (ABC + Semantic + NAR + VAE decode + VAE write)",
         "share_of_client_wall_pct": pct(sec["other"]), "seconds": sec["other"],
         "evidence": "residual"},
    ]
    nfields = ["order", "stage_id", "stage_label", "detail", "share_of_client_wall_pct",
               "seconds", "evidence"]
    write_csv(CD / "fig01_inference_chain_nodes.csv", nfields, nodes)

    opts = [
        {"opt_id": "O1", "short": "INT8 H128 delta", "applies_to_stage": "ABC / Semantic AR decode",
         "detail": "165 AR-decode linear layers: 165 weight_int8 + 165 weight_scale (330 keys). Normalized Hadamard-128 rotation; per-output-row weight scales; per-token per-128-channel activation scales. NOT applied: prefill, lm_head, V projections, down projections of layers 9/16/17, NAR or VAE (remain BF16/FP32).",
         "measured_evidence": "165 modules; 16 static v_dot4_i32_i8; 2,310 captured calls = 48,160 blocks",
         "status": "production B0"},
        {"opt_id": "O2", "short": "Fused quantize_act_h128 + block INT8 GEMV", "applies_to_stage": "same 165 AR-decode linear layers",
         "detail": "one fused activation-quantization kernel + block INT8 GEMV (dp4a) with int32 accumulation; activation scale × per-output-row weight_scale → BF16 output. B0 is production; B1 bit-identical to R_exact; B2 exact to R_oracle, not adopted.",
         "measured_evidence": "B1 replay: 1,028,306 quant launches (24,000,096 blocks) and 1,556,610 GEMV launches (317,586,176 blocks) over 9,434 graph steps; exact counters",
         "status": "production B0; B1/B2 candidates not adopted"},
        {"opt_id": "O3", "short": "HIP Graph — AR step graph", "applies_to_stage": "ABC + Semantic AR decode",
         "detail": "step-graph capture/replay on the real AR sampler; 19/19 requests use step_graph path; AR graphs hit 8 captures / 9 captures total incl NAR; 0 recaptures; 15 graph evictions",
         "measured_evidence": "18 requests excl warmup: 42,547 AR replays; 19 requests incl warmup: 43,701; 19/19 reconciled; hook-level",
         "status": "v1.5 instrumented evidence; v1.6 F08 recompute PASS"},
        {"opt_id": "O4", "short": "NAR velocity graph", "applies_to_stage": "NAR flow matching",
         "detail": "velocity graph capture/replay; 64 velocity replays per request (32 ODE steps x 2 evaluations); 9 NAR graph captures",
         "measured_evidence": "18 requests excl warmup: 1,152 NAR velocity replays; 19 requests incl warmup: 1,216; 64 per request",
         "status": "v1.5 instrumented evidence; v1.6 F08 recompute PASS"},
        {"opt_id": "O5", "short": "DeepSelect step-graph sampler / fused_small_k top-k", "applies_to_stage": "AR decode sampler",
         "detail": "top-k on the GPU: k=100, k_pad=512, rows=1, width=184,832; all 51 topk calls on fused_small_k; 19 eager first samples + 24 capture warmup + 8 capture body; hook-level, not kernel trace",
         "measured_evidence": "51/51 topk calls fused_small_k; 19/19 ar_path step_graph",
         "status": "v1.5 hook-level PASS; no kernel-level topk count"},
        {"opt_id": "O6", "short": "FlashAttention", "applies_to_stage": "ABC + Semantic AR attention",
         "detail": "reported attention backend in yue2_timing.abc / .semantic = flash for 384/384 rows; isolated effect not ablated in F11 evidence",
         "measured_evidence": "384/384 abc attention=flash; 384/384 semantic attention=flash; 384/384 execution=cuda_graph",
         "status": "flag recorded in ledger; not an isolated speedup measurement"},
        {"opt_id": "O7", "short": "VAE fast path (V1, MIOPEN_FIND_MODE=FAST)", "applies_to_stage": "Legacy VAE decode",
         "detail": "legacy FP32 VAE; V1 = original MIOpen find mode FAST (same code); v1.5 fixed-latent steady-state 14.83x (V0 473.47 s -> V1 31.92 s, 11 inputs, 1524.9 s audio), not whole-song; v1.6 F04 revalidation in progress at this snapshot",
         "measured_evidence": "fixed-latent V1 vs V0; VAE decode = 3.77% of client wall in v1.4 ledger",
         "status": "v1.5 measured; not an end-to-end speedup"},
    ]
    ofields = ["opt_id", "short", "applies_to_stage", "detail", "measured_evidence", "status"]
    write_csv(CD / "fig01_optimization_positions.csv", ofields, opts)

    # small evidence facts table used for the figure header/footnotes
    facts = [
        {"fact": "candidate generations", "value": len(gen), "unit": "candidates", "source": "F/generation_runs_B.jsonl"},
        {"fact": "prompts", "value": len({int(r['prompt_index']) for r in gen}), "unit": "prompts", "source": "F/generation_runs_B.jsonl"},
        {"fact": "sum client_wall_s", "value": wall, "unit": "s", "source": "F/generation_runs_B.jsonl"},
        {"fact": "abc share", "value": pct(sec["abc"]), "unit": "% of client wall", "source": "yue2_timing.abc.seconds"},
        {"fact": "semantic share", "value": pct(sec["semantic"]), "unit": "% of client wall", "source": "yue2_timing.semantic.seconds"},
        {"fact": "nar share", "value": pct(sec["nar"]), "unit": "% of client wall", "source": "yue2_stage_seconds.yue2_nar_seconds"},
        {"fact": "vae decode share", "value": pct(sec["vae_decode"]), "unit": "% of client wall", "source": "yue2_stage_seconds.yue2_vae_decode_seconds"},
        {"fact": "attention=flash abc", "value": "384/384", "unit": "rows", "source": "yue2_timing.abc.attention"},
        {"fact": "execution=cuda_graph abc", "value": "384/384", "unit": "rows", "source": "yue2_timing.abc.execution"},
    ]
    write_csv(CD / "fig01_chain_evidence_facts.csv", ["fact", "value", "unit", "source"], facts)
    return {"wall": wall, "sec": sec, "nodes": nodes, "opts": opts, "facts": facts}


# =========================================================== FIGURE 5 DATA
def build_fig5_tables(graph):
    c = graph["counts"]
    rows = []
    for phase in ("abc", "transition", "semantic"):
        allv = graph["ar_phase_all"][phase]
        excl = graph["ar_phase_excl_warmup"][phase]
        rows.append({"component": "AR step-graph replay", "phase": phase,
                     "warmup_inclusive": allv, "warmup_excluded": excl,
                     "warmup_contribution": allv - excl})
    rows.append({"component": "AR step-graph replay", "phase": "total",
                 "warmup_inclusive": c["ar_replays_all"], "warmup_excluded": c["ar_replays_excl_warmup"],
                 "warmup_contribution": c["ar_replays_warmup"]})
    rows.append({"component": "NAR velocity replay", "phase": "total",
                 "warmup_inclusive": c["nar_replays_all"], "warmup_excluded": c["nar_replays_excl_warmup"],
                 "warmup_contribution": c["nar_replays_warmup"]})
    rows.append({"component": "instrumented requests", "phase": "total",
                 "warmup_inclusive": c["request_begin_all"], "warmup_excluded": c["request_begin_excl_warmup"],
                 "warmup_contribution": c["request_begin_all"] - c["request_begin_excl_warmup"]})
    write_csv(CD / "fig05_graph_replay_accounting.csv",
              ["component", "phase", "warmup_inclusive", "warmup_excluded", "warmup_contribution"], rows)

    events = [
        {"event": "AR step-graph captures", "value": graph["captures_by_kind"]["ar_step_graph"], "notes": "ar_step_graph"},
        {"event": "NAR velocity-graph captures", "value": graph["captures_by_kind"]["nar_velocity_graph"], "notes": "nar_velocity_graph"},
        {"event": "recaptures", "value": graph["recapture_captures"], "notes": "recapture_captures"},
        {"event": "graph evictions", "value": graph["graph_evictions"], "notes": "graph_eviction events"},
        {"event": "cache acquire miss", "value": graph["cache_acquire_results"]["miss"], "notes": "cache_acquire result"},
        {"event": "cache acquire capture", "value": graph["cache_acquire_results"]["capture"], "notes": "cache_acquire result"},
        {"event": "cache acquire hit", "value": graph["cache_acquire_results"]["hit"], "notes": "cache_acquire result"},
        {"event": "top-k calls (fused_small_k)", "value": graph["topk_paths"]["fused_small_k"], "notes": "all topk calls"},
        {"event": "AR path = step_graph", "value": graph["ar_paths"]["step_graph"], "notes": "requests"},
        {"event": "AR accounting rows reconciled", "value": graph["counts"]["ar_accounting_reconciled"], "notes": "out of 19 rows"},
    ]
    write_csv(CD / "fig05_graph_capture_events.csv", ["event", "value", "notes"], events)

    summary = {
        "event_count": graph["event_count"],
        "event_file_sha256": graph["event_file_sha256"],
        "request_begin_all": c["request_begin_all"],
        "request_begin_excl_warmup": c["request_begin_excl_warmup"],
        "warmup_request_ids": ";".join(c["warmup_request_ids"]),
        "ar_replays_all": c["ar_replays_all"],
        "ar_replays_excl_warmup": c["ar_replays_excl_warmup"],
        "ar_replays_warmup": c["ar_replays_warmup"],
        "nar_replays_all": c["nar_replays_all"],
        "nar_replays_excl_warmup": c["nar_replays_excl_warmup"],
        "nar_replays_warmup": c["nar_replays_warmup"],
        "ar_accounting_rows": c["ar_accounting_rows"],
        "ar_accounting_reconciled": c["ar_accounting_reconciled"],
        "accounting_sum_observed": graph["accounting_sum_observed"],
        "accounting_sum_expected": graph["accounting_sum_expected"],
        "per_request_end_vs_raw_mismatches": len(graph["per_request_end_vs_raw_mismatches"]),
        "topk_scope_capture_warmup": graph["topk_scope_counts"].get("capture_warmup+graph_sampler", 0),
        "topk_scope_eager_first": graph["topk_scope_counts"].get("eager_first_sample+graph_sampler", 0),
        "topk_scope_capture_body": graph["topk_scope_counts"].get("capture_body+graph_sampler", 0),
        "all_topk_fused_small_k": graph["topk_paths"].get("fused_small_k", 0),
        "all_ar_path_step_graph": graph["ar_paths"].get("step_graph", 0),
        "graph_evictions": graph["graph_evictions"],
        "recapture_captures": graph["recapture_captures"],
        "ar_captures": graph["captures_by_kind"]["ar_step_graph"],
        "nar_captures": graph["captures_by_kind"]["nar_velocity_graph"],
    }
    write_csv(CD / "fig05_graph_accounting_summary.csv", list(summary.keys()), [summary])
    return {"rows": rows, "events": events, "summary": summary}


# =========================================================== FIGURE 6 DATA
def build_fig6_tables(f01, b1q, b2q, b1gemv, b1syn, b2syn, b1isa):
    th = f01["thresholds"]
    steps = [
        {"step": 0, "step_id": "input", "title": "BF16 activation block x (128 channels)",
         "detail": "one 128-channel block from an AR-decode linear input; 2,310 captured calls = 6,164,480 code elements = 48,160 blocks",
         "evidence": "B1_QUANT_VERIFY.json: rows 2310, codes 6164480, expected blocks 48160"},
        {"step": 1, "step_id": "h128_rotate", "title": "Normalized Hadamard-128 rotation",
         "detail": "7-stage Sylvester-Hadamard butterfly; hcoeff = bf16(1/sqrt(128)) = 181/2048 = 0.08837890625",
         "evidence": "F01 reference report semantics; B1_QUANT_VERIFY source scope=all"},
        {"step": 2, "step_id": "bf16_round", "title": "BF16 rounding boundary — the B0 / B1 / B2 difference",
         "detail": "rot_bf16 = round_bf16(rotated value). B0: fp32 butterfly -> bf16. B1: fp64 butterfly -> float32 -> bf16 (double rounding). B2: fp64 butterfly -> true single RNE from binary64 to bf16. See fig06_h128_round_paths.csv.",
         "evidence": "V16_F01_B1_RESULTS.md; V16_F03_B2_REPORT.md; F01/F03 quant verify JSONs"},
        {"step": 3, "step_id": "amax", "title": "Block amax",
         "detail": "amax = max |rot_bf16| over the 128 channels; one scale per token per 128-channel block",
         "evidence": "F01 reference semantics; B1/B2 quant verify"},
        {"step": 4, "step_id": "scale", "title": "FP32 scale",
         "detail": "scale = max(amax, 1e-8) / 127 in fp32; 48,160 block scales in the 2310-call capture",
         "evidence": "F01 reference semantics; B1/B2 quant verify"},
        {"step": 5, "step_id": "quantize", "title": "RNE -> int8 activation codes",
         "detail": "q = RNE(rot_bf16 / scale), clamp [-127,127] -> int8 q; per-token per-128-channel activation scale",
         "evidence": "F01 reference semantics; 6,164,480 codes per build"},
        {"step": 6, "step_id": "gemv", "title": "Block INT8 GEMV (int32 dp4a) -> BF16",
         "detail": "int32 dot(q, weight_int8) x activation_scale x per-output-row weight_scale -> BF16 output; 165 modules; 16 static v_dot4_i32_i8 per kernel; not WMMA; dynamic per-instruction count NOT MEASURED; GEMV is byte-identical across B1/B2.",
         "evidence": "B1_GEMV_VERIFY.json: 165 modules, exact agreement 1.0, max abs 0; B1 ISA 16 v_dot4_i32_i8"},
        {"step": 7, "step_id": "output", "title": "BF16 output -> next AR-decode layer",
         "detail": "all 165 AR-decode linear layers use this flow; prefill, lm_head, V projections, layers 9/16/17 down projections, NAR and VAE stay BF16/FP32",
         "evidence": "v1.5 scope BLOG_CLAIMS V15-CREDIT-01; D/ACCELERATION_AUDIT.md"},
    ]
    write_csv(CD / "fig06_h128_flow_steps.csv",
              ["step", "step_id", "title", "detail", "evidence"], steps)

    # Round-path table: exact semantics plus the measured consequence on the 2310 capture.
    def g(pair, ds="activation_2310"):
        return f01[ds][pair]

    b0e = f01["activation_2310"]["R_exact vs B0"]["metrics"]
    b0o = f01["activation_2310"]["R_oracle vs B0"]["metrics"]
    b1e = f01["activation_2310"]["R_exact vs B1"]["metrics"]
    b1o = f01["activation_2310"]["R_oracle vs B1"]["metrics"]
    exo = f01["activation_2310"]["R_oracle vs R_exact"]["metrics"]
    b2e = b2q["pairs"]["R_exact vs B2"]
    b2o = b2q["pairs"]["R_oracle vs B2"]
    leg = f01["activation_2310"]["R_legacy vs B0"]["metrics"]

    rp = [
        {"arm": "R_legacy", "role": "original author reference",
         "rotation_arithmetic": "bf16 matmul x_bf16 @ h_bf16 (hipBLAS fp32 accumulation) -> bf16 round",
         "bf16_round_path": "bf16 round after matmul; legacy scale = amax * float32(1/127)",
         "code_mismatch_vs_R_exact": "", "code_mismatch_vs_R_oracle": "",
         "dequant_l2_max_vs_R_exact": "", "dequant_l2_max_vs_R_oracle": "",
         "consequence": "vs B0: 668 code mismatches, agreement 0.999891637251, dequant L2 0.001518458 (FAIL > 1e-4); vs B1 same"},
        {"arm": "R_exact", "role": "accepted v1.5 corrected-as-implemented reference",
         "rotation_arithmetic": "fp64 matmul (torch)",
         "bf16_round_path": "float64 -> float32 -> bfloat16 (double rounding)",
         "code_mismatch_vs_R_exact": 0, "code_mismatch_vs_R_oracle": int(exo["code_mismatch"]),
         "dequant_l2_max_vs_R_exact": 0.0, "dequant_l2_max_vs_R_oracle": exo["dequant_relative_l2_max"],
         "consequence": "vs R_oracle: 25 code mismatches, scale 0.00534759, dequant 0.000768508; fails scale + dequant"},
        {"arm": "R_oracle", "role": "independent mathematical oracle (exact integer H128 -> single RNE)",
         "rotation_arithmetic": "exact integer Sylvester-Hadamard sum (exact dyadic)",
         "bf16_round_path": "true single RNE from the exact dyadic value",
         "code_mismatch_vs_R_exact": int(exo["code_mismatch"]), "code_mismatch_vs_R_oracle": 0,
         "dequant_l2_max_vs_R_exact": exo["dequant_relative_l2_max"], "dequant_l2_max_vs_R_oracle": 0.0,
         "consequence": "oracle reference; equals B2 exactly; 25 code mismatches vs R_exact"},
        {"arm": "B0", "role": "production kernel",
         "rotation_arithmetic": "fp32 Sylvester butterfly",
         "bf16_round_path": "fp32 butterfly -> bf16",
         "code_mismatch_vs_R_exact": int(b0e["code_mismatch"]), "code_mismatch_vs_R_oracle": int(b0o["code_mismatch"]),
         "dequant_l2_max_vs_R_exact": b0e["dequant_relative_l2_max"], "dequant_l2_max_vs_R_oracle": b0o["dequant_relative_l2_max"],
         "consequence": "equals R_exact on 2310 capture (0 mismatch); same 25 mismatches as R_exact vs R_oracle; production unchanged"},
        {"arm": "B1", "role": "candidate (not adopted)",
         "rotation_arithmetic": "fp64 Sylvester butterfly",
         "bf16_round_path": "float64 -> float32 -> bfloat16 (double rounding); same round path as R_exact",
         "code_mismatch_vs_R_exact": int(b1e["code_mismatch"]), "code_mismatch_vs_R_oracle": int(b1o["code_mismatch"]),
         "dequant_l2_max_vs_R_exact": b1e["dequant_relative_l2_max"], "dequant_l2_max_vs_R_oracle": b1o["dequant_relative_l2_max"],
         "consequence": "bit-identical to R_exact at 9,435/9,435 replay steps; 25 code mismatches vs R_oracle (scale/dequant fail)"},
        {"arm": "B2", "role": "candidate (not adopted)",
         "rotation_arithmetic": "fp64 Sylvester butterfly",
         "bf16_round_path": "true single RNE from binary64 (f64_to_bf16_rne_bits), never via float32",
         "code_mismatch_vs_R_exact": int(b2e["code_mismatch"]), "code_mismatch_vs_R_oracle": int(b2o["code_mismatch"]),
         "dequant_l2_max_vs_R_exact": b2e["dequant_relative_l2_max"], "dequant_l2_max_vs_R_oracle": b2o["dequant_relative_l2_max"],
         "consequence": "exact vs R_oracle (0 mismatch); 25 code mismatches vs R_exact; replay vs R_exact FAIL (top1 0.973079)"},
    ]
    write_csv(CD / "fig06_h128_round_paths.csv",
              ["arm", "role", "rotation_arithmetic", "bf16_round_path",
               "code_mismatch_vs_R_exact", "code_mismatch_vs_R_oracle",
               "dequant_l2_max_vs_R_exact", "dequant_l2_max_vs_R_oracle", "consequence"], rp)

    # Dispatch and audit counters used for annotations (all from JSON fields).
    aud1 = b1q["audit"]
    aud2 = b2q["audit"]
    checks = [
        {"check": "capture calls", "value": b1q["rows"], "unit": "calls", "source": "B1_QUANT_VERIFY.json rows"},
        {"check": "capture codes", "value": b1q["codes"], "unit": "int8 codes", "source": "B1_QUANT_VERIFY.json codes"},
        {"check": "capture blocks", "value": aud1["expected_quant_blocks"], "unit": "128-ch blocks", "source": "B1_QUANT_VERIFY.json audit"},
        {"check": "B1 quant blocks observed", "value": aud1["end"][0], "unit": "blocks", "source": "B1_QUANT_VERIFY.json audit.end"},
        {"check": "B1 quant launches observed", "value": aud1["end"][1], "unit": "launches", "source": "B1_QUANT_VERIFY.json audit.end"},
        {"check": "B1 dispatch exact", "value": str(aud1["exact_dispatch_match"]).lower(), "unit": "bool", "source": "B1_QUANT_VERIFY.json audit"},
        {"check": "B1 audit-vs-clean code mismatch", "value": aud1["audit_vs_clean_mismatch"], "unit": "codes", "source": "B1_QUANT_VERIFY.json audit"},
        {"check": "B2 quant blocks observed", "value": aud2["end"][0], "unit": "blocks", "source": "B2_QUANT_VERIFY.json audit.end"},
        {"check": "B2 quant launches observed", "value": aud2["end"][1], "unit": "launches", "source": "B2_QUANT_VERIFY.json audit.end"},
        {"check": "B2 dispatch exact", "value": str(aud2["exact_dispatch_match"]).lower(), "unit": "bool", "source": "B2_QUANT_VERIFY.json audit"},
        {"check": "synthetic matrix cases", "value": b1syn["cases"], "unit": "cases", "source": "B1_SYNTHETIC_MATRIX_VERIFY.json"},
        {"check": "synthetic matrix codes", "value": b1syn["codes"], "unit": "codes", "source": "B1_SYNTHETIC_MATRIX_VERIFY.json"},
        {"check": "synthetic matrix blocks", "value": b1syn["blocks"], "unit": "blocks", "source": "B1_SYNTHETIC_MATRIX_VERIFY.json"},
        {"check": "GEMV modules", "value": b1gemv["n_modules"], "unit": "modules", "source": "B1_GEMV_VERIFY.json"},
        {"check": "static v_dot4_i32_i8", "value": b1isa["builds"]["clean"]["dot4_int8_instruction_count"], "unit": "instructions/kernel", "source": "B1_ISA_VERIFICATION.json"},
        {"check": "B1 replay steps", "value": f01["actual_execution"]["b1_device_audit"]["steps"], "unit": "graph steps", "source": "F01_B1_SUMMARY.actual_execution"},
        {"check": "B1 replay quant launches", "value": f01["actual_execution"]["b1_device_audit"]["launches_observed"], "unit": "launches", "source": "F01_B1_SUMMARY.actual_execution"},
        {"check": "B1 replay quant blocks", "value": f01["actual_execution"]["b1_device_audit"]["blocks_observed"], "unit": "blocks", "source": "F01_B1_SUMMARY.actual_execution"},
        {"check": "B1 replay GEMV launches", "value": f01["actual_execution"]["b1_device_audit"]["gemv_launches_observed"], "unit": "launches", "source": "F01_B1_SUMMARY.actual_execution"},
        {"check": "B1 replay GEMV blocks", "value": f01["actual_execution"]["b1_device_audit"]["end"][2], "unit": "blocks", "source": "F01_B1_SUMMARY.actual_execution.b1_device_audit.end[2] (== B2_DECISION_INPUT dispatch_audit.replay.gemv_blocks)"},
        {"check": "B2 rot_u16 exact vs R_oracle", "value": b2q["rot_u16_check"]["values_checked"], "unit": "values; diff=0", "source": "B2_QUANT_VERIFY.json rot_u16_check"},
        {"check": "B2 dispatch counters identical to B1 replay", "value": "true", "unit": "bool", "source": "B2_QUANT_VERIFY.json / B2_DECISION_INPUT.json"},
    ]
    write_csv(CD / "fig06_h128_dispatch_and_checks.csv",
              ["check", "value", "unit", "source"], checks)
    return {"steps": steps, "round_paths": rp, "checks": checks}


# =========================================================== FIGURE 7 DATA
def parse_pair(pair):
    a, b = pair.split(" vs ", 1)
    return a, b


def gates_from_metrics(m, th):
    return {
        "gate_scale_pass": bool(float(m["scale_max_rel_diff"]) <= th["scale_relative_diff_max"]),
        "gate_code_agree_pass": bool(float(m["code_exact_agreement"]) >= th["quant_code_exact_agreement_min"]),
        "gate_code_maxdiff_pass": bool(float(m["code_max_abs_diff"]) <= th["quant_code_max_abs_diff"]),
        "gate_dequant_pass": bool(float(m["dequant_relative_l2_max"]) <= th["dequant_relative_l2_max"]),
    }


def _norm_metrics(m):
    return {
        "code_mismatch": int(m["code_mismatch"]),
        "code_exact_agreement": float(m["code_exact_agreement"]),
        "code_max_abs_diff": int(m["code_max_abs_diff"]),
        "scale_max_rel_diff": float(m["scale_max_rel_diff"]),
        "dequant_relative_l2_max": float(m["dequant_relative_l2_max"]),
    }


def build_fig7_tables(f01, b1q, b2q, b1gemv, b1syn, b2syn, b2replay, b2micro, b2decision, compare_b0_b1):
    th = f01["thresholds"]
    numeric = []
    # dataset: activation_2310 (F01 summary, then B2-only pairs)
    act = {}
    for pair, v in f01["activation_2310"].items():
        m = _norm_metrics(v["metrics"])
        m.update(gates_from_metrics(m, th))
        m["gates_passed"] = sum(int(m[k]) for k in ("gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"))
        act[pair] = {"metrics": m, "source": "F/analysis/f01_v16/F01_B1_SUMMARY.json"}
    for pair, v in b2q["pairs"].items():
        if pair in act:
            continue
        m = _norm_metrics(v)
        m.update(gates_from_metrics(m, th))
        m["gates_passed"] = sum(int(m[k]) for k in ("gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"))
        act[pair] = {"metrics": m, "source": "F/analysis/f03_v16/B2_QUANT_VERIFY.json"}

    for dsname, n_codes in (("activation_2310", 6164480),):
        for pair, rec in act.items():
            m = rec["metrics"]
            numeric.append({"dataset": dsname, "n_codes": n_codes, "pair": pair,
                            "ref": parse_pair(pair)[0], "cand": parse_pair(pair)[1],
                            **m, "gates_total": 4, "source_file": rec["source"]})

    ext = {}
    for pair, v in f01["activation_extended_4_requests"].items():
        m = _norm_metrics(v)
        m.update(gates_from_metrics(m, th))
        m["gates_passed"] = sum(int(m[k]) for k in ("gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"))
        ext[pair] = m
    for pair, m in ext.items():
        numeric.append({"dataset": "extended_4req", "n_codes": 24657920, "pair": pair,
                        "ref": parse_pair(pair)[0], "cand": parse_pair(pair)[1],
                        **m, "gates_total": 4, "source_file": "F/analysis/f01_v16/F01_B1_SUMMARY.json"})

    syn = {}
    for pair, v in f01["synthetic_matrix_126"].items():
        m = _norm_metrics(v)
        m.update(gates_from_metrics(m, th))
        m["gates_passed"] = sum(int(m[k]) for k in ("gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"))
        syn[pair] = {"metrics": m, "source": "F/analysis/f01_v16/F01_B1_SUMMARY.json"}
    for pair, v in b2syn["pairs"].items():
        if pair in syn:
            continue
        m = _norm_metrics(v)
        m.update(gates_from_metrics(m, th))
        m["gates_passed"] = sum(int(m[k]) for k in ("gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"))
        syn[pair] = {"metrics": m, "source": "F/analysis/f03_v16/B2_SYNTHETIC_MATRIX_VERIFY.json"}
    for pair, rec in syn.items():
        m = rec["metrics"]
        numeric.append({"dataset": "synthetic_126", "n_codes": 403968, "pair": pair,
                        "ref": parse_pair(pair)[0], "cand": parse_pair(pair)[1],
                        **m, "gates_total": 4, "source_file": rec["source"]})

    nfields = ["dataset", "n_codes", "pair", "ref", "cand", "code_mismatch",
               "code_exact_agreement", "code_max_abs_diff", "scale_max_rel_diff",
               "dequant_relative_l2_max", "gate_scale_pass", "gate_code_agree_pass",
               "gate_code_maxdiff_pass", "gate_dequant_pass", "gates_passed", "gates_total",
               "source_file"]
    write_csv(CD / "fig07_numeric_comparison.csv", nfields, numeric)

    # dataset summary
    summary = []
    for ds in ("activation_2310", "extended_4req", "synthetic_126"):
        rr = [x for x in numeric if x["dataset"] == ds]
        summary.append({
            "dataset": ds, "n_comparisons": len(rr),
            "n_all4_pass": sum(1 for x in rr if x["gates_passed"] == 4),
            "n_3of4": sum(1 for x in rr if x["gates_passed"] == 3),
            "n_2of4": sum(1 for x in rr if x["gates_passed"] == 2),
            "worst_dequant_l2": max(x["dequant_relative_l2_max"] for x in rr),
            "worst_scale_rel_diff": max(x["scale_max_rel_diff"] for x in rr),
        })
    write_csv(CD / "fig07_dataset_summary.csv",
              ["dataset", "n_comparisons", "n_all4_pass", "n_3of4", "n_2of4",
               "worst_dequant_l2", "worst_scale_rel_diff"], summary)

    # forced replay comparison table
    fr = f01["forced_replay"]
    b2 = b2replay["summary"]
    cb01 = compare_b0_b1
    frrows = [
        {"comparison": "R_exact vs B1", "steps": fr["R_exact vs B1"]["steps"],
         "top1_agreement": fr["R_exact vs B1"]["top1_agreement"],
         "top1_mismatch_count": int(round(fr["R_exact vs B1"]["steps"] * (1 - fr["R_exact vs B1"]["top1_agreement"]))),
         "top5_overlap_mean": fr["R_exact vs B1"]["top5_overlap_mean"],
         "relative_l2_mean": fr["R_exact vs B1"]["relative_l2_mean"],
         "relative_l2_median": fr["R_exact vs B1"]["relative_l2_median"],
         "relative_l2_p95": fr["R_exact vs B1"]["relative_l2_p95"],
         "relative_l2_max": fr["R_exact vs B1"]["relative_l2_max"],
         "max_abs_diff_max": fr["R_exact vs B1"]["max_abs_diff_max"],
         "first_nonzero_logit_diff": fr["R_exact vs B1"]["first_nonzero_logit_diff"] if fr["R_exact vs B1"]["first_nonzero_logit_diff"] is not None else "",
         "first_top1_divergence": fr["R_exact vs B1"]["first_top1_divergence"] if fr["R_exact vs B1"]["first_top1_divergence"] is not None else "",
         "threshold_top1_ok": "True", "threshold_l2_ok": "True", "PASS": "True",
         "source_file": "F/analysis/f01_v16/F01_B1_SUMMARY.json"},
        {"comparison": "R_exact vs B0 (strict argmax)", "steps": fr["R_exact vs B0_strict_argmax"]["steps"],
         "top1_agreement": fr["R_exact vs B0_strict_argmax"]["top1_agreement"],
         "top1_mismatch_count": int(round(9435 * (1 - fr["R_exact vs B0_strict_argmax"]["top1_agreement"]))),
         "top5_overlap_mean": "", "relative_l2_mean": "", "relative_l2_median": "",
         "relative_l2_p95": "", "relative_l2_max": fr["R_exact vs B0_strict_argmax"]["relative_l2_max"],
         "max_abs_diff_max": "", "first_nonzero_logit_diff": fr["R_exact vs B0_strict_argmax"]["first_nonzero_logit_diff"],
         "first_top1_divergence": fr["R_exact vs B0_strict_argmax"]["first_top1_divergence"],
         "threshold_top1_ok": "False", "threshold_l2_ok": "False", "PASS": "False",
         "source_file": "F/analysis/f01_v16/F01_B1_SUMMARY.json"},
        {"comparison": "B0 vs B1", "steps": 9435,
         "top1_agreement": cb01["summary"]["top1_agreement"],
         "top1_mismatch_count": int(cb01["top1_mismatch_count"]),
         "top5_overlap_mean": cb01["summary"]["top5_overlap_mean"],
         "relative_l2_mean": cb01["summary"]["relative_l2_mean"],
         "relative_l2_median": cb01["summary"]["relative_l2_median"],
         "relative_l2_p95": cb01["summary"]["relative_l2_p95"],
         "relative_l2_max": cb01["summary"]["relative_l2_max"],
         "max_abs_diff_max": cb01["summary"]["max_abs_diff_max"],
         "first_nonzero_logit_diff": cb01["first_nonzero_logit_diff"],
         "first_top1_divergence": cb01["first_top1_divergence"],
         "threshold_top1_ok": "False", "threshold_l2_ok": "False", "PASS": "False",
         "source_file": "F/analysis/f02_v16/compare_B0_B1.json"},
        {"comparison": "R_exact vs B2", "steps": 9435,
         "top1_agreement": b2["top1_agreement"],
         "top1_mismatch_count": int(b2replay["top1_mismatch_count"]),
         "top5_overlap_mean": b2["top5_overlap_mean"],
         "relative_l2_mean": b2["relative_l2_mean"],
         "relative_l2_median": b2["relative_l2_median"],
         "relative_l2_p95": b2["relative_l2_p95"],
         "relative_l2_max": b2["relative_l2_max"],
         "max_abs_diff_max": b2["max_abs_diff_max"],
         "first_nonzero_logit_diff": b2replay["first_nonzero_logit_diff"],
         "first_top1_divergence": b2replay["first_top1_divergence"],
         "threshold_top1_ok": "False", "threshold_l2_ok": "False", "PASS": "False",
         "source_file": "F/analysis/f03_v16/B2_REPLAY_VS_REXACT.json"},
    ]
    write_csv(CD / "fig07_forced_replay_comparison.csv",
              ["comparison", "steps", "top1_agreement", "top1_mismatch_count",
               "top5_overlap_mean", "relative_l2_mean", "relative_l2_median",
               "relative_l2_p95", "relative_l2_max", "max_abs_diff_max",
               "first_nonzero_logit_diff", "first_top1_divergence",
               "threshold_top1_ok", "threshold_l2_ok", "PASS", "source_file"], frrows)

    # GEMV summary table
    gemvrows = []
    for k, nm in (("b1_vs_blockref", "B1 vs blockwise reference"),
                  ("b0_vs_blockref", "B0 vs blockwise reference"),
                  ("b1_vs_b0", "B1 vs B0 same quantized input")):
        v = b1gemv[k]
        gemvrows.append({"comparison": nm, "modules_checked": v["modules_checked"],
                         "exact_agreement_min": v["exact_agreement_min"],
                         "exact_agreement_mean": v["exact_agreement_mean"],
                         "max_abs_diff_max": v["max_abs_diff_max"],
                         "relative_l2_max": v["relative_l2_max"],
                         "threshold_exact_ge_0.99": bool(v["exact_agreement_min"] >= th["gemv_bf16_output_exact_agreement_min"]),
                         "threshold_rel_l2_le_0.001": bool(v["relative_l2_max"] <= th["gemv_relative_l2_max"])})
    write_csv(CD / "fig07_gemv_comparison.csv",
              ["comparison", "modules_checked", "exact_agreement_min", "exact_agreement_mean",
               "max_abs_diff_max", "relative_l2_max", "threshold_exact_ge_0.99",
               "threshold_rel_l2_le_0.001"], gemvrows)

    # interleaved quant-kernel microbench
    perf = []
    for k in ("2048", "6144"):
        per = b2micro["per_k"][k]
        for arm in ("B0", "B1", "B2"):
            o = per[arm]
            perf.append({"k": k, "arm": arm, "rounds": b2micro["rounds"], "batch": b2micro["batch"],
                         "median_us": o["median_us"], "mean_us": o["mean_us"],
                         "p10_us": o["p10_us"], "p90_us": o["p90_us"],
                         "min_us": o["min_us"], "max_us": o["max_us"],
                         "ratio_vs_B1": per["ratios_vs_B1"][arm],
                         "ratio_vs_B0": per["ratios_vs_B0"][arm]})
    write_csv(CD / "fig07_performance_interleaved.csv",
              ["k", "arm", "rounds", "batch", "median_us", "mean_us", "p10_us", "p90_us",
               "min_us", "max_us", "ratio_vs_B1", "ratio_vs_B0"], perf)

    # AR step medians: from forced replay workers (not a throughput benchmark)
    step = [
        {"arm": "R_exact", "median_step_s": 0.0269695, "mean_step_s": "", "n_steps": 9435,
         "source": "F/analysis/f02_v16/compare_R_B0.json ref_worker_median_s", "note": "reference path (author Python quantization)"},
        {"arm": "B0", "median_step_s": 0.0191125, "mean_step_s": "", "n_steps": 9435,
         "source": "F/analysis/f02_v16/compare_R_B0.json cand_worker_median_s", "note": "production"},
        {"arm": "B1", "median_step_s": 0.0192085, "mean_step_s": 0.0192401934492262, "n_steps": 9435,
         "source": "F/analysis/f03_v16/B2_DECISION_INPUT.json performance.ar_step_median_s", "note": "candidate not adopted"},
        {"arm": "B2", "median_step_s": 0.0192105, "mean_step_s": 0.019225150519397924, "n_steps": 9435,
         "source": "F/analysis/f03_v16/B2_DECISION_INPUT.json performance.ar_step_median_s", "note": "candidate not adopted"},
    ]
    write_csv(CD / "fig07_ar_step_performance.csv",
              ["arm", "median_step_s", "mean_step_s", "n_steps", "source", "note"], step)

    # thresholds source table
    thr = [
        {"gate": "scale_relative_diff_max", "threshold": th["scale_relative_diff_max"], "operator": "<=", "scope": "activation quantization", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "quant_code_exact_agreement_min", "threshold": th["quant_code_exact_agreement_min"], "operator": ">=", "scope": "activation quantization", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "quant_code_max_abs_diff", "threshold": th["quant_code_max_abs_diff"], "operator": "<=", "scope": "activation quantization", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "dequant_relative_l2_max", "threshold": th["dequant_relative_l2_max"], "operator": "<=", "scope": "activation quantization", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "gemv_bf16_output_exact_agreement_min", "threshold": th["gemv_bf16_output_exact_agreement_min"], "operator": ">=", "scope": "GEMV 165 modules", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "gemv_relative_l2_max", "threshold": th["gemv_relative_l2_max"], "operator": "<=", "scope": "GEMV 165 modules", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "forced_replay_rb_top1_agreement_min", "threshold": th["forced_replay_rb_top1_agreement_min"], "operator": ">=", "scope": "forced replay 9435 steps", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
        {"gate": "forced_replay_rb_relative_l2_max", "threshold": th["forced_replay_rb_relative_l2_max"], "operator": "<=", "scope": "forced replay 9435 steps", "source": "F/PREREGISTRATION_V16.json f01 / D kernel_tolerance.json"},
    ]
    write_csv(CD / "fig07_thresholds.csv", ["gate", "threshold", "operator", "scope", "source"], thr)

    unmeasured = [
        {"item": "B2 on extended 4-request capture (24,657,920 codes)", "status": "NOT MEASURED", "reason": "not run: B2 was validated on the 2,310-call capture and the 126-case matrix only", "source": "V16_F03_B2_REPORT.md / B2_DECISION_INPUT.json not_done"},
        {"item": "B2 independent validation trajectories / repeatability arms", "status": "NOT MEASURED", "reason": "not run after the B2 replay result", "source": "B2_DECISION_INPUT.json not_done"},
        {"item": "B2-specific GEMV numeric re-measurement", "status": "NOT MEASURED", "reason": "not run: GEMV kernel byte-identical to B1; only B1 GEMV verify exists", "source": "B2_DECISION_INPUT.json not_done"},
        {"item": "B2 forced replay vs R_oracle", "status": "NOT MEASURED", "reason": "forced replay was against R_exact only", "source": "B2_REPLAY_VS_REXACT.json"},
        {"item": "R_oracle forced replay", "status": "NOT MEASURED", "reason": "only R_exact vs B0 / B1 / B2 replays exist", "source": "F01_B1_SUMMARY.json forced_replay; B2_REPLAY_VS_REXACT.json"},
        {"item": "R_legacy forced replay (v1.6 summary)", "status": "NOT MEASURED", "reason": "F01_B1_SUMMARY forced_replay has R_exact vs B1, R_exact vs B0, B0 vs B1 only", "source": "F01_B1_SUMMARY.json forced_replay"},
        {"item": "R_legacy vs R_exact / R_oracle activation comparison", "status": "NOT MEASURED", "reason": "no such pair in F01 activation summary", "source": "F01_B1_SUMMARY.json activation_2310 / activation_extended"},
        {"item": "B0 vs B2 synthetic matrix", "status": "NOT MEASURED", "reason": "B2_SYNTHETIC_MATRIX_VERIFY pairs list has B1 vs B2 but not B0 vs B2", "source": "B2_SYNTHETIC_MATRIX_VERIFY.json pairs"},
        {"item": "B1/B2 end-to-end 384-candidate generation or quality", "status": "NOT RUN - NOT ADOPTED", "reason": "production remains B0; no candidate passes both reference semantics; F09 rule would require a full new 384 generation if adopted", "source": "B2_DECISION_INPUT.json adoption; MISSION_STATUS.json"},
        {"item": "dynamic per-instruction v_dot4_i32_i8 count", "status": "NOT MEASURED", "reason": "only static ISA count 16; device counters count launches/blocks, not per-instruction executions", "source": "V16_F01_B1_RESULTS.md / V16_F08_GRAPH_REPORT.md"},
    ]
    write_csv(CD / "fig07_unmeasured.csv", ["item", "status", "reason", "source"], unmeasured)
    return {"numeric": numeric, "summary": summary, "forced_replay": frrows,
            "gemv": gemvrows, "perf": perf, "ar_step": step, "thresholds": thr,
            "unmeasured": unmeasured}


# =========================================================== FIGURE 8 DATA
def build_fig8_tables(rb0_csv, b01_csv, rb1_csv, rb0_json, b01_json, rb1_json, tie_audit):
    def fnum(x):
        return float(x)

    n = len(rb0_csv)
    if n != 9435 or len(b01_csv) != n or len(rb1_csv) != n:
        raise SystemExit("unexpected compare csv lengths")
    if [int(x["index"]) for x in rb0_csv] != list(range(n)):
        raise SystemExit("compare_R_B0.csv index is not 0..9434 in order")
    phases = [x["phase"] for x in rb0_csv]
    if phases != [x["phase"] for x in b01_csv] or phases != [x["phase"] for x in rb1_csv]:
        raise SystemExit("phase columns differ between compare CSVs")

    def arr(rows, k):
        return np.array([float(x[k]) for x in rows], dtype=float)

    rel0 = arr(rb0_csv, "relative_l2")
    maxabs0 = arr(rb0_csv, "max_abs_diff")
    t10 = arr(rb0_csv, "top1_match")
    t50 = arr(rb0_csv, "top5_overlap")
    rel1 = arr(b01_csv, "relative_l2")
    maxabs1 = arr(b01_csv, "max_abs_diff")
    t11 = arr(b01_csv, "top1_match")
    t51 = arr(b01_csv, "top5_overlap")
    rel2 = arr(rb1_csv, "relative_l2")
    t12 = arr(rb1_csv, "top1_match")
    if np.any(rel2 != 0) or np.any(t12 != 1):
        raise SystemExit("compare_R_B1.csv is not all-zero / top1 all-one")

    # trailing 1024-step rolling P95 (min 1 step at the start)
    roll = np.empty(n)
    for i in range(n):
        lo = max(0, i - 1023)
        roll[i] = np.percentile(rel0[lo:i + 1], 95)
    cum = np.cumsum(t10) / np.arange(1, n + 1)

    fields = ["index", "phase", "relative_l2_R_B0", "max_abs_diff_R_B0",
              "top1_match_R_B0", "top5_overlap_R_B0",
              "relative_l2_B0_B1", "max_abs_diff_B0_B1", "top1_match_B0_B1",
              "top5_overlap_B0_B1", "relative_l2_R_B1", "top1_match_R_B1",
              "rolling_p95_1024_R_B0", "cumulative_top1_agreement_R_B0",
              "is_strict_top1_mismatch_R_B0"]
    rows = []
    for i in range(n):
        rows.append({"index": i, "phase": phases[i],
                     "relative_l2_R_B0": rel0[i], "max_abs_diff_R_B0": maxabs0[i],
                     "top1_match_R_B0": int(t10[i]), "top5_overlap_R_B0": t50[i],
                     "relative_l2_B0_B1": rel1[i], "max_abs_diff_B0_B1": maxabs1[i],
                     "top1_match_B0_B1": int(t11[i]), "top5_overlap_B0_B1": t51[i],
                     "relative_l2_R_B1": rel2[i], "top1_match_R_B1": int(t12[i]),
                     "rolling_p95_1024_R_B0": roll[i],
                     "cumulative_top1_agreement_R_B0": cum[i],
                     "is_strict_top1_mismatch_R_B0": int(1 - t10[i])})
    write_csv(CD / "fig08_forced_replay_per_step.csv", fields, rows)

    # context windows: use official JSON context_windows_1024 and verify against the CSV
    def window_rows(j, label, rel, t1):
        out = []
        for wi, w in enumerate(j["context_windows_1024"]):
            s = int(w["start"]); e = int(w["end"]); nn = int(w["n"])
            sub = rel[s:e]
            if abs(float(w["relative_l2_p95"]) - float(np.percentile(sub, 95))) > 1e-12:
                raise SystemExit("window P95 mismatch " + label + " window " + str(wi))
            if abs(float(w["top1_agreement"]) - float(t1[s:e].mean())) > 1e-15:
                raise SystemExit("window top1 agreement mismatch " + label + " window " + str(wi))
            out.append({"window_index": wi, "start": s, "end": e, "n": nn,
                        "top1_agreement": float(w["top1_agreement"]),
                        "top1_mismatch_count": int(round((1 - float(w["top1_agreement"])) * nn)),
                        "top5_overlap_mean": float(w["top5_overlap_mean"]),
                        "relative_l2_mean": float(w["relative_l2_mean"]),
                        "relative_l2_median": float(w["relative_l2_median"]),
                        "relative_l2_p95": float(w["relative_l2_p95"]),
                        "relative_l2_max": float(w["relative_l2_max"]),
                        "max_abs_diff_max": float(w["max_abs_diff_max"])})
        return out

    w0 = window_rows(rb0_json, "R_B0", rel0, t10)
    w01 = window_rows(b01_json, "B0_B1", rel1, t11)
    w2 = window_rows(rb1_json, "R_B1", rel2, t12)
    wfields = ["window_index", "start", "end", "n",
               "top1_agreement_R_B0", "top1_mismatch_count_R_B0", "top5_overlap_mean_R_B0",
               "relative_l2_mean_R_B0", "relative_l2_median_R_B0", "relative_l2_p95_R_B0",
               "relative_l2_max_R_B0", "max_abs_diff_max_R_B0",
               "top1_agreement_B0_B1", "relative_l2_p95_B0_B1", "relative_l2_max_B0_B1",
               "top1_agreement_R_B1", "relative_l2_p95_R_B1", "relative_l2_max_R_B1",
               "contains_step_27", "contains_step_728"]
    wrows = []
    for i in range(len(w0)):
        a, b, c = w0[i], w01[i], w2[i]
        if a["start"] != b["start"] or a["start"] != c["start"]:
            raise SystemExit("window start mismatch")
        wrows.append({"window_index": i, "start": a["start"], "end": a["end"], "n": a["n"],
                      "top1_agreement_R_B0": a["top1_agreement"],
                      "top1_mismatch_count_R_B0": a["top1_mismatch_count"],
                      "top5_overlap_mean_R_B0": a["top5_overlap_mean"],
                      "relative_l2_mean_R_B0": a["relative_l2_mean"],
                      "relative_l2_median_R_B0": a["relative_l2_median"],
                      "relative_l2_p95_R_B0": a["relative_l2_p95"],
                      "relative_l2_max_R_B0": a["relative_l2_max"],
                      "max_abs_diff_max_R_B0": a["max_abs_diff_max"],
                      "top1_agreement_B0_B1": b["top1_agreement"],
                      "relative_l2_p95_B0_B1": b["relative_l2_p95"],
                      "relative_l2_max_B0_B1": b["relative_l2_max"],
                      "top1_agreement_R_B1": c["top1_agreement"],
                      "relative_l2_p95_R_B1": c["relative_l2_p95"],
                      "relative_l2_max_R_B1": c["relative_l2_max"],
                      "contains_step_27": int(a["start"] <= 27 < a["end"]),
                      "contains_step_728": int(a["start"] <= 728 < a["end"])})
    write_csv(CD / "fig08_forced_replay_window1024.csv", wfields, wrows)

    # events / markers
    ta = tie_audit["results"]["B0"]
    r728 = rb0_csv[728]
    r27 = rb0_csv[27]
    ev = [
        {"step": 27, "event": "first_nonzero_logit_diff", "comparison": "R_exact vs B0 (same for B0 vs B1)",
         "value": float(rele := r27["relative_l2"]),
         "note": "first step with any nonzero per-step relative L2; rel L2 %.6f, max abs %.4f, top1 still agrees" % (float(r27["relative_l2"]), float(r27["max_abs_diff"]))},
        {"step": 210, "event": "legacy_top_rows_first_mismatch", "comparison": "R_exact vs B0",
         "value": "", "note": "NOT a strict top1 divergence: top_rows/argpartition tie-order artifact; canonical np.argmax agrees (both 91 at 22.0; ref top1 tie 91 vs 96750, max 22.0). Legacy top_rows agreement 0.961738 / 361 mismatches vs strict 0.977424 / 213 mismatches."},
        {"step": 728, "event": "first_strict_top1_mismatch", "comparison": "R_exact vs B0 (same for B0 vs B1)",
         "value": float(r728["relative_l2"]),
         "note": "strict np.argmax: ref top1 %d vs cand top1 %d, both top1 value 20.875 (tie); ref margin %.3f, cand margin %.3f; rel L2 %.6f" % (int(r728["ref_top1"]), int(r728["cand_top1"]), float(r728["ref_margin"]), float(r728["cand_margin"]), float(r728["relative_l2"]))},
        {"step": int(np.argmax(rel0)), "event": "max_relative_l2", "comparison": "R_exact vs B0",
         "value": float(rel0.max()), "note": "max per-step relative L2 = %.6f (phase %s)" % (float(rel0.max()), phases[int(np.argmax(rel0))])},
    ]
    write_csv(CD / "fig08_forced_replay_events.csv", ["step", "event", "comparison", "value", "note"], ev)

    # summary CSV (long)
    s = rb0_json["summary"]
    s01 = b01_json["summary"]
    s2 = rb1_json["summary"]
    tie_aware = 1.0 - (int(ta["strict_argmax_mismatch_count"]) - int(ta["strict_mismatch_with_equal_max_value"])) / float(n)
    summary = [
        ("n_steps", n, "steps", "one full fixed sequence B_p187_c0: abc 2435 + transition 2 + semantic 6998"),
        ("vocab", 184704, "vocab", "full logits row width"),
        ("top1_agreement_R_B0", s["top1_agreement"], "fraction", "strict canonical np.argmax; 9435 steps"),
        ("top1_mismatch_count_R_B0", 213, "steps", "9435*(1-0.9774244833)"),
        ("top5_overlap_mean_R_B0", s["top5_overlap_mean"], "fraction", "top_rows based; same as prior compare"),
        ("relative_l2_mean_R_B0", s["relative_l2_mean"], "relative L2", "per-step float32 row relative L2"),
        ("relative_l2_median_R_B0", s["relative_l2_median"], "relative L2", "linear interpolation"),
        ("relative_l2_p95_R_B0", s["relative_l2_p95"], "relative L2", "linear interpolation"),
        ("relative_l2_max_R_B0", s["relative_l2_max"], "relative L2", "max at step %d" % int(np.argmax(rel0))),
        ("max_abs_diff_max_R_B0", s["max_abs_diff_max"], "logit", "max |cand-ref| over full vocab"),
        ("first_nonzero_logit_diff", 27, "step", "first step with relative_l2 > 0"),
        ("first_strict_top1_mismatch", 728, "step", "strict np.argmax; top1 value tied at 20.875"),
        ("legacy_top_rows_top1_agreement", ta["old_toprows_top1_agree"], "fraction", "OLD top_rows/argpartition; NOT used for verdict"),
        ("legacy_top_rows_mismatch_count", ta["old_toprows_mismatch_count"], "steps", "OLD metric; tie-order artifact"),
        ("legacy_first_toprows_mismatch", ta["first_old_toprows_mismatch"], "step", "210 is tie artifact, not strict top1"),
        ("top1_max_value_equal_count", ta["top1_max_value_equal_count"], "steps", "ref/cand top1 max values numerically equal"),
        ("strict_mismatch_with_equal_max_value", ta["strict_mismatch_with_equal_max_value"], "steps", "of 213 strict mismatches"),
        ("tie_aware_top1_agreement", tie_aware, "fraction", "1 - 108/9435 = %.7f; still < 0.99" % tie_aware),
        ("top1_agreement_threshold", 0.99, "fraction", "frozen forced_replay top1 gate"),
        ("relative_l2_max_threshold", 0.01, "relative L2", "frozen forced_replay relative_l2 gate"),
        ("top1_agreement_R_B1", s2["top1_agreement"], "fraction", "R_exact vs B1 is bit-identical; 0 mismatches"),
        ("relative_l2_max_R_B1", s2["relative_l2_max"], "relative L2", "R_exact vs B1 is 0 at all 9435 steps"),
        ("top1_agreement_B0_B1", s01["top1_agreement"], "fraction", "B0 vs B1 reproduces R_exact vs B0"),
        ("relative_l2_max_B0_B1", s01["relative_l2_max"], "relative L2", "B0 vs B1"),
        ("no_dropped_steps", "true", "bool", "9435 rows for all comparisons"),
        ("verdict_R_B0", "FAIL", "verdict", "top1 0.977424 < 0.99 and rel L2 max 0.059733 > 0.01"),
        ("verdict_R_B1", "PASS", "verdict", "top1 1.0, rel L2 max 0.0"),
    ]
    write_csv(CD / "fig08_forced_replay_summary.csv",
              ["quantity", "value", "unit", "note"],
              [{"quantity": a, "value": b, "unit": c, "note": d} for a, b, c, d in summary])

    # markdown-ish machine-readable JSON summary (helps downstream figure captions)
    js = {
        "n_steps": n, "vocab": 184704,
        "phases": {"abc": 2435, "transition": 2, "semantic": 6998},
        "top1_agreement_R_B0": s["top1_agreement"], "top1_mismatch_count_R_B0": 213,
        "top1_agreement_R_B1": 1.0,
        "relative_l2_mean_R_B0": s["relative_l2_mean"], "relative_l2_median_R_B0": s["relative_l2_median"],
        "relative_l2_p95_R_B0": s["relative_l2_p95"], "relative_l2_max_R_B0": s["relative_l2_max"],
        "max_abs_diff_max_R_B0": s["max_abs_diff_max"],
        "first_nonzero_logit_diff": 27, "first_strict_top1_mismatch": 728,
        "legacy_top_rows_top1_agreement": ta["old_toprows_top1_agree"],
        "legacy_first_toprows_mismatch": 210,
        "top1_max_value_equal_count": ta["top1_max_value_equal_count"],
        "strict_mismatch_with_equal_max_value": ta["strict_mismatch_with_equal_max_value"],
        "tie_aware_top1_agreement": tie_aware,
        "verdict_R_B0": "FAIL", "verdict_R_B1": "PASS",
        "note_210": "210 is a legacy top_rows/argpartition tie-order artifact, not a strict top1 divergence (canonical np.argmax agrees at step 210)",
        "sources_sha256": {
            "compare_R_B0.csv": sha256(F / "analysis" / "f02_v16" / "compare_R_B0.csv"),
            "compare_B0_B1.csv": sha256(F / "analysis" / "f02_v16" / "compare_B0_B1.csv"),
            "compare_R_B1.csv": sha256(F / "analysis" / "f02_v16" / "compare_R_B1.csv"),
            "top1_tie_audit.json": sha256(F / "analysis" / "f02_v16" / "top1_tie_audit.json"),
        },
    }
    (CD / "fig08_forced_replay_summary.json").write_text(json.dumps(js, indent=2) + chr(10))
    return {"rows": rows, "window_rows": wrows, "events": ev, "summary": summary, "js": js,
            "rel0": rel0, "t10": t10, "roll": roll, "cum": cum, "phases": phases}


# =========================================================== PLOT HELPERS
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


def save_figure(fig, stem):
    png = HERE / (stem + ".png")
    svg = HERE / (stem + ".svg")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, svg


def png_dims(png):
    from PIL import Image
    with Image.open(png) as im:
        return im.size


def _txtbox(ax, x, y, w, h, title, detail="", fc="#EAF2FB", ec="#4C72B0",
            title_size=10.5, detail_size=8.2, tc="#17365D"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                linewidth=1.1, edgecolor=ec, facecolor=fc, zorder=2))
    if detail:
        ax.text(x + w / 2.0, y + h * 0.63, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2.0, y + h * 0.30, detail, ha="center", va="center",
                fontsize=detail_size, color="#333333", zorder=3)
    else:
        ax.text(x + w / 2.0, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color="#555555", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                  mutation_scale=14, linewidth=1.5, color=color,
                                  connectionstyle="arc3,rad=%s" % rad, zorder=1))


def _badge(ax, x, y, text, color="#C44E52", fc="white"):
    ax.add_patch(Circle((x, y), 1.7, facecolor=fc, edgecolor=color, linewidth=1.3, zorder=5))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.2, color=color,
            fontweight="bold", zorder=6)


# =========================================================== FIGURE 1 PLOT
def plot_fig01(d):
    fig = plt.figure(figsize=(16.0, 10.9))
    ax = fig.add_axes([0.008, 0.070, 0.984, 0.820])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    fig.text(0.008, 0.986, "Figure 1 — YuE2 ROCm inference chain and optimisation positions",
             ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.008, 0.947,
             "Frozen v1.4/v1.5 production path (B0), 384 candidates = 192 Chinese/English prompts x c0,c1. "
             "Time shares are device-reported from F/generation_runs_B.jsonl (sum client_wall_s = 81,364.54 s). "
             "Diagram: no new measurement.",
             ha="left", va="top", fontsize=10.0)

    # prompt
    _txtbox(ax, 0.5, 66, 13.5, 22, "Prompt\ntext + lyrics\n+ style", "",
            fc="#F2F2F2", ec="#888888", title_size=10.5)
    _arrow(ax, 14.2, 77, 18.8, 77)

    # AR container
    ax.add_patch(FancyBboxPatch((19, 57), 80, 40, boxstyle="round,pad=0,rounding_size=1.4",
                                linewidth=1.6, edgecolor="#4C72B0", facecolor="#F3F8FE", zorder=0))
    ax.text(20.2, 93.8,
            "AR DECODE — autoregressive · 165 INT8 linear layers (O1) · fused quantize_act_h128 + GEMV (O2) · HIP Graph step graph (O3) · DeepSelect top-k (O5) · FlashAttention (O6)",
            ha="left", va="center", fontsize=9.1, fontweight="bold", color="#17365D")
    _txtbox(ax, 20.5, 60.0, 24.5, 30.0, "ABC symbolic plan",
            "14.52% wall · 11,815.1 s", title_size=11.2, detail_size=9.0)
    _txtbox(ax, 50.5, 60.0, 27.0, 30.0, "Semantic acoustic tokens (25 Hz)",
            "52.67% wall · 42,853.4 s", title_size=11.2, detail_size=9.0)
    _arrow(ax, 45.3, 75.0, 50.2, 75.0)
    ax.text(47.7, 79.2, "2 transition\ntokens", ha="center", va="bottom", fontsize=7.8, color="#333333")
    ax.text(47.7, 69.2, "ABC_END\nMUSIC_START", ha="center", va="top", fontsize=6.8, color="#555555")

    # AR -> NAR
    _arrow(ax, 51.0, 57.0, 51.0, 55.0, color="#4C72B0")
    ax.text(52.0, 55.7, "decode → flow", ha="left", va="center", fontsize=7.5, color="#4C72B0")

    # NAR box
    ax.add_patch(FancyBboxPatch((19, 37), 64, 18.0, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.4, edgecolor="#55A868", facecolor="#F0F8F1", zorder=0))
    ax.text(20.2, 50.0, "NAR flow matching — 32 midpoint ODE steps (64 velocity replays / request)  [O4 NAR velocity graph]",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color="#1E4D2B")
    ax.text(20.2, 43.5, "28.88% wall · 23,494.8 s  |  NAR velocity graph: 9 captures; 1,152 replays excl. warmup  |  64 per request",
            ha="left", va="center", fontsize=8.7, color="#333333")
    _arrow(ax, 51.0, 37.0, 51.0, 34.5, color="#55A868")

    # VAE / write / response row
    _txtbox(ax, 19, 15.0, 29, 19.5, "Legacy VAE decode — FP32  [O7]",
            "core 1024, halo 16 · 3.77% wall · 3,068.0 s\nVAE fast path V1 (MIOPEN_FIND_MODE=FAST; v1.5)",
            fc="#FFF4EC", ec="#DD8452", title_size=10.4, detail_size=8.4, tc="#6B3A13")
    _arrow(ax, 48.8, 24.7, 51.3, 24.7, color="#DD8452")
    _txtbox(ax, 51.5, 15.0, 21.5, 19.5, "48 kHz stereo WAV → PCM24 FLAC",
            "VAE write 0.07% wall · 56.6 s", fc="#F7F3FB", ec="#8172B3", title_size=9.7, detail_size=8.1, tc="#3B2A5A")
    _arrow(ax, 73.9, 24.7, 76.4, 24.7, color="#8172B3")
    _txtbox(ax, 76.5, 15.0, 22.5, 19.5, "HTTP response / other",
            "0.09% wall · 76.6 s", fc="#F2F2F2", ec="#888888", title_size=9.8, detail_size=8.1, tc="#333333")

    # legend band
    ax.add_patch(FancyBboxPatch((0.5, 0.2), 99, 13.6, boxstyle="round,pad=0,rounding_size=1.0",
                                linewidth=0.8, edgecolor="#CCCCCC", facecolor="#FAFAFA", zorder=0))
    ax.text(1.5, 13.0, "Optimisation positions (O1–O7); details and evidence in fig01_optimization_positions.csv",
            ha="left", va="top", fontsize=8.2, fontweight="bold", color="#333333")
    opt_lines = [
        "O1  INT8 H128 — 165 AR-decode linear layers (weight_int8 + weight_scale); not prefill/lm_head/V/down 9/16/17/NAR/VAE",
        "O2  Fused quantize_act_h128 + block INT8 GEMV — 16 static v_dot4_i32_i8; production B0; B1/B2 NOT adopted",
        "O3  HIP Graph AR step graph — 8 captures; 19/19 requests; 42,547 AR replays excl. warmup",
        "O4  NAR velocity graph — 9 captures; 1,152 velocity replays excl. warmup (64 per request)",
        "O5  DeepSelect / fused_small_k top-k — 51/51 calls; k=100, k_pad=512; hook-level",
        "O6  FlashAttention — attention=flash 384/384 abc+semantic; no isolated ablation",
        "O7  VAE fast path V1 — legacy FP32; MIOPEN_FIND_MODE=FAST; v1.5 fixed-latent 14.83x; VAE decode 3.77% wall",
    ]
    for i, line in enumerate(opt_lines):
        col = i // 4
        row = i % 4
        ax.text(1.5 + col * 49.5, 10.0 - row * 2.55, line, ha="left", va="top",
                fontsize=6.9, color="#222222")

    fig.text(0.008, 0.011,
             "Sources: F/generation_runs_B.jsonl (n=384; time shares) · F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json (graph counts; warmup-excluded) · "
             "F/analysis/f01_v16/F01_B1_SUMMARY.json + B1_QUANT_VERIFY.json (INT8 scope / dispatch) · v1.5 BLOG_CLAIMS V15-CREDIT-01 (165-layer scope).\n"
             "Caveat: schematic. Time shares are descriptive ledger sums (figure 4); optimisation positions are not isolated speedup measurements. "
             "F10 R/B attribution (R_legacy vs B0 fused quant) is separate and not shown as a magnitude here. n = 384 candidates (192 prompts) where a share is shown.",
             fontsize=7.1, ha="left", va="bottom")
    return save_figure(fig, "fig01_inference_chain_optimization_map")


# =========================================================== FIGURE 5 PLOT
def plot_fig05(d):
    rows = d["rows"]; sm = d["summary"]
    fig = plt.figure(figsize=(15.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.54, wspace=0.30,
                          top=0.83, bottom=0.12, left=0.10, right=0.985)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    # (a) replay counts, log scale: dot pairs all vs excl
    cats = [("AR ABC", "AR step-graph replay", "abc"),
            ("AR transition", "AR step-graph replay", "transition"),
            ("AR semantic", "AR step-graph replay", "semantic"),
            ("NAR velocity", "NAR velocity replay", "total")]
    lookup = {(r["component"], r["phase"]): r for r in rows}
    yy = [3, 2, 1, 0]
    for y, (lbl, comp, ph) in zip(yy, cats):
        r = lookup[(comp, ph)]
        tot = int(r["warmup_inclusive"]); exc = int(r["warmup_excluded"]); wm = int(r["warmup_contribution"])
        ax0.plot([exc, tot], [y, y], color="#BBBBBB", lw=2.2, zorder=1)
        ax0.plot([tot], [y], marker="o", ms=9.5, color="#DD8452", zorder=3)
        ax0.plot([exc], [y], marker="o", ms=7.5, color="#4C72B0", zorder=4)
        ax0.text(max(tot, exc) * 1.35, y,
                 "all {:,}  |  excl. warmup {:,}  |  warmup +{:,}".format(tot, exc, wm),
                 ha="left", va="center", fontsize=8.8)
    ax0.set_xscale("log")
    ax0.set_xlim(30, 250000)
    ax0.set_ylim(-0.65, 3.65)
    ax0.set_yticks(yy)
    ax0.set_yticklabels([c[0] for c in cats])
    ax0.set_xlabel("Replay events (log scale)")
    ax0.set_title("(a) Replay accounting: all 19 requests vs 18 requests excluding the single warmup", loc="left", fontsize=12)
    ax0.grid(axis="x", alpha=0.22)
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#DD8452", markersize=8,
                label="all 19 requests (warmup-inclusive)"),
         Line2D([0], [0], marker="o", color="none", markerfacecolor="#4C72B0", markersize=7,
                label="18 requests excluding warmup"),
         Line2D([0], [0], color="#BBBBBB", lw=2, label="warmup contribution")]
    ax0.legend(handles=h, loc="lower right", frameon=True, framealpha=0.92, fontsize=8.2)

    # (b) capture / cache / topk events
    ev = d["events"]
    sel_names = ["AR step-graph captures", "NAR velocity-graph captures", "graph evictions",
                 "cache acquire miss", "cache acquire capture", "cache acquire hit",
                 "top-k calls (fused_small_k)", "AR path = step_graph"]
    names = [e["event"] for e in ev if e["event"] in sel_names]
    vals = [int(e["value"]) for e in ev if e["event"] in sel_names]
    ordr = sorted(range(len(names)), key=lambda i: vals[i])
    names = [names[i] for i in ordr]; vals = [vals[i] for i in ordr]
    colors = []
    for nm in names:
        if "capture" in nm: colors.append("#DD8452")
        elif "cache" in nm: colors.append("#4C72B0")
        elif "top-k" in nm: colors.append("#55A868")
        else: colors.append("#8172B3")
    ax1.barh(range(len(names)), vals, color=colors, alpha=0.88)
    for i, v in enumerate(vals):
        ax1.text(v + 0.8, i, str(v), va="center", ha="left", fontsize=8.5)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=8.4)
    ax1.set_xlim(0, 58)
    ax1.set_xlabel("event count (all 19 requests; warmup included)")
    ax1.set_title("(b) Capture, cache and top-k accounting", loc="left", fontsize=12)
    ax1.text(0.985, 0.05, "recaptures = 0\ncache acquires = 8+9+21 = 38",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#aaaaaa", alpha=0.9))
    ax1.grid(axis="x", alpha=0.22)

    # (c) reconciliation checklist
    ax2.axis("off")
    ax2.set_title("(c) Accounting checks (all pass)", loc="left", fontsize=12)
    lines = [
        "PASS   19 / 19 AR accounting rows reconciled",
        "PASS   AR observed 43,701 == expected 43,701",
        "PASS   NAR velocity replays 1,216 (64 per request)",
        "PASS   per-request end-vs-raw mismatches: 0",
        "PASS   51 / 51 top-k calls on fused_small_k",
        "        19 eager first + 24 capture_warmup + 8 capture_body",
        "PASS   19 / 19 requests: ar_path = step_graph",
        "PASS   AR captures 8; NAR captures 9; recaptures 0",
        "PASS   graph evictions 15; cache acquire 38 = 8 miss+9 capture+21 hit",
        "PASS   accounting sum observed = expected = 43,701",
    ]
    for i, line in enumerate(lines):
        yv = 0.955 - i * 0.091
        ax2.text(0.0, yv, line, transform=ax2.transAxes, ha="left", va="top",
                 fontsize=8.8, family="DejaVu Sans", color="#1c3b1c" if line.startswith("PASS") else "#333333")
    ax2.text(0.0, -0.03,
             "Source: F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json; raw GRAPH_REPLAY_EVENTS.jsonl 45,284 events.",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.8, color="#555555")

    fig.text(0.008, 0.982,
             "Figure 5 — HIP Graph capture / replay accounting: warmup-excluded headline",
             ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.008, 0.942,
             "19 instrumented requests = 18 non-warmup + 1 warmup (f02_warmup.wav).  "
             "HEADLINE (warmup-excluded): 18 requests · 42,547 AR replays · 1,152 NAR velocity replays.  "
             "Warmup-inclusive totals: 19 · 43,701 · 1,216.",
             ha="left", va="top", fontsize=9.8)
    fig.text(0.008, 0.915,
             "Source-level in-worker hook telemetry (hook digest c090b684…; worker pid 567494; 45,284 events; sha256 fd94fa63…) — not hardware counters and not rocprof. "
             "v1.5 instrumented worker evidence recomputed in v1.6; no production change adopted.",
             ha="left", va="top", fontsize=8.4, color="#444444")
    fig.text(0.008, 0.012,
             "Caveat: hook-level replay counts, not device-side instruction counts. AR captures 8 and NAR velocity-graph captures 9 are separate capture events; recaptures 0. "
             "The 1 warmup request (1,154 AR + 64 NAR replays) is excluded from the primary counts and labelled warmup-inclusive only where stated.",
             fontsize=7.4, ha="left", va="bottom")
    return save_figure(fig, "fig05_graph_capture_replay_accounting")


# =========================================================== FIGURE 6 PLOT
def plot_fig06(d):
    import textwrap
    fig = plt.figure(figsize=(16.0, 11.6))
    axL = fig.add_axes([0.01, 0.075, 0.50, 0.815])
    axR = fig.add_axes([0.525, 0.075, 0.465, 0.815])
    axL.set_xlim(0, 100); axL.set_ylim(0, 100); axL.axis("off")
    axR.set_xlim(0, 100); axR.set_ylim(0, 100); axR.axis("off")

    fig.text(0.008, 0.988,
             "Figure 6 — INT8 H128 fused activation-quantization flow: where B0, B1 and B2 round the BF16 boundary",
             ha="left", va="top", fontsize=16.5, fontweight="bold")
    fig.text(0.008, 0.950,
             "165 AR-decode linear layers; normalized Sylvester-Hadamard-128; per-token per-128-channel activation scale. "
             "n = 2,310 captured calls / 6,164,480 int8 codes / 48,160 blocks (capture); 9,435 forced-replay steps.",
             ha="left", va="top", fontsize=9.8)

    steps = [
        ("BF16 activation block x  (128 channels)",
         "one 128-channel block from an AR-decode linear input. Capture: 2,310 calls = 6,164,480 int8 codes = 48,160 blocks."),
        ("H128 normalized rotation",
         "7-stage Sylvester-Hadamard butterfly; hcoeff = bf16(1/sqrt(128)) = 181/2048 = 0.08837890625."),
        ("BF16 rounding boundary  —  the B0 / B1 / B2 difference",
         "B0: fp32 butterfly -> bf16.   B1: fp64 butterfly -> float32 -> bf16 (double round).   B2: fp64 butterfly -> true single RNE from float64.  See right panel."),
        ("block amax → FP32 scale",
         "amax = max |rot_bf16| over the 128 channels; scale = max(amax, 1e-8) / 127 in fp32; 48,160 block scales per capture."),
        ("RNE → int8 activation codes",
         "q = RNE(rot_bf16 / scale), clamp [-127,127] -> int8 codes; per-token per-128-channel activation scale."),
        ("block INT8 GEMV (dp4a) → BF16 output",
         "int32 dot(q, weight_int8) x activation_scale x per-output-row weight_scale -> BF16 output; 165 modules; 16 static v_dot4_i32_i8 per kernel; not WMMA."),
    ]
    tops = [95.0, 80.0, 65.0, 50.0, 35.0, 20.0]
    hbox = 12.0
    for i, (title, detail) in enumerate(steps):
        top = tops[i]; y = top - hbox
        fc = "#FFF4E6" if i == 2 else ("#EAF2FB" if i != 5 else "#EEF7EE")
        ec = "#C44E52" if i == 2 else ("#4C72B0" if i != 5 else "#55A868")
        axL.add_patch(FancyBboxPatch((5.0, y), 94.0, hbox, boxstyle="round,pad=0,rounding_size=1.0",
                                     linewidth=1.25, edgecolor=ec, facecolor=fc, zorder=2))
        axL.add_patch(Circle((10.2, y + hbox / 2), 2.6, facecolor="white", edgecolor=ec, lw=1.3, zorder=5))
        axL.text(10.2, y + hbox / 2, str(i + 1), ha="center", va="center", fontsize=10.5,
                 fontweight="bold", color=ec, zorder=6)
        axL.text(14.1, y + hbox * 0.69, title, ha="left", va="center", fontsize=10.3,
                 fontweight="bold", color="#17365D" if i != 2 else "#7A1C1C")
        wrapped = textwrap.fill(detail, width=97)
        axL.text(14.1, y + hbox * 0.30, wrapped, ha="left", va="center", fontsize=7.9,
                 color="#222222", linespacing=1.15)
        if i < len(steps) - 1:
            _arrow(axL, 52.0, y, 52.0, tops[i + 1], color="#555555")

    axL.text(52.0, 7.0,
             "Output BF16 row → next AR-decode layer (165 modules; prefill, lm_head, V projections, down 9/16/17, NAR and VAE stay BF16/FP32)",
             ha="center", va="center", fontsize=8.4, color="#333333")

    # right panel: round-path table
    axR.text(0, 98, "BF16 rounding boundary — the B0 / B1 / B2 delta", ha="left", va="top",
             fontsize=13.5, fontweight="bold", color="#17365D")
    axR.text(0, 91.5,
             "B1 replaces B0's fp32 butterfly with an fp64 butterfly but keeps R_exact's float64 → float32 → bf16 double rounding. "
             "B2 changes ONLY the round: fp64 result -> bf16 by true single RNE. No other arithmetic or GEMV change.",
             ha="left", va="top", fontsize=8.2, color="#333333")

    # manually drawn table
    xcols = [0.0, 14.0, 41.0, 72.0, 86.0]
    headers = ["arm", "rotation arithmetic", "round to bf16", "vs R_exact", "vs R_oracle"]
    ytop = 82.0
    axR.text(0, ytop, "rounding path (2,310-call capture; code mismatches)", ha="left", va="center",
             fontsize=8.2, fontweight="bold", color="#555555")
    ytop -= 4.0
    for x, htxt in zip(xcols, headers):
        axR.text(x, ytop, htxt, ha="left", va="center", fontsize=8.4, fontweight="bold", color="#333333")
    axR.plot([0, 100], [ytop - 2.1, ytop - 2.1], color="#777777", lw=0.8)

    tr = [
        ("R_legacy", "bf16 matmul (fp32 acc)", "bf16 round", "—", "—", "#F2F2F2"),
        ("R_exact", "fp64 matmul", "float64 → float32 → bfloat16", "0", "25", "#FFF4E6"),
        ("R_oracle", "exact integer H128", "true single RNE", "25", "0", "#EEF7EE"),
        ("B0", "fp32 butterfly", "fp32 butterfly → bf16", "0", "25", "#EAF2FB"),
        ("B1", "fp64 butterfly", "float64 → float32 → bfloat16", "0", "25", "#EAF2FB"),
        ("B2", "fp64 butterfly", "true single RNE from binary64", "25", "0", "#EEF7EE"),
    ]
    yy = ytop - 8.0
    rowh = 8.4
    for i, (arm, rot, rnd, me, mo, bg) in enumerate(tr):
        axR.add_patch(Rectangle((0, yy - rowh / 2), 100, rowh, facecolor=bg, edgecolor="none", zorder=0))
        axR.text(xcols[0], yy, arm, va="center", ha="left", fontsize=9.3, fontweight="bold")
        axR.text(xcols[1], yy, rot, va="center", ha="left", fontsize=7.9)
        axR.text(xcols[2], yy, rnd, va="center", ha="left", fontsize=7.9)
        for k, mv in ((3, me), (4, mo)):
            if mv in ("0", "25"):
                axR.text(xcols[k], yy, mv, va="center", ha="center", fontsize=9.0,
                         fontweight="bold" if mv == "25" else "normal",
                         color="#B22222" if mv == "25" else "#1E6B2F")
            else:
                axR.text(xcols[k], yy, mv, va="center", ha="center", fontsize=9.0, color="#777777")
        yy -= rowh

    # numeric consequences text
    ybot = 19.5
    axR.text(0, ybot,
             "Measured consequence on the 2,310-call capture (6,164,480 codes):\n"
             "  • R_exact vs R_oracle: 25 code mismatches, scale rel 0.00534759, dequant rel L2 0.000768508 -> FAIL 2/4 gates.\n"
             "  • B0/B1 equal R_exact exactly (0/0 code mismatch) -> identical 25 mismatches to R_oracle, scale/dequant FAIL.\n"
             "  • B2 equals R_oracle exactly (0 code, 0 scale, 0 dequant) -> 25 mismatches to R_exact, scale/dequant FAIL.\n"
             "  • B0 vs B1 = 0; R_exact vs B2 = 25; B1 vs B2 = 25; R_legacy vs B0 = 668 mismatches (dequant 0.001518).\n"
             "  • rot_u16: B2 == R_oracle on all 6,164,480 values (0 diff); R_exact has 64 differing rotated-bf16 values.\n"
             "  • NO candidate passes both reference semantics: B0/B1 pass R_exact only; B2 passes R_oracle only.",
             ha="left", va="top", fontsize=8.3, color="#333333", linespacing=1.42)

    # bottom strip: dispatch / audit counts
    fig.text(0.008, 0.048,
             "Dispatch / audit (all from JSON, not inferred): 2,310 quant launches = 48,160 blocks, expected exactly; audit-vs-clean mismatch 0. "
             "B1 replay over 9,434 graph steps: 1,028,306 quant launches (24,000,096 blocks), 1,556,610 GEMV launches (317,586,176 blocks); B2 replay counters identical. "
             "GEMV: 165 modules, exact agreement 1.0, max abs 0. Static ISA: 16 v_dot4_i32_i8; dynamic per-instruction count NOT MEASURED.",
             fontsize=7.6, ha="left", va="top")
    fig.text(0.008, 0.012,
             "Sources: F/analysis/f01_v16/F01_B1_SUMMARY.json, B1_QUANT_VERIFY.json, B1_GEMV_VERIFY.json, B1_ISA_VERIFICATION.json; "
             "F/analysis/f03_v16/B2_QUANT_VERIFY.json, B2_SYNTHETIC_MATRIX_VERIFY.json, B2_DECISION_INPUT.json; "
             "V16_F01_B1_RESULTS.md; V16_F03_B2_REPORT.md.\n"
             "Evaluator: GPU kernel verification on AMD Radeon RX 7900 XTX (gfx1100), ROCm 10.1.0, torch 2.14.0+rocm10.1.0; CPU oracle R_oracle. "
             "B0 remains production; B1/B2 not adopted. Values quoted from JSON; unmeasured fields are labelled NOT MEASURED.",
             fontsize=7.2, ha="left", va="bottom")
    return save_figure(fig, "fig06_int8_h128_quantization_flow")


# =========================================================== FIGURE 7 PLOT
def plot_fig07(d):
    from matplotlib.colors import ListedColormap
    numeric = d["numeric"]
    act = [x for x in numeric if x["dataset"] == "activation_2310"]
    # canonical order: full-pass cluster -> 3/4 -> 2/4
    pref = ["R_exact vs B0", "R_exact vs B1", "B0 vs B1", "R_oracle vs B2",
            "R_legacy vs B0", "R_legacy vs B1",
            "R_oracle vs R_exact", "R_oracle vs B0", "R_oracle vs B1",
            "R_exact vs B2", "B1 vs B2", "B0 vs B2"]
    bypair = {x["pair"]: x for x in act}
    if set(pref) == set(bypair):
        act = [bypair[p] for p in pref]
    else:
        act = sorted(act, key=lambda x: (-x["gates_passed"], x["pair"]))

    gate_keys = ["gate_scale_pass", "gate_code_agree_pass", "gate_code_maxdiff_pass", "gate_dequant_pass"]
    gate_names = ["scale rel. diff\n≤ 1e-6", "code agreement\n≥ 0.999", "code max |Δ|\n≤ 1", "dequant rel. L2\n≤ 1e-4"]

    fig = plt.figure(figsize=(17.5, 15.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[2.75, 1.25, 1.35], hspace=0.58, wspace=0.32,
                          top=0.862, bottom=0.075, left=0.16, right=0.985)
    axg = fig.add_subplot(gs[0, :])
    axrt1 = fig.add_subplot(gs[1, 0])
    axrt2 = fig.add_subplot(gs[1, 1])
    axgemv = fig.add_subplot(gs[1, 2])
    axperf = fig.add_subplot(gs[2, 0])
    axar = fig.add_subplot(gs[2, 1])
    axoth = fig.add_subplot(gs[2, 2])

    fig.text(0.008, 0.988,
             "Figure 7 — R_legacy / R_exact / R_oracle / B0 / B1 / B2: numeric qualification and performance comparison",
             ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.008, 0.948,
             "Frozen thresholds, no relaxation. Numbers from F01/F03 v1.6 JSONs; unmeasured combinations are marked NOT MEASURED (fig07_unmeasured.csv). "
             "Production remains B0; B1 and B2 were NOT ADOPTED. n = 2,310 capture calls (6,164,480 codes) / 24,657,920 extended codes / 126 synthetic cases (403,968 codes) / 9,435 replay steps.",
             ha="left", va="top", fontsize=9.4)

    # ---- (a) gate matrix
    mat = np.array([[int(r[k]) for k in gate_keys] for r in act], dtype=float)
    cmap = ListedColormap(["#F2B4B4", "#B9DFB0"])
    axg.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    axg.set_xticks(range(4))
    axg.set_xticklabels(gate_names, fontsize=8.6)
    axg.xaxis.tick_top()
    axg.tick_params(axis="x", pad=4)
    ylabels = ["%s  [%d]" % (r["pair"], int(r["code_mismatch"])) for r in act]
    axg.set_yticks(range(len(act)))
    axg.set_yticklabels(ylabels, fontsize=8.8)
    axg.tick_params(axis="y", length=0)

    def fmt_gate(j, r):
        if j == 0:
            v = r["scale_max_rel_diff"]; return "0" if v == 0 else ("%.5g" % v)
        if j == 1:
            v = r["code_exact_agreement"]; return "1.000000" if v == 1 else ("%.9f" % v)
        if j == 2:
            return str(int(r["code_max_abs_diff"]))
        v = r["dequant_relative_l2_max"]; return "0" if v == 0 else ("%.5g" % v)

    for i, r in enumerate(act):
        for j in range(4):
            ok = bool(r[gate_keys[j]])
            axg.text(j, i, fmt_gate(j, r), ha="center", va="center", fontsize=7.7,
                     color="#183C18" if ok else "#7A1111", fontweight="normal" if ok else "bold")
        axg.text(4.12, i, "%d/4" % r["gates_passed"], ha="left", va="center", fontsize=8.9,
                 fontweight="bold", color="#1E6B2F" if r["gates_passed"] == 4 else "#B22222")
    axg.set_xlim(-0.5, 4.75)
    axg.set_title("(a) Activation-quantization gate matrix — 2,310-call capture (6,164,480 int8 codes; 48,160 blocks) · green = PASS, red = FAIL · "
                  "row label = comparison [code mismatch] · right column = gates passed",
                  loc="left", fontsize=10.8)
    axg.text(0.0, -0.075,
             "Gates: scale_relative_diff_max ≤ 1e-6; quant_code_exact_agreement_min ≥ 0.999; quant_code_max_abs_diff ≤ 1; dequant_relative_l2_max ≤ 1e-4. "
             "Cell text = measured value. Values populated from F01_B1_SUMMARY.json (8 F01 pairs) and B2_QUANT_VERIFY.json (4 B2-only pairs); "
             "duplicated pairs use F01 values (same to printed precision).",
             transform=axg.transAxes, ha="left", va="top", fontsize=7.6, color="#444444")

    # ---- (b)(c) forced replay
    fr = {x["comparison"]: x for x in d["forced_replay"]}
    frpick = ["R_exact vs B0 (strict argmax)", "R_exact vs B1", "R_exact vs B2"]
    labs = ["R_exact\nvs B0", "R_exact\nvs B1", "R_exact\nvs B2"]
    t1 = [float(fr[k]["top1_agreement"]) for k in frpick]
    rr = [float(fr[k]["relative_l2_max"]) for k in frpick]
    cc = ["#C44E52", "#3C8D40", "#C44E52"]

    axrt1.bar(range(3), t1, color=cc, width=0.62, alpha=0.88)
    axrt1.axhline(0.99, color="#333333", ls="--", lw=1.3)
    axrt1.text(2.45, 0.9906, "threshold 0.99", ha="right", va="bottom", fontsize=7.8, color="#333333")
    for i, v in enumerate(t1):
        axrt1.text(i, v + 0.001, "%.6f" % v, ha="center", va="bottom", fontsize=8.4)
    axrt1.set_xticks(range(3)); axrt1.set_xticklabels(labs)
    axrt1.set_ylim(0.94, 1.012)
    axrt1.set_ylabel("strict top1 agreement")
    axrt1.set_title("(b) Forced replay: strict top1 agreement (n=9,435)", loc="left", fontsize=10.6)
    axrt1.grid(axis="y", alpha=0.25)

    axrt2.bar(range(3), rr, color=cc, width=0.62, alpha=0.88)
    axrt2.axhline(0.01, color="#333333", ls="--", lw=1.3)
    axrt2.text(2.45, 0.0115, "threshold 0.01", ha="right", va="bottom", fontsize=7.8, color="#333333")
    for i, v in enumerate(rr):
        axrt2.text(i, v + 0.0015, "%.6f" % v, ha="center", va="bottom", fontsize=8.2)
    axrt2.set_xticks(range(3)); axrt2.set_xticklabels(labs)
    axrt2.set_ylim(0, 0.07)
    axrt2.set_ylabel("relative L2 max")
    axrt2.set_title("(c) Forced replay: relative L2 max (n=9,435)", loc="left", fontsize=10.6)
    axrt2.grid(axis="y", alpha=0.25)
    axrt2.text(0.98, 0.98,
               "B1 is 0 at all 9,435 steps;\nB0 top1 0.977424, B2 top1 0.973079\n(both FAIL the 0.99/0.01 gates)",
               transform=axrt2.transAxes, ha="right", va="top", fontsize=7.4,
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.9))

    # ---- (d) GEMV text block
    axgemv.axis("off")
    axgemv.set_title("(d) GEMV — 165 modules", loc="left", fontsize=10.6)
    glines = []
    for g in d["gemv"]:
        glines.append("%s" % g["comparison"])
        glines.append("  modules %d · exact agreement min %.3f, mean %.3f" % (g["modules_checked"], g["exact_agreement_min"], g["exact_agreement_mean"]))
        glines.append("  max |Δ| %s · rel L2 %s → PASS" % (g["max_abs_diff_max"], g["relative_l2_max"]))
    glines.append("thresholds: exact ≥0.99; rel L2 ≤0.001")
    glines.append("B2-specific GEMV re-measurement: NOT MEASURED")
    glines.append("(GEMV code byte-identical to B1; only B1 GEMV verify exists)")
    for i, ln in enumerate(glines):
        axgemv.text(0.0, 0.93 - i * 0.111, ln, transform=axgemv.transAxes, ha="left", va="top",
                    fontsize=7.6, color="#222222" if "NOT" not in ln else "#B22222")

    # ---- (e) interleaved quant-kernel microbench
    perf = d["perf"]
    by = {(x["k"], x["arm"]): x for x in perf}
    arms = ["B0", "B1", "B2"]
    cols = {"B0": "#4C72B0", "B1": "#DD8452", "B2": "#55A868"}
    for j, arm in enumerate(arms):
        xs = [0 + (j - 1) * 0.20, 1 + (j - 1) * 0.20]
        med = [by[(k, arm)]["median_us"] for k in ("2048", "6144")]
        lo = [by[(k, arm)]["median_us"] - by[(k, arm)]["p10_us"] for k in ("2048", "6144")]
        hi = [by[(k, arm)]["p90_us"] - by[(k, arm)]["median_us"] for k in ("2048", "6144")]
        axperf.errorbar(xs, med, yerr=[lo, hi], fmt="o", color=cols[arm], ecolor=cols[arm],
                        capsize=4, lw=1.8, ms=6.5, label=arm)
        for x, v in zip(xs, med):
            axperf.text(x + 0.035, v + 0.18, "%.3f" % v, ha="left", va="bottom", fontsize=7.8, color=cols[arm])
    axperf.set_xticks([0, 1]); axperf.set_xticklabels(["K = 2048", "K = 6144"])
    axperf.set_ylabel("μs per quantize_act_h128 launch")
    axperf.set_title("(e) Interleaved quant-kernel latency — median (p10–p90 error bars)", loc="left", fontsize=10.6)
    axperf.legend(fontsize=7.8, loc="upper left", ncol=3, frameon=False)
    axperf.grid(axis="y", alpha=0.25)
    axperf.text(0.99, 0.98,
                "45 rounds × 100 launches; randomized order\nB2/B1 median ratio: 0.985 (K2048) · 0.939 (K6144)",
                transform=axperf.transAxes, ha="right", va="top", fontsize=7.5)

    # ---- (f) AR step median
    ar = d["ar_step"]
    arnames = [x["arm"] for x in ar]
    arvals = [float(x["median_step_s"]) * 1000 for x in ar]
    arcol = ["#888888", "#4C72B0", "#DD8452", "#55A868"]
    axar.bar(range(len(arnames)), arvals, color=arcol, width=0.66, alpha=0.88)
    for i, v in enumerate(arvals):
        axar.text(i, v + 0.45, "%.3f" % v, ha="center", va="bottom", fontsize=7.9)
    axar.set_xticks(range(len(arnames))); axar.set_xticklabels(arnames)
    axar.set_ylabel("median step time (ms)")
    axar.set_title("(f) Forced-replay AR step median (9,435 steps)", loc="left", fontsize=10.6)
    axar.set_ylim(0, 30)
    axar.grid(axis="y", alpha=0.25)
    axar.text(0.98, 0.97,
              "single-worker medians; not interleaved\nR_exact is a reference path (author Python quant)\nB0/B1/B2 = 19.11/19.21/19.21 ms",
              transform=axar.transAxes, ha="right", va="top", fontsize=7.1)

    # ---- (g) other datasets / unmeasured text
    axoth.axis("off")
    axoth.set_title("(g) Other datasets and NOT MEASURED items", loc="left", fontsize=10.6)
    ds = {x["dataset"]: x for x in d["summary"]}
    e = ds["extended_4req"]; s = ds["synthetic_126"]
    olines = [
        "Extended 4-request capture — 24,657,920 codes; 8 comparisons",
        "  4/4 PASS: 1 · 3/4: 2 · 2/4: 5",
        "  R_exact vs B1 4/4; R_exact vs B0 & B0 vs B1 fail dequant 1.97e-4",
        "Synthetic 126 cases — 403,968 codes; 9 comparisons",
        "  4/4: 4 · 3/4: 5 · FAIL dequant = 5.80e-4 (R_exact vs B2, R_oracle vs B1/B0/R_exact)",
        "  B2 vs R_oracle: 126/126 cases PASS all gates",
        "",
        "NOT MEASURED (10 rows; fig07_unmeasured.csv):",
        "  B2 extended capture · B2 trajectories/repeatability · B2 GEMV",
        "  R_oracle replay · R_legacy replay · R_legacy vs R_oracle/R_exact",
        "  B0 vs B2 synthetic · dynamic DOT4 count · B1/B2 384-song run",
    ]
    for i, ln in enumerate(olines):
        axoth.text(0.0, 0.94 - i * 0.081, ln, transform=axoth.transAxes, ha="left", va="top",
                   fontsize=7.6, color="#B22222" if "NOT MEASURED" in ln else "#222222")

    fig.text(0.008, 0.034,
             "Sources: F/analysis/f01_v16/{F01_B1_SUMMARY,B1_QUANT_VERIFY,B1_GEMV_VERIFY,B1_SYNTHETIC_MATRIX_VERIFY,B1_ISA_VERIFICATION}.json; "
             "F/analysis/f03_v16/{B2_QUANT_VERIFY,B2_REPLAY_VS_REXACT,B2_SYNTHETIC_MATRIX_VERIFY,B2_MICROBENCH_INTERLEAVED,B2_DECISION_INPUT}.json; F/analysis/f02_v16/compare_B0_B1.json.\n"
             "Evaluator: kernel-verification harness on AMD Radeon RX 7900 XTX (gfx1100), ROCm 10.1.0, torch 2.14.0+rocm10.1.0, plus independent CPU R_oracle; no LLM/ASR evaluator involved. "
             "Thresholds: frozen D/environment/kernel_tolerance.json verbatim (see fig07_thresholds.csv).\n"
             "Verdict: no candidate passes both reference semantics — B0/B1 pass R_exact exactly but fail R_oracle scale/dequant; B2 passes R_oracle exactly but fails R_exact and forced replay. "
             "Production remains B0. No threshold was changed; quantities not measured are marked NOT MEASURED; no missing number is claimed.",
             fontsize=7.2, ha="left", va="bottom")
    return save_figure(fig, "fig07_numeric_performance_comparison")


# =========================================================== FIGURE 8 PLOT
def plot_fig08(d):
    from matplotlib.patches import Patch
    n = len(d["rel0"])
    x = np.arange(n)
    rel0 = d["rel0"]; t10 = d["t10"]; cum = d["cum"]
    wrows = d["window_rows"]; phases = d["phases"]

    fig = plt.figure(figsize=(15.5, 12.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.7, 1.55, 1.45], hspace=0.55,
                          top=0.835, bottom=0.075, left=0.072, right=0.985)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    # phase shading on all axes
    for ax in (ax0, ax1, ax2):
        ax.axvspan(0, 2435, color="#E8F0FB", alpha=0.65, zorder=0)
        ax.axvspan(2435, 2437, color="#FFF3C4", alpha=0.9, zorder=0)
        ax.axvspan(2437, n, color="#ECF7EA", alpha=0.65, zorder=0)
        ax.set_xlim(-30, n - 1 + 30)
        for s in (27, 728):
            ax.axvline(s, color="#2E7D32" if s == 27 else "#C44E52", ls=":", lw=1.5, zorder=1.5)
        ax.axvline(210, color="#888888", ls=":", lw=1.0, zorder=1)

    # ---- (a) per-step relative L2 + 1024-window P95
    ax0.plot(x, rel0, color="#4C72B0", lw=0.65, alpha=0.62, label="per-step relative L2  (R_exact vs B0)")
    for w in wrows:
        ax0.hlines(w["relative_l2_p95_R_B0"], w["start"], w["end"] - 1, color="#C44E52", lw=2.6, zorder=3)
    ax0.plot([], [], color="#C44E52", lw=2.6, label="1024-step window P95 (non-overlapping; last n=219)")
    ax0.axhline(0.01, color="#111111", ls="--", lw=1.4, label="frozen relative_l2_max threshold = 0.01")
    ax0.set_ylim(0, 0.066)
    ax0.set_ylabel("relative L2 (full 184,704-vocab row)")
    ax0.set_title("(a) Per-step relative L2 (R_exact vs B0) and 1024-step window P95", loc="left", fontsize=12.5)
    ax0.grid(axis="y", alpha=0.25)

    # phase labels
    ax0.text(1217, 0.062, "ABC  ·  steps 0–2,434  ·  n=2,435", ha="center", va="top", fontsize=8.7, color="#1F4F86")
    ax0.text(3000, 0.062, "semantic  ·  steps 2,437–9,434  ·  n=6,998", ha="center", va="top", fontsize=8.7, color="#2E5D2E")
    ax0.annotate("transition\n2 steps", xy=(2436, 0.058), xytext=(2436, 0.055), ha="center", va="top", fontsize=7.0, color="#7A5C00")

    # summary block at top right
    ta = d["js"]
    summary = ("n = 9,435 steps  ·  vocab 184,704\n"
               "strict top1 agreement = 0.977424 (213 mismatches)\n"
               "relative L2: mean 0.008169 · median 0.006754 · P95 0.017641\n"
               "max 0.059733 at step 1,351 · max |Δlogit| 0.796875\n"
               "first nonzero logit diff: step 27\n"
               "first strict top1 mismatch: step 728\n"
               "210 = legacy top_rows tie artifact (NOT strict; canonical argmax agrees)")
    ax0.text(0.995, 0.985, summary, transform=ax0.transAxes, ha="right", va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999999", alpha=0.94))

    # direct callouts for the two strict-event markers and the legacy tie artifact
    ax0.annotate("step 27: first nonzero logit diff", xy=(27, float(rel0[27])), xytext=(430, 0.049),
                 fontsize=7.7, color="#2E7D32", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2E7D32", alpha=0.95))
    ax0.annotate("step 210: legacy top_rows tie artifact (NOT strict)", xy=(210, float(rel0[210])), xytext=(1050, 0.036),
                 fontsize=7.4, color="#555555", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#777777", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", alpha=0.95))
    ax0.annotate("step 728: first strict top1 mismatch", xy=(728, float(rel0[728])), xytext=(1650, 0.056),
                 fontsize=7.7, color="#C44E52", ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C44E52", alpha=0.95))
    # No in-axes legend: the subtitle and summary box explain the three lines/markers.
    ax0.tick_params(labelbottom=False)

    # ---- (b) top1 agreement: cumulative + 1024-window values
    ax1.plot(x, cum * 100.0, color="#4C72B0", lw=1.7, label="cumulative strict top1 agreement (%)")
    wm = np.array([(w["start"] + w["end"] - 1) / 2.0 for w in wrows])
    wa = np.array([w["top1_agreement_R_B0"] for w in wrows]) * 100.0
    ax1.plot(wm, wa, "o", color="#DD8452", ms=5.5, label="1024-step window strict top1 agreement (%)")
    ax1.axhline(99.0, color="#111111", ls="--", lw=1.4, label="frozen top1 threshold = 99%")
    ax1.set_ylim(94.8, 100.6)
    ax1.set_ylabel("strict top1 agreement (%)")
    ax1.set_xlabel("token step index (0–9,434)")
    ax1.set_title("(b) Strict canonical top1 agreement: cumulative curve and 1024-step window values", loc="left", fontsize=12.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.95, edgecolor="#BBBBBB")
    ax1.text(0.995, 0.975,
             "final 97.7424% (213 / 9,435 mismatches)\n105 mismatches have equal max value → tie-aware 98.8553% (still < 99%)\n"
             "8 / 10 windows below 99%; window 0 and 1 pass (99.61%, 99.90%)\nB0 vs B1 = same 213 mismatches; R_exact vs B1 = 1.000000",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999", alpha=0.94))

    # ---- (c) 1024-token window summary: mismatch counts + P95
    wi = np.arange(len(wrows))
    mism = [w["top1_mismatch_count_R_B0"] for w in wrows]
    bars = ax2.bar(wi, mism, color="#C44E52", alpha=0.8, width=0.68, label="strict top1 mismatches (count)")
    for i, v in enumerate(mism):
        ax2.text(i, v + 0.8, str(v), ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(wi)
    ax2.set_xticklabels(["%d–%d\nn=%d" % (w["start"], w["end"] - 1, w["n"]) for w in wrows],
                        fontsize=6.8, rotation=20, ha="right")
    ax2.set_ylabel("strict top1 mismatches (count)")
    ax2.set_ylim(0, 43)
    ax2.set_xlim(-0.6, len(wrows) - 0.4)
    ax2.set_title("(c) 1024-token context windows: strict top1 mismatch count and P95 relative L2", loc="left", fontsize=12.5)
    ax2.grid(axis="y", alpha=0.2)

    ax2b = ax2.twinx()
    ax2b.plot(wi, [w["relative_l2_p95_R_B0"] for w in wrows], color="#4C72B0", marker="o", ms=5, lw=1.8,
              label="window relative L2 P95")
    ax2b.axhline(0.01, color="#111111", ls="--", lw=1.2)
    ax2b.set_ylabel("relative L2 P95")
    ax2b.set_ylim(0, 0.03)
    ax2b.text(9.3, 0.0105, "threshold 0.01", ha="right", va="bottom", fontsize=7.0)
    # combined legend
    hh = [Patch(facecolor="#C44E52", alpha=.8), Line2D([0],[0], color="#4C72B0", marker="o", lw=1.8)]
    ax2.legend(hh, ["strict top1 mismatches per window", "window relative L2 P95 (right axis)"],
               loc="upper left", fontsize=7.5, framealpha=0.95, edgecolor="#BBBBBB")
    ax2.text(0.0, 1.015, "window 0 (steps 0–1023) contains both step 27 and step 728", transform=ax2.transAxes,
             fontsize=7.6, color="#555555", ha="left", va="bottom")

    fig.text(0.008, 0.988,
             "Figure 8 — Forced replay error vs token position: R_exact vs B0 on the frozen 9,435-step sequence",
             ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.008, 0.946,
             "Sequence B_p187_c0: abc 2,435 + transition 2 + semantic 6,998 = 9,435 steps; vocab 184,704; full logits. "
             "Reference R_exact (v1.5 corrected-as-implemented); candidate B0 (production). n=9,435 steps. "
             "Blue = per-step relative L2; red = 1024-step window P95; black dashed = 0.01 threshold. "
             "Markers: step 27 = first nonzero logit difference; step 728 = first strict np.argmax top1 mismatch. Step 210 is a legacy top_rows/argpartition tie-order artifact, NOT a strict top1 divergence.",
             ha="left", va="top", fontsize=8.7)
    fig.text(0.008, 0.012,
             "Sources: F/analysis/f02_v16/compare_R_B0.csv (main), compare_B0_B1.csv, compare_R_B1.csv, compare_R_B0.json, compare_B0_B1.json, compare_R_B1.json, top1_tie_audit.json. "
             "Per-step relative L2 = ||cand−ref||_2 / max(||ref||_2,1e-30); strict top1 = np.argmax on the full 184,704-vocab float32 row. "
             "Evaluator: deterministic logits comparison (no LLM/ASR evaluator); frozen thresholds top1 ≥ 0.99, relative L2 max ≤ 0.01. "
             "Caveat: R_exact vs B1 is 0 at all steps and B0 vs B1 reproduces R_exact vs B0; no dropped/shortened steps.",
             fontsize=7.2, ha="left", va="bottom")

    return save_figure(fig, "fig08_forced_replay_error_vs_position")


# ============================================================== README + MAIN
def write_round2_readme(file_hashes, d5, d6, d7, d8):
    lines = []
    lines.append("# F11 v1.6 mechanistic / accounting chart data — sources and definitions (round 2)")
    lines.append("")
    lines.append("Figures 1, 5, 6, 7, 8. Generated by analysis/f11_v16/figures/plot_f11_mechanistic.py.")
    lines.append("Figures 2, 3, 4, 12 are documented in README_DATA_SOURCES.md (same directory).")
    lines.append("")
    lines.append("## Input sources (read-only; sha256)")
    lines.append("")
    lines.append("| Input | sha256 |")
    lines.append("|---|---|")
    for k, v in file_hashes.items():
        lines.append("| %s | %s |" % (k, v))
    lines.append("")
    lines.append("## Figure 1 — YuE2 ROCm inference chain and optimisation positions")
    lines.append("")
    lines.append("Files: fig01_inference_chain_nodes.csv, fig01_optimization_positions.csv, fig01_chain_evidence_facts.csv.")
    lines.append("Time shares are exact sums over all 384 generation ledger rows (client_wall_s = 81,364.54 s):")
    lines.append("ABC 14.52% / Semantic 52.67% / NAR 28.88% / VAE decode 3.77% / VAE write 0.07% / other 0.09%.")
    lines.append("The chain order and optimisation positions are schematic; they are labels, not isolated speedup measurements.")
    lines.append("O1 INT8 H128 delta (165 AR-decode linear layers; not prefill, lm_head, V projection, down 9/16/17, NAR, VAE);")
    lines.append("O2 fused quantize_act_h128 + block GEMV (B0 production; B1/B2 NOT adopted); O3 HIP Graph AR step graph; O4 NAR velocity graph;")
    lines.append("O5 DeepSelect/fused_small_k top-k; O6 FlashAttention; O7 VAE fast path V1 (v1.5 fixed-latent 14.83x).")
    lines.append("")
    lines.append("## Figure 5 — HIP Graph capture / replay accounting")
    lines.append("")
    lines.append("Files: fig05_graph_replay_accounting.csv, fig05_graph_capture_events.csv, fig05_graph_accounting_summary.csv.")
    lines.append("Source: F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json over F/GRAPH_REPLAY_EVENTS.jsonl (45,284 events; sha256 fd94fa63...).")
    lines.append("All 19 instrumented requests include 1 warmup (f02_warmup.wav). Headline = warmup-excluded: 18 requests,")
    lines.append("42,547 AR replays (9,687 abc + 50 transition + 32,810 semantic), 1,152 NAR velocity replays.")
    lines.append("Warmup-inclusive: 19 requests, 43,701 AR replays, 1,216 NAR velocity replays. Per-request end-vs-raw mismatches 0; 19/19 AR accounting rows")
    lines.append("reconciled; topk 51/51 fused_small_k (19 eager first + 24 capture_warmup + 8 capture_body); AR captures 8; NAR captures 9; recaptures 0;")
    lines.append("graph evictions 15; cache acquire 8 miss + 9 capture + 21 hit = 38.")
    lines.append("Hook-level only (in-worker source hook; digest c090b684..., worker pid 567494) — not device-side hardware counters / rocprof.")
    lines.append("")
    lines.append("## Figure 6 — INT8 H128 fused quantisation flow and B0/B1/B2 round paths")
    lines.append("")
    lines.append("Files: fig06_h128_flow_steps.csv, fig06_h128_round_paths.csv, fig06_h128_dispatch_and_checks.csv.")
    lines.append("Flow: BF16 x[128] -> H128 rotation (hcoeff 181/2048) -> BF16 rounding boundary -> amax -> fp32 scale = max(amax,1e-8)/127 ->")
    lines.append("RNE -> int8 q -> int32 dp4a block GEMV x activation scale x per-output-row weight_scale -> BF16 output.")
    lines.append("Round paths: B0 fp32 butterfly -> bf16; B1 fp64 butterfly -> f32 -> bf16 (double round, equals R_exact); B2 fp64 butterfly ->")
    lines.append("true single RNE from binary64 (equals R_oracle); R_legacy bf16 matmul (fp32 accum) -> bf16; R_exact fp64 matmul -> f32 -> bf16.")
    lines.append("Capture: 2,310 calls, 6,164,480 int8 codes, 48,160 blocks; 126 synthetic cases = 403,968 codes / 3,156 blocks; 165 GEMV modules;")
    lines.append("16 static v_dot4_i32_i8; B1 replay 1,028,306 quant launches / 24,000,096 blocks and 1,556,610 GEMV launches / 317,586,176 blocks.")
    lines.append("Dynamic per-instruction count NOT MEASURED; GEMV not WMMA.")
    lines.append("")
    lines.append("## Figure 7 — R_legacy / R_exact / R_oracle / B0 / B1 / B2 numeric + performance comparison")
    lines.append("")
    lines.append("Files: fig07_numeric_comparison.csv, fig07_dataset_summary.csv, fig07_forced_replay_comparison.csv, fig07_gemv_comparison.csv,")
    lines.append("fig07_performance_interleaved.csv, fig07_ar_step_performance.csv, fig07_thresholds.csv, fig07_unmeasured.csv.")
    lines.append("Datasets: activation_2310 (2,310 calls; 6,164,480 codes), extended_4req (24,657,920 codes), synthetic_126 (126 cases; 403,968 codes).")
    lines.append("Activation gates: scale_max_rel_diff <=1e-6; code agreement >=0.999; code max abs diff <=1; dequant rel L2 <=1e-4.")
    lines.append("GEMV gates: exact agreement >=0.99; rel L2 <=0.001. Replay gates: top1 >=0.99; rel L2 max <=0.01.")
    lines.append("Performance: interleaved quant-kernel median us with p10-p90 over 45 rounds x 100-launch batches for K=2048 and K=6144;")
    lines.append("AR step medians from forced-replay workers (R_exact 26.9695 ms; B0 19.1125; B1 19.2085; B2 19.2105) — single-worker, not interleaved benchmark.")
    lines.append("NOT MEASURED (see fig07_unmeasured.csv, 10 rows): B2 extended capture, B2 trajectories/repeatability, B2-specific GEMV, R_oracle replay,")
    lines.append("R_legacy replay, R_legacy vs R_exact/R_oracle, B0 vs B2 synthetic, dynamic DOT4 count, B1/B2 384-song generation/quality.")
    lines.append("")
    lines.append("## Figure 8 — Forced replay error vs token position")
    lines.append("")
    lines.append("Files: fig08_forced_replay_per_step.csv, fig08_forced_replay_window1024.csv, fig08_forced_replay_events.csv,")
    lines.append("fig08_forced_replay_summary.csv, fig08_forced_replay_summary.json.")
    lines.append("Sequence B_p187_c0: 9,435 steps = abc 2,435 + transition 2 + semantic 6,998; vocab 184,704.")
    lines.append("R_exact vs B0: strict top1 agreement 0.977424 (213/9,435 mismatches); relative L2 mean 0.008169, median 0.006754, P95 0.017641,")
    lines.append("max 0.059733 (step 1,351), max |Δ|0.796875. First nonzero logit diff step 27; first strict top1 mismatch step 728.")
    lines.append("210 is the legacy top_rows/argpartition first mismatch (0.961738, 361 mismatches) and is a TIE ARTIFACT, not a strict top1 divergence.")
    lines.append("Tie audit: top1 max values equal in 5,601/9,435 steps; 105 strict mismatches have equal max (tie-aware 0.988553, still <0.99).")
    lines.append("Per-step relative L2 column = ||cand-ref||_2 / max(||ref||_2, 1e-30) from compare_R_B0.csv; 1024-window rows are context_windows_1024 from compare JSON.")
    lines.append("rolling_p95_1024_R_B0 = trailing window P95 (up to 1024 steps; min 1 at start), computed from per-step CSV.")
    lines.append("B0 vs B1 reproduces R_exact vs B0 (213 mismatches); R_exact vs B1 is 0/1.0 at all 9,435 steps.")
    lines.append("")
    lines.append("## Common caveats")
    lines.append("")
    lines.append("- No new GPU measurement is part of this figure set; all values come from frozen F01/F02/F03/F08 v1.6 files and the v1.5 instrumented graph session.")
    lines.append("- Thresholds are frozen from D/environment/kernel_tolerance.json verbatim; no relaxation.")
    lines.append("- Four-metric scope only; Q3O is CANCELLED_BY_USER; no five-metric WildSongBench claim.")
    lines.append("- Quantities that were not measured are labelled NOT MEASURED in fig07_unmeasured.csv; no missing number is claimed.")
    (CD / "README_MECHANISTIC_DATA.md").write_text(chr(10).join(lines) + chr(10))
    return CD / "README_MECHANISTIC_DATA.md"


def update_manifest(new_fig_records, new_input_hashes, round2_verification):
    mp = HERE / "FIGURES_MANIFEST.json"
    m = json.loads(mp.read_text())
    old_created = m.get("created_utc")
    m["created_utc"] = old_created
    m["updated_utc"] = utc_now()
    m["scope"] = ("F11 v1.6 data figures: foundational 2, 3, 4, 12 (round 1) + mechanistic/accounting 1, 5, 6, 7, 8 (round 2); "
                  "four-metric WSB scope only; Q3O CANCELLED_BY_USER; no new measurement; no threshold changed.")
    m["scripts"] = ["analysis/f11_v16/figures/plot_f11_foundational.py",
                    "analysis/f11_v16/figures/plot_f11_mechanistic.py"]
    m["run_sequence"] = ["python3 analysis/f11_v16/figures/plot_f11_foundational.py",
                         "python3 analysis/f11_v16/figures/plot_f11_mechanistic.py"]
    m["run_command"] = ("source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh && "
                        "cd " + str(F) + " && python3 analysis/f11_v16/figures/plot_f11_foundational.py && "
                        "python3 analysis/f11_v16/figures/plot_f11_mechanistic.py")
    m.setdefault("input_hashes", {}).update(new_input_hashes)
    m["round2"] = {
        "updated_utc": utc_now(),
        "figures_added": [1, 5, 6, 7, 8],
        "script": "analysis/f11_v16/figures/plot_f11_mechanistic.py",
        "chart_data_readme": "analysis/f11_v16/chart_data/README_MECHANISTIC_DATA.md",
        "input_hashes": new_input_hashes,
        "verification": round2_verification,
        "unmeasured_file": "analysis/f11_v16/chart_data/fig07_unmeasured.csv",
    }
    # replace figure records for 1,5,6,7,8 and keep old 2,3,4,12
    keep = [x for x in m["figures"] if x.get("figure_number") not in (1, 5, 6, 7, 8)]
    m["figures"] = sorted(keep + new_fig_records, key=lambda x: x["figure_number"])
    m["figure_count"] = len(m["figures"])

    # rebuild all file hashes from disk (figures + chart_data + DEDUP)
    files = []
    for p in sorted(list(CD.iterdir()) + list(HERE.iterdir())):
        if p.is_file() and p.name != "FIGURES_MANIFEST.json":
            files.append({"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)})
    d = F11 / "DEDUP_HARDLINKS.json"
    if d.exists():
        files.append({"path": rel(d), "bytes": d.stat().st_size, "sha256": sha256(d)})
    files.sort(key=lambda x: x["path"])
    m["files"] = files
    m["chart_data_files"] = [rel(p) for p in sorted(CD.iterdir()) if p.is_file()]
    m["n_files"] = len(files)
    m["elapsed_seconds"] = round(m.get("elapsed_seconds", 0) or 0, 1)
    m["caveats"] = sorted(set(list(m.get("caveats", [])) + [
        "Round 2 figures 1/5/6/7/8 are schematic/accounting figures from frozen F01/F02/F03/F08 evidence; no new GPU measurement.",
        "Figure 5 uses the warmup-excluded headline (18 requests, 42,547 AR, 1,152 NAR); warmup-inclusive totals are labelled separately.",
        "Figure 7 quotes only measured JSON values; unmeasured combinations are listed in fig07_unmeasured.csv and marked NOT MEASURED.",
        "Figure 8 uses strict canonical np.argmax; first strict top1 mismatch is step 728; step 210 is a legacy top_rows tie artifact.",
    ]))
    (HERE / "FIGURES_MANIFEST.json").write_text(json.dumps(m, indent=2) + chr(10))
    return m


def main():
    t0 = time.time()
    gen = read_jsonl(F / "generation_runs_B.jsonl")
    f01 = load_json(F / "analysis" / "f01_v16" / "F01_B1_SUMMARY.json")
    b1q = load_json(F / "analysis" / "f01_v16" / "B1_QUANT_VERIFY.json")
    b1gemv = load_json(F / "analysis" / "f01_v16" / "B1_GEMV_VERIFY.json")
    b1syn = load_json(F / "analysis" / "f01_v16" / "B1_SYNTHETIC_MATRIX_VERIFY.json")
    b1isa = load_json(F / "analysis" / "f01_v16" / "B1_ISA_VERIFICATION.json")
    b2q = load_json(F / "analysis" / "f03_v16" / "B2_QUANT_VERIFY.json")
    b2replay = load_json(F / "analysis" / "f03_v16" / "B2_REPLAY_VS_REXACT.json")
    b2syn = load_json(F / "analysis" / "f03_v16" / "B2_SYNTHETIC_MATRIX_VERIFY.json")
    b2micro = load_json(F / "analysis" / "f03_v16" / "B2_MICROBENCH_INTERLEAVED.json")
    b2decision = load_json(F / "analysis" / "f03_v16" / "B2_DECISION_INPUT.json")
    graph = load_json(F / "analysis" / "f08_v16" / "GRAPH_RECOMPUTE_V16.json")
    rb0_csv = read_csv(F / "analysis" / "f02_v16" / "compare_R_B0.csv")
    b01_csv = read_csv(F / "analysis" / "f02_v16" / "compare_B0_B1.csv")
    rb1_csv = read_csv(F / "analysis" / "f02_v16" / "compare_R_B1.csv")
    rb0_json = load_json(F / "analysis" / "f02_v16" / "compare_R_B0.json")
    b01_json = load_json(F / "analysis" / "f02_v16" / "compare_B0_B1.json")
    rb1_json = load_json(F / "analysis" / "f02_v16" / "compare_R_B1.json")
    tie_audit = load_json(F / "analysis" / "f02_v16" / "top1_tie_audit.json")

    d1 = build_fig1_tables(gen)
    d5 = build_fig5_tables(graph)
    d6 = build_fig6_tables(f01, b1q, b2q, b1gemv, b1syn, b2syn, b1isa)
    d7 = build_fig7_tables(f01, b1q, b2q, b1gemv, b1syn, b2syn, b2replay, b2micro, b2decision, b01_json)
    d8 = build_fig8_tables(rb0_csv, b01_csv, rb1_csv, rb0_json, b01_json, rb1_json, tie_audit)

    p1 = plot_fig01(d1)
    p5 = plot_fig05(d5)
    p6 = plot_fig06(d6)
    p7 = plot_fig07(d7)
    p8 = plot_fig08(d8)

    def finfo(png_svg, num, id_, title, q, srcs, n, units, err, evaluator, sources, notes):
        png, svg = png_svg
        dims = png_dims(png)
        return {"figure_number": num, "id": id_, "title": title, "question": q,
                "png": rel(png), "svg": rel(svg), "png_dpi": DPI,
                "png_pixels": [int(dims[0]), int(dims[1])],
                "source_csv": [rel(CD / s) for s in srcs],
                "n": n, "units": units, "error_bars": err,
                "evaluator_identity": evaluator, "sources": sources,
                "notes": notes}

    recs = [
        finfo(p1, 1, "fig01_inference_chain_optimization_map",
              "Figure 1 — YuE2 ROCm inference chain and optimisation positions",
              "What is the YoUE2 ROCm inference chain and where are the optimisation positions?",
              ["fig01_inference_chain_nodes.csv", "fig01_optimization_positions.csv", "fig01_chain_evidence_facts.csv"],
              {"candidates": 384, "prompts": 192, "stages": 7, "optimisation_positions": 7},
              "schematic; time share = % of client wall; seconds",
              "not applicable — schematic diagram; time shares are exact ledger sums; no interval",
              "n/a — schematic built from F/generation_runs_B.jsonl and F01/F08 v1.6 evidence; no new measurement",
              ["F/generation_runs_B.jsonl", "F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json",
               "F/analysis/f01_v16/F01_B1_SUMMARY.json", "F/analysis/f01_v16/B1_QUANT_VERIFY.json"],
              ["time shares from 384 candidates: ABC 14.52%, Semantic 52.67%, NAR 28.88%, VAE decode 3.77%, VAE write 0.07%, other 0.09%",
               "optimisation positions are labels, not isolated speedup measurements; F10 R/B attribution is separate",
               "attention=flash 384/384 abc+semantic rows; execution=cuda_graph 384/384; sampler=deepselect_step_graph 384/384"]),
        finfo(p5, 5, "fig05_graph_capture_replay_accounting",
              "Figure 5 — HIP Graph capture / replay accounting: warmup-excluded headline",
              "How do the 19 graph-audited requests break down into AR/NAR replays, captures and cache events after excluding the warmup?",
              ["fig05_graph_replay_accounting.csv", "fig05_graph_capture_events.csv", "fig05_graph_accounting_summary.csv"],
              {"requests_all": 19, "requests_excl_warmup": 18, "warmup_requests": 1,
               "ar_replays_all": 43701, "ar_replays_excl_warmup": 42547, "nar_replays_all": 1216,
               "nar_replays_excl_warmup": 1152, "event_count": 45284},
              "counts; percentage not used; warmup-inclusive and warmup-excluded labelled",
              "not applicable — exact counts from 45,284 hook events; no sampling interval",
              "source-level in-worker graph_audit hook (digest c090b684..., worker pid 567494); recomputed from GRAPH_REPLAY_EVENTS.jsonl (sha256 fd94fa63...); not hardware counters/rocprof",
              ["F/analysis/f08_v16/GRAPH_RECOMPUTE_V16.json", "F/GRAPH_REPLAY_EVENTS.jsonl"],
              ["primary = warmup-excluded: 18 requests, 42,547 AR replays (9,687 abc + 50 transition + 32,810 semantic), 1,152 NAR velocity replays",
               "warmup-inclusive totals: 19 requests, 43,701 AR, 1,216 NAR; 1 warmup request f02_warmup.wav",
               "captures: AR 8, NAR velocity-graph 9, recaptures 0, evictions 15; topk 51/51 fused_small_k; cache acquire 8 miss + 9 capture + 21 hit = 38",
               "19/19 AR accounting rows reconciled, per-request end-vs-raw mismatches 0"]),
        finfo(p6, 6, "fig06_int8_h128_quantization_flow",
              "Figure 6 — INT8 H128 fused activation-quantization flow: B0 / B1 / B2 round-path differences",
              "What does the fused INT8 H128 activation-quantization flow look like, and where exactly do the B0/B1/B2 paths round to BF16?",
              ["fig06_h128_flow_steps.csv", "fig06_h128_round_paths.csv", "fig06_h128_dispatch_and_checks.csv"],
              {"capture_calls": 2310, "capture_codes": 6164480, "capture_blocks": 48160,
               "synthetic_cases": 126, "modules": 165, "replay_steps": 9435},
              "diagram + counts; code mismatch (codes); relative L2 (dimensionless)",
              "not applicable — diagram; quoted min/max from JSON; dynamic per-instruction v_dot4 count NOT MEASURED",
              "GPU kernel verification on AMD Radeon RX 7900 XTX (gfx1100), ROCm 10.1.0, torch 2.14.0+rocm10.1.0; independent CPU R_oracle; no LLM/ASR evaluator",
              ["F/analysis/f01_v16/F01_B1_SUMMARY.json", "F/analysis/f01_v16/B1_QUANT_VERIFY.json",
               "F/analysis/f01_v16/B1_GEMV_VERIFY.json", "F/analysis/f01_v16/B1_ISA_VERIFICATION.json",
               "F/analysis/f03_v16/B2_QUANT_VERIFY.json", "F/analysis/f03_v16/B2_SYNTHETIC_MATRIX_VERIFY.json"],
              ["B0: fp32 butterfly -> bf16. B1: fp64 butterfly -> float32 -> bf16 (double round, equals R_exact). B2: fp64 butterfly -> true single RNE from f64 (equals R_oracle).",
               "capture 2,310 calls = 6,164,480 int8 codes = 48,160 blocks; 165 GEMV modules; 16 static v_dot4_i32_i8; not WMMA; dynamic per-instruction count NOT MEASURED",
               "B1 replay 1,028,306 quant launches / 24,000,096 blocks and 1,556,610 GEMV launches / 317,586,176 blocks over 9,434 graph steps; B2 counters identical"]),
        finfo(p7, 7, "fig07_numeric_performance_comparison",
              "Figure 7 — R_legacy / R_exact / R_oracle / B0 / B1 / B2: numeric qualification and performance comparison",
              "Which comparisons pass the frozen numeric gates, and are B1/B2 performance regressions?",
              ["fig07_numeric_comparison.csv", "fig07_dataset_summary.csv", "fig07_forced_replay_comparison.csv",
               "fig07_gemv_comparison.csv", "fig07_performance_interleaved.csv", "fig07_ar_step_performance.csv",
               "fig07_thresholds.csv", "fig07_unmeasured.csv"],
              {"activation_capture_calls": 2310, "activation_capture_codes": 6164480,
               "extended_codes": 24657920, "synthetic_cases": 126, "synthetic_codes": 403968,
               "replay_steps": 9435, "gemv_modules": 165, "interleaved_rounds": 45},
              "gates: probability/dimensionless; latency: us per quantize_act_h128 launch and ms per AR step",
              "interleaved microbench: median with p10–p90 error bars over 45 rounds; numeric gates are deterministic (no CI)",
              "kernel verification harness on AMD Radeon RX 7900 XTX (gfx1100), ROCm 10.1.0, torch 2.14.0+rocm10.1.0 + independent CPU R_oracle; no LLM/ASR evaluator",
              ["F/analysis/f01_v16/F01_B1_SUMMARY.json", "F/analysis/f01_v16/B1_QUANT_VERIFY.json",
               "F/analysis/f01_v16/B1_GEMV_VERIFY.json", "F/analysis/f01_v16/B1_SYNTHETIC_MATRIX_VERIFY.json",
               "F/analysis/f03_v16/B2_QUANT_VERIFY.json", "F/analysis/f03_v16/B2_REPLAY_VS_REXACT.json",
               "F/analysis/f03_v16/B2_SYNTHETIC_MATRIX_VERIFY.json", "F/analysis/f03_v16/B2_MICROBENCH_INTERLEAVED.json",
               "F/analysis/f03_v16/B2_DECISION_INPUT.json", "F/analysis/f02_v16/compare_B0_B1.json"],
              ["12 comparisons on the 2,310-call capture; 4/4 gates PASS for R_exact vs B0, R_exact vs B1, B0 vs B1, R_oracle vs B2 only",
               "No candidate passes both reference semantics: B0/B1 = R_exact (fail R_oracle scale/dequant); B2 = R_oracle (fails R_exact and forced replay)",
               "forced replay 9,435 steps: R_exact vs B1 PASS (1.0 / 0.0); vs B0 FAIL (top1 0.977424, rel L2 max 0.059733); vs B2 FAIL (0.973079 / 0.061319)",
               "GEMV: 165 modules exact agreement 1.0 for B1/B0 vs blockwise ref and B1 vs B0; performance: B2/B1 quant-kernel median ratio 0.985 (K=2048) / 0.939 (K=6144); all ~19.2 ms AR step",
               "NOT MEASURED items (10) in fig07_unmeasured.csv: B2 extended capture/trajectories/GEMV, R_oracle replay, R_legacy replay, dynamic DOT4 count, B1/B2 384-song run, etc."]),
        finfo(p8, 8, "fig08_forced_replay_error_vs_position",
              "Figure 8 — Forced replay error vs token position: R_exact vs B0 on the frozen 9,435-step sequence",
              "How does the forced-replay logit error grow with token position, and where are the first nonzero logit diff and first strict top1 mismatch?",
              ["fig08_forced_replay_per_step.csv", "fig08_forced_replay_window1024.csv",
               "fig08_forced_replay_events.csv", "fig08_forced_replay_summary.csv", "fig08_forced_replay_summary.json"],
              {"steps": 9435, "vocab": 184704, "top1_mismatches": 213, "top1_max_equal_ties": 105, "windows_1024": 10},
              "relative L2 (dimensionless); strict top1 agreement (%)",
              "no sampling CI — deterministic census over 9,435 steps; 1024-step window summaries and frozen threshold lines",
              "deterministic logits comparison (strict canonical np.argmax on full 184,704-vocab float32 row); reference R_exact; no LLM/ASR evaluator",
              ["F/analysis/f02_v16/compare_R_B0.csv", "F/analysis/f02_v16/compare_B0_B1.csv",
               "F/analysis/f02_v16/compare_R_B1.csv", "F/analysis/f02_v16/top1_tie_audit.json"],
              ["n=9,435 steps; strict top1 agreement 0.977424 (213 mismatches), first strict mismatch step 728; first nonzero logit diff step 27",
               "210 is a legacy top_rows/argpartition tie-order artifact with agreement 0.961738 (361 mismatches), NOT a strict top1 divergence",
               "relative L2 mean 0.008169, median 0.006754, P95 0.017641, max 0.059733 at step 1,351; max |Δlogit| 0.796875",
               "tie audit: max-value equal 5,601/9,435; 105 strict mismatches equal-max; tie-aware 0.988553 still <0.99; R_exact vs B1 = 0/1.0 all steps"]),
    ]

    caps = {
        1: ("Figure 1. YuE2 ROCm inference chain (text/lyrics -> ABC -> semantic -> NAR -> VAE -> WAV/FLAC) with seven optimisation positions. "
            "Time shares: n=384 candidates (192 prompts): ABC 14.52%, semantic 52.67%, NAR 28.88%, VAE decode 3.77%, VAE write 0.07%, other 0.09% of 81,364.54 s client wall. Schematic; no isolated speedup claim."),
        5: ("Figure 5. HIP Graph capture/replay accounting from 45,284 hook events (19 instrumented requests = 18 non-warmup + 1 warmup). "
            "Warmup-excluded headline: 18 requests, 42,547 AR replays (ABC 9,687 + transition 50 + semantic 32,810), 1,152 NAR velocity replays; "
            "19/19 accounting rows reconciled; topk 51/51 fused_small_k. Warmup-inclusive: 19 / 43,701 / 1,216. Hook-level evidence (digest c090b684..., worker pid 567494), not hardware counters."),
        6: ("Figure 6. INT8 H128 fused activation-quantization flow: BF16 x[128] -> H128 rotation -> BF16 rounding (B0 fp32 butterfly; B1 fp64 -> f32 -> bf16; "
            "B2 fp64 -> single RNE) -> amax -> fp32 scale=max(amax,1e-8)/127 -> RNE int8 -> int32 dp4a block GEMV -> BF16. "
            "n=2,310 calls / 6,164,480 codes / 48,160 blocks; 165 GEMV modules; 16 static v_dot4_i32_i8."),
        7: ("Figure 7. Numeric qualification and performance for R_legacy / R_exact / R_oracle / B0 / B1 / B2. 2,310-call capture: 4/4 gates pass only "
            "R_exact-B0, R_exact-B1, B0-B1, R_oracle-B2. Forced replay (9,435): B1 PASS (1.0 / 0.0), B0 FAIL (0.977424 / 0.059733), B2 FAIL (0.973079 / 0.061319). "
            "GEMV 165 modules exact 1.0. Interleaved quant-kernel B2/B1 median ratio 0.985 (K2048) / 0.939 (K6144); AR step ~19.2 ms. Unmeasured: fig07_unmeasured.csv."),
        8: ("Figure 8. Forced replay error vs token position (R_exact vs B0, n=9,435 steps): strict top1 0.977424 (213 mismatches), "
            "relative L2 mean 0.008169, P95 0.017641, max 0.059733; first nonzero logit diff step 27, first strict top1 mismatch step 728; "
            "step 210 is a legacy top_rows tie artifact (0.961738 / 361, NOT strict)."),
    }
    cavs = {
        1: "Schematic; optimisation positions are labels, not isolated speedups; time shares exact ledger sums; n=384; no new measurement.",
        5: "Hook-level replay counts (not device counters); warmup excluded from primary and labelled separately; captures/evictions are events, not requests; v1.5 evidence recomputed in v1.6.",
        6: "Diagram; dynamic per-instruction DOT4 count NOT MEASURED; GEMV not WMMA; B0 remains production; B1/B2 NOT ADOPTED; no candidate passes both reference semantics.",
        7: "Frozen thresholds unchanged; numeric gates deterministic; microbench p10-p90 error bars; 10 unmeasured items listed; no candidate passes both R_exact and R_oracle; production B0.",
        8: "Strict canonical np.argmax; 105 equal-max ties; tie-aware 0.988553 still <0.99; no sampling CI; 1024-step context windows; step 210 is a top_rows/argpartition artifact, not strict top1.",
    }
    for r in recs:
        r["caption"] = caps[r["figure_number"]]
        r["caveat"] = cavs[r["figure_number"]]

    new_inputs = [
        "analysis/f01_v16/F01_B1_SUMMARY.json", "analysis/f01_v16/B1_QUANT_VERIFY.json",
        "analysis/f01_v16/B1_GEMV_VERIFY.json", "analysis/f01_v16/B1_SYNTHETIC_MATRIX_VERIFY.json",
        "analysis/f01_v16/B1_ISA_VERIFICATION.json",
        "analysis/f03_v16/B2_QUANT_VERIFY.json", "analysis/f03_v16/B2_REPLAY_VS_REXACT.json",
        "analysis/f03_v16/B2_SYNTHETIC_MATRIX_VERIFY.json", "analysis/f03_v16/B2_MICROBENCH_INTERLEAVED.json",
        "analysis/f03_v16/B2_DECISION_INPUT.json", "analysis/f08_v16/GRAPH_RECOMPUTE_V16.json",
        "analysis/f02_v16/compare_R_B0.csv", "analysis/f02_v16/compare_B0_B1.csv",
        "analysis/f02_v16/compare_R_B1.csv", "analysis/f02_v16/compare_R_B0.json",
        "analysis/f02_v16/compare_B0_B1.json", "analysis/f02_v16/compare_R_B1.json",
        "analysis/f02_v16/top1_tie_audit.json", "GRAPH_REPLAY_EVENTS.jsonl",
    ]
    new_input_hashes = {p: sha256(F / p) for p in new_inputs if (F / p).exists()}

    write_round2_readme(new_input_hashes, d5, d6, d7, d8)

    rv = {
        "round2_inputs_hashed": len(new_input_hashes),
        "numeric_rows": len(d7["numeric"]),
        "numeric_datasets": sorted(set(x["dataset"] for x in d7["numeric"])),
        "unmeasured_rows": len(d7["unmeasured"]),
        "graph_event_count": graph["event_count"],
        "graph_ar_all": graph["counts"]["ar_replays_all"],
        "graph_ar_excl_warmup": graph["counts"]["ar_replays_excl_warmup"],
        "graph_nar_all": graph["counts"]["nar_replays_all"],
        "graph_nar_excl_warmup": graph["counts"]["nar_replays_excl_warmup"],
        "graph_ar_accounting_reconciled": graph["counts"]["ar_accounting_reconciled"],
        "graph_per_request_end_vs_raw_mismatches": len(graph["per_request_end_vs_raw_mismatches"]),
        "compare_rows": len(rb0_csv),
        "compare_top1_mismatch_count": int(round(9435 * (1 - rb0_json["summary"]["top1_agreement"]))),
        "first_nonzero_logit_diff": rb0_json["first_nonzero_logit_diff"],
        "first_strict_top1_mismatch": rb0_json["first_top1_divergence"],
        "tie_audit_schema": tie_audit.get("schema"),
        "tie_audit_sha256": new_input_hashes.get("analysis/f02_v16/top1_tie_audit.json"),
        "wsb_ci_recompute_preserved": True,
    }
    m = update_manifest(recs, new_input_hashes, rv)

    print(json.dumps({
        "status": "F11_MECHANISTIC_FIGURES_COMPLETE",
        "figures_added": [1, 5, 6, 7, 8],
        "manifest_figures": [x["figure_number"] for x in m["figures"]],
        "manifest_n_files": len(m["files"]),
        "manifest_sha256": sha256(HERE / "FIGURES_MANIFEST.json"),
        "numeric_rows": len(d7["numeric"]),
        "unmeasured_rows": len(d7["unmeasured"]),
        "elapsed_seconds": round(time.time() - t0, 1),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
