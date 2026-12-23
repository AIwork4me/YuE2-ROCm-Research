#!/usr/bin/env python3
"""Assemble R2 performance report from measured evidence only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[1]


def read_json(p, default=None):
    return json.loads(p.read_text()) if p.is_file() else default


def read_jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def read_csv(p):
    return list(csv.DictReader(p.open())) if p.is_file() else []


def ratio_block(t_a, t_b, label="", bootstrap_n=20000, seed=74074, independent_note=""):
    if not t_a or not t_b or len(t_a) != len(t_b):
        return None
    a = np.asarray(t_a, dtype=float); b = np.asarray(t_b, dtype=float)
    r = a / b
    med = float(np.median(a)); medb = float(np.median(b))
    rng = np.random.default_rng(seed)
    boot = []
    n = len(a)
    for _ in range(bootstrap_n):
        idx = rng.integers(0, n, size=n)
        boot.append(float(a[idx].sum() / b[idx].sum()))
    boot = np.asarray(boot)
    out = {
        "label": label, "n_pairs": n,
        "A_median_s": med, "B_median_s": medb,
        "A_sum_s": float(a.sum()), "B_sum_s": float(b.sum()),
        "ratio_median_of_paired_ratios": float(np.median(r)),
        "ratio_sum_A_over_sum_B": float(a.sum() / b.sum()),
        "ratio_of_medians": med / medb if medb else None,
        "speedup_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "time_reduction_pct_sum": 100.0 * (1.0 - b.sum() / a.sum()),
        "absolute_saved_s_sum": float(a.sum() - b.sum()),
        "bootstrap_n": bootstrap_n, "note": independent_note,
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--out", type=Path, default=Q / "evidence/performance/r2_performance_report.json")
    args = ap.parse_args()
    root = args.root
    mech = read_json(root / "evidence/performance/mechanism_summary.json", {})
    layer = read_json(root / "evidence/performance/layer_bench.json", {})
    wmma = read_json(root / "evidence/isa/wmma_probe.json", {})
    runs = read_jsonl(root / "evidence/generation/runs.jsonl")
    report = {
        "schema": "yue2-qual-r2-performance-report/1",
        "scope": "ROCm internal W7900D comparison: A=BF16 JIT, R=INT8 delta+Python activation quant, B=INT8 delta+fused HIP activation quant",
        "definitions": {
            "speedup": "T_A / T_B",
            "time_reduction_pct": "100*(1-T_B/T_A)",
            "saved_seconds": "T_A - T_B",
            "primary": "A/B; R/B isolates fused activation quantization",
        },
        "single_kernel": {}, "full_linear": {}, "ar_stage": {},
        "end_to_end": {}, "full_song": {}, "full_wsb": {},
    }
    # Controlled same-shape layer benchmarks
    if layer and layer.get("shapes"):
        rows = []
        for s in layer["shapes"]:
            t = s["timings"]
            A = t["A_bf16_single_gemv_kernel"]["median_us"]
            B = t["B_dot4_single_gemv_kernel_prepacked"]["median_us"]
            Rfull = t["R_int8_python_quant_linear_full"]["median_us"]
            Bfull = t["B_int8_fused_quant_linear_full"]["median_us"]
            Afull = t["A_bf16_linear_full"]["median_us"]
            rows.append({
                "label": s["label"], "N": s["N"], "K": s["K"],
                "bf16_gemv_us": A, "int8_dot4_gemv_us": B,
                "single_kernel_speedup_A_over_B": A / B,
                "single_kernel_time_reduction_pct": 100.0 * (1.0 - B / A),
                "single_kernel_saved_us": A - B,
                "A_full_linear_us": Afull, "R_full_linear_us": Rfull,
                "B_full_linear_us": Bfull,
                "full_linear_A_over_B": Afull / Bfull,
                "full_linear_A_over_R": Afull / Rfull,
                "full_linear_R_over_B": Rfull / Bfull,
                "full_linear_A_over_B_time_reduction_pct": 100.0 * (1.0 - Bfull / Afull),
                "full_linear_saved_us_A_minus_B": Afull - Bfull,
                "numerics": s["numerics"],
            })
        report["single_kernel"] = {
            "source": "evidence/performance/layer_bench.json",
            "rows": rows,
            "wmma_vs_dot4": [
                {"label": r["label"], "N": r["N"], "K": r["K"],
                 "dot4_us": r["timings"]["dot4_gemv_prepacked"]["median_us"],
                 "wmma_padded_m1_us": r["timings"]["wmma_gemv_padded_m1"]["median_us"],
                 "dot4_over_wmma": r["ratios"]["single_kernel_dot4_over_wmma"],
                 "wmma_time_increase_pct": r["ratios"]["single_kernel_wmma_time_increase_pct"],
                 "wasted_compute_fraction_m1": r["wasted_compute_fraction_m1"]}
                for r in (wmma.get("real_shapes") or [])],
            "wmma_signed_correctness": (wmma.get("signed_int8_wmma") or {}).get("all_exact"),
            "note": "BF16 vs INT8 DOT4 uses same N/K and deployed extensions; WMMA is isolated padded M=1 experiment.",
        }
        report["full_linear"] = {
            "source": "evidence/performance/layer_bench.json",
            "by_shape": rows,
            "method": "A=bf16 GEMV; R=Python H128 rotate/quant + DOT4 GEMV; B=fused quant kernel + DOT4 GEMV; includes allocation and launch overhead of wrapper.",
        }
    # Mechanism groups (fixed trajectory short and natural full-budget)
    if mech:
        groups_out = {}
        for group, g in mech.get("groups", {}).items():
            if not all(a in g for a in ("A", "R", "B")):
                continue
            # pair rows by spec_id for AR and server inference
            by_spec = {}
            for r in read_jsonl(root / "evidence/performance/mechanism_runs.jsonl"):
                if r.get("group") == group and r.get("arm") in ("A", "R", "B"):
                    by_spec.setdefault(r["spec_id"], {})[r["arm"]] = r
            full = [v for v in by_spec.values() if all(a in v for a in ("A", "R", "B"))]
            gblock = {"n_specs_3arm_paired": len(full)}
            for metric_key, key in (("server_inference_s", "end_to_end"),
                                    ("ar_total_seconds", "ar")):
                A = [v["A"][metric_key] for v in full]
                R = [v["R"][metric_key] for v in full]
                B = [v["B"][metric_key] for v in full]
                gblock[key] = {
                    "A_over_R": ratio_block(A, R, f"{group} A/R"),
                    "R_over_B": ratio_block(R, B, f"{group} R/B"),
                    "A_over_B": ratio_block(A, B, f"{group} A/B"),
                }
            # stage medians raw seconds
            gblock["stage_medians_s"] = {}
            for arm in ("A", "R", "B"):
                md = g[arm]["metrics"]
                gblock["stage_medians_s"][arm] = {
                    "server": md["server_inference_s"]["median"],
                    "ar": md["ar_total_seconds"]["median"],
                    "abc": md["abc_seconds"]["median"],
                    "semantic": md["semantic_seconds"]["median"],
                    "nar": md["nar_seconds"]["median"],
                    "vae": md["vae_decode_seconds"]["median"],
                    "client": md["client_wall_s"]["median"],
                    "rtf_sum": g[arm].get("rtf_sum"),
                    "audio_s_mean": (md.get("audio_seconds") or {}).get("mean"),
                }
            groups_out[group] = gblock
        report["ar_stage"] = {g: {k: v.get("ar") for k in ("ar_stage",)} if False else v.get("ar")
                              for g, v in groups_out.items()}
        report["end_to_end"] = {
            "groups": {g: {"end_to_end": v.get("end_to_end"),
                           "stage_medians_s": v.get("stage_medians_s")}
                       for g, v in groups_out.items()},
            "A_over_B": (groups_out.get("main_ode32_1024", {}).get("end_to_end", {})
                         .get("A_over_B", {}).get("ratio_sum_A_over_sum_B")),
            "R_over_B": (groups_out.get("main_ode32_1024", {}).get("end_to_end", {})
                         .get("R_over_B", {}).get("ratio_sum_A_over_sum_B")),
            "A_over_R": (groups_out.get("main_ode32_1024", {}).get("end_to_end", {})
                         .get("A_over_R", {}).get("ratio_sum_A_over_sum_B")),
            "confirmation_batch": "pending full independent 93-slot confirmation; historical 93 have documented arm-group ordering",
        }
    # Full songs from generated WSB candidates (paired by prompt+candidate)
    pairmap = {}
    for r in runs:
        pairmap.setdefault((int(r["prompt_index"]), int(r["candidate_index"])), {})[r["arm"]] = r
    pairs = {k: v for k, v in pairmap.items() if set(v) == {"A", "B"}}
    def audio_s(rec):
        return (rec.get("audio") or {}).get("frames", 0) / 48000.0
    if pairs:
        keys = sorted(pairs)
        A = [pairs[k]["A"]["server_inference_s"] for k in keys]
        B = [pairs[k]["B"]["server_inference_s"] for k in keys]
        Ac = [pairs[k]["A"]["client_wall_s"] for k in keys]
        Bc = [pairs[k]["B"]["client_wall_s"] for k in keys]
        audA = [audio_s(pairs[k]["A"]) for k in keys]
        audB = [audio_s(pairs[k]["B"]) for k in keys]
        def bootstrap_paired(fn, n=20000, seed=74074):
            rng = np.random.default_rng(seed)
            nn = len(keys)
            # stratified by language is unavailable in this public row; resample paired input slots
            vals = []
            for _ in range(n):
                idx = rng.integers(0, nn, size=nn)
                vals.append(fn(idx))
            return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        rtfA = sum(A) / sum(audA) if sum(audA) else None
        rtfB = sum(B) / sum(audB) if sum(audB) else None
        block = {
            "n_pairs": len(keys), "planned_pairs": 384,
            "status": "COMPLETE" if len(keys) == 384 else "PARTIAL",
            "server_seconds_sum_A": sum(A), "server_seconds_sum_B": sum(B),
            "audio_seconds_sum_A": sum(audA), "audio_seconds_sum_B": sum(audB),
            "rtf_sum_A": rtfA, "rtf_sum_B": rtfB,
            "speedup_sum_server": sum(A) / sum(B),
            "time_reduction_pct_sum": 100.0 * (1.0 - sum(B) / sum(A)),
            "absolute_saved_s_sum": sum(A) - sum(B),
            "saved_hours_per_384_pairs_projection": (sum(A) - sum(B)) / 3600.0,
            "client_speedup_sum": sum(Ac) / sum(Bc),
            "client_time_reduction_pct": 100.0 * (1.0 - sum(Bc) / sum(Ac)),
            "rtf_ratio_A_over_B": rtfA / rtfB if rtfA and rtfB else None,
            "speedup_ci95_server_sum_ratio": bootstrap_paired(
                lambda idx: np.asarray(A)[idx].sum() / np.asarray(B)[idx].sum()),
            "note": "Paired prompt/candidate rows; arms sample different trajectories/lengths, so paired ratio and RTF are both reported. Bootstrap is paired-slot resampling, not yet language-stratified 192-input full design.",
        }
        report["full_song"] = block
        report["full_wsb"] = {"status": block["status"], "pairs_completed": len(keys),
                              "pairs_planned": 384,
                              "note": "Full 768-slot/384-pair WSB end-to-end acceleration pending completion; no extrapolation claimed as measured."}
    else:
        report["full_song"] = {"status": "PENDING", "n_pairs": 0, "planned_pairs": 384}
        report["full_wsb"] = {"status": "PENDING", "pairs_completed": 0, "pairs_planned": 384}
    # Direct user-facing answer from measured full-length fixed trajectory when full song is partial
    nat = (report.get("end_to_end", {}).get("groups", {})
           .get("natural_ode32_4096", {}).get("end_to_end", {}).get("A_over_B"))
    main = (report.get("end_to_end", {}).get("groups", {})
            .get("main_ode32_1024", {}).get("end_to_end", {}).get("A_over_B"))
    report["user_time_saving_answer"] = {
        "fixed_1024_ode32_main_A_vs_B": main,
        "full_length_natural_4096_A_vs_B": nat,
        "full_song_paired": report.get("full_song"),
        "caveat": "Use fixed-trajectory result for short decode; do not use it as full-song WSB gain. Full WSB 384 pairs remain pending unless status COMPLETE.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(args.out),
                      "A_over_B_main": report.get("end_to_end", {}).get("A_over_B"),
                      "full_song_n": report.get("full_song", {}).get("n_pairs")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
