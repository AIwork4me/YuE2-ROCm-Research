#!/usr/bin/env python3
"""Build E/INT8_NUMERICS_BEFORE_AFTER.json from the verified numeric outputs."""
import json
from pathlib import Path

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
A = E / "analysis" / "f04"
base = json.loads((A / "baseline_repro.json").read_text())
corr = json.loads((A / "corrected_reference_verify.json").read_text())
mech = json.loads((A / "mechanism_summary.json").read_text())
mech2 = json.loads((A / "mechanism_summary2.json").read_text()) if (A / "mechanism_summary2.json").exists() else None
ext = json.loads((A / "extended_verify_partial_from_log.json").read_text())
frep = json.loads((E / "FORCED_REPLAY_R_B.json").read_text())


def m(s):
    r = s["real_activation_summary"]
    return {"captured_linear_calls": s["captured_linear_calls"],
            "distinct_modules": s["distinct_modules"], "K_values": s["K_values"],
            "total_codes": r["total_codes"], "total_code_mismatches": r["total_code_mismatches"],
            "code_exact_agreement": r["code_exact_agreement"],
            "scale_max_rel_diff": r["scale_max_rel_diff"],
            "dequant_relative_l2_max": r["dequant_relative_l2_max"],
            "code_max_abs_diff": r["code_max_abs_diff"], "by_K": r["by_K"]}


g = corr["gemv_same_quant_input"]
th = json.loads(Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json").read_text())["thresholds"]

out = {
    "schema": "yue2-qual-v15-int8-numerics-before-after/1",
    "campaign": "YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION",
    "generated_utc": "2026-12-27T06:56:00+08:00",
    "thresholds_source": "execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json sha256 c5624b4910beb15123f66f4d60a665970f5d877e9d8b3e19fea7e7d4ada1bfd2 (unchanged)",
    "thresholds": th,
    "baseline_old_reference_v14": {
        "arm": "B0 fused kernel vs v1.4 (original) Python reference arithmetic (bf16 matmul rotation + scalar amax/127 lowering)",
        "evidence": "analysis/f04/baseline_repro.json (fresh v1.5 reproduction, same arguments as v1.4)",
        "metrics": m(base),
        "tolerance_check": base["tolerance_check"],
        "verdict": "FAIL — dequant_relative_l2_max 0.0015184577787294984 > 1e-4 (all other kernel_tolerance items PASS)",
        "inherited_v14_evidence": "execution-v1.4/.../evidence/performance/activation_numerics.json (read-only, not modified)",
    },
    "root_cause": {
        "summary": "no kernel arithmetic bug: 668 code mismatches are reference-side rounding artifacts; 651 scale-only, 17 rotation, 0 unexplained",
        "total": mech["total"],
        "sim_totals": mech["sim_totals"],
        "block_level": mech2["total"] if mech2 else None,
        "mechanism": "old torch scalar amax/127 is lowered to amax*float32(1/127) (1-ulp scale, 2319/48160 blocks) -> 651 flips; old bf16-matmul rotation differs from the exact fp64 Hadamard transform (416/6,164,480 bf16 values) while the fused butterfly differs at only 7 -> 17 flips. exact rotation + true division -> 0 mismatches.",
    },
    "corrected_reference_v15_exact": {
        "definition": "bf16 input -> fp64 normalized Sylvester-Hadamard (same bf16 coefficient matrix) -> one RNE bf16 round -> amax -> correctly-rounded fp32 max(amax,1e-8)/127 -> RNE round-half-even -> clamp [-127,127]",
        "prereg": "analysis/f04/REFERENCE_CORRECTION_PREREG.md",
        "evidence": "analysis/f04/corrected_reference_verify.json (original 2310-call capture, same verify script, patched reference only)",
        "metrics": m(corr),
        "tolerance_check": corr["tolerance_check"],
        "edge_tests": corr["edge_tests"],
        "gemv_same_quant_input": {k: g[k] for k in ("modules_checked", "exact_agreement_min", "exact_agreement_mean",
                                                    "max_abs_diff_max", "relative_l2_max", "by_K")},
        "verdict": "PASS under corrected reference (six kernel_tolerance items)" if all(corr["tolerance_check"].values()) else "FAIL under corrected reference",
    },
    "kernel_change": {
        "production_kernel_changed": False,
        "b0_kernel_sha256": "07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a",
        "extension_version": "12c4e7fc6b19df56",
        "reference_patch": "E/patches/reference_quant_exact_v15.patch; E/KERNEL_PATCH.diff (no kernel change)",
        "reference_switch": "SGLANG_YUE2_INT8_QUANT_REF=exact (default) | legacy; quant_dispatch.quant_ref",
        "b0_int8_h128_sha256": "55bf56014f2a4a7ae261a5828e6791545b4931f25d7d7bfcaa40f43ffe3bbc88",
        "b1_int8_h128_sha256": "27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5",
    },
    "extended_verification_partial": {
        "status": ext["status"],
        "source": ext["source"],
        "trajectories": ext["trajectories"],
        "trajectory_total": ext["trajectory_total"],
        "combined_with_original_2310": ext["combined_with_original_2310"],
        "gaps": ext["gaps"],
        "note": "the one corrected-reference mismatch is in zh_short (B_p031_c0); its module/element/dequant are unmeasured because the fixed rerun did not get the GPU lock.",
    },
    "b1_candidate_attempt": {
        "status": "attempted_not_completed",
        "what": "isolated fp64-butterfly kernel copy analysis/f04/csrc/block_int8_gemv_b1.cu (sha256 f4036ff9...), separate module yue2_int8_block_gemv_b1_f04; NOT production csrc; no production kernel change",
        "blocked_by": "GPU lock queue: b1 chain (extended rerun + B1 verify + B1 replay) queued 22:43Z, never acquired; waiter terminated 22:54Z by lead queue reorder; time-box expired",
        "measured": None,
        "verdict": "no B1 numbers -> no B1 claim; cannot know whether B1 would close the residual forced-replay divergence",
    },
    "forced_replay_R_B": {"verdict": frep["verdict"], "thresholds": frep["thresholds"],
                            "top1_match_rate": frep["R_B"]["top1_match_rate"],
                            "relative_l2_max": frep["R_B"]["relative_l2_max"],
                            "relative_l2_median": frep["R_B"]["relative_l2_median"],
                            "first_top1_divergence": frep["R_B"].get("first_top1_divergence"),
                            "steps": frep["R_B"].get("steps"),
                            "old_R_comparisons": {
                                "R_old_vs_B": {k: frep["old_reference_comparisons"]["R_old_vs_B"].get(k) for k in ("top1_match_rate", "relative_l2_max", "first_top1_divergence")},
                                "R_old_vs_R": {k: frep["old_reference_comparisons"]["R_old_vs_R"].get(k) for k in ("top1_match_rate", "relative_l2_max", "first_top1_divergence")}}},
    "overall": {
        "original_reference_comparison_FAIL_retained": True,
        "corrected_reference_activation_2310_PASS": bool(all(corr["tolerance_check"].values())),
        "extended_corrected_reference_mismatch": "1 / 24,657,920 codes (agreement 0.999999959)",
        "forced_replay_corrected_reference_FAIL": True,
        "F04_gate_verdict": "FAIL (original thresholds unchanged; forced-replay fails and the old-reference comparison fails)",
        "thresholds_changed": False,
        "production_kernel_changed": False,
        "lossless_claim": None,
        "note": "A tolerance pass is not a lossless claim. INT8 vs BF16 quality is not claimed from these reference-comparison numbers. The corrected-reference activation-level PASS (2310 calls) does not lift the F04 gate while forced replay fails.",
    },
}
(E / "INT8_NUMERICS_BEFORE_AFTER.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote INT8_NUMERICS_BEFORE_AFTER.json; corrected tolerance:", corr["tolerance_check"])
