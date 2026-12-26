#!/usr/bin/env python3
"""Generate blog/CLAIMS.csv and blog/CITATIONS.md pinned to a fixed data commit."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = "AIwork4me/YuE2-ROCm-Research"
PKG_REL = "research/yue2-int8-blog"


def resolve(obj, pointer):
    cur = obj
    for part in pointer.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--data-commit", required=True)
    args = ap.parse_args()
    pkg = Path(args.package).resolve()
    sha = args.data_commit.strip()
    base = f"https://github.com/{REPO}/blob/{sha}/{PKG_REL}"
    cache = {}

    def load(rel: str):
        if rel not in cache:
            cache[rel] = json.loads((pkg / rel).read_text(encoding="utf-8"))
        return cache[rel]

    claims = []

    def add(cid, category, statement, rel, pointer, unit="", notes=""):
        raw = resolve(load(rel), pointer)
        if isinstance(raw, bool):
            value = str(raw)
        elif isinstance(raw, float):
            value = f"{raw:.6g}" if abs(raw) < 1e-4 and raw != 0 else f"{raw:.6f}".rstrip("0").rstrip(".")
        else:
            value = str(raw)
        claims.append({
            "claim_id": cid,
            "category": category,
            "statement": statement,
            "claim_value": value,
            "unit": unit,
            "evidence_file": rel,
            "evidence_pointer": pointer,
            "evidence_commit": sha,
            "github_permalink": f"{base}/{rel}",
            "recompute_or_verify": f"scripts/verify_public_package.py resolves {pointer} in {rel}",
            "notes": notes,
        })

    AUDIT = "evidence/phase0/formal_execution_audit.json"
    PREREG = "protocol/PREREGISTRATION.json"
    MODEL = "protocol/model_manifest.json"
    ENV = "evidence/phase0/environment.json"
    MEM = "evidence/phase0/memory_baseline.json"
    LOAD = "evidence/kernel/int8_load_verification.json"
    KM = "evidence/kernel/kernel_microbench.json"
    TR8 = "evidence/kernel/trace_summary_int8.json"
    TRB = "evidence/kernel/trace_summary_bf16.json"
    TRM8 = "evidence/kernel/trace_meta_int8.json"
    RP = "evidence/kernel/rocprof_summary_int8.json"
    PERF = "evidence/formal/performance_summary.json"
    QUAL = "evidence/quality/quality_summary.json"
    FS = "evidence/quality/full_song_diagnostics.json"
    AB = "evidence/ablations/ablation_summary.json"
    VAE = "evidence/ablations/vae_miopen_summary.json"
    NFS = "evidence/phase0/nfs_validation.json"

    # Protocol / execution audit
    add("C001", "protocol", "Pre-registered formal request count", PREREG, "design.formal_requests_total", "requests")
    add("C002", "protocol", "Pre-registered paired specification count", PREREG, "design.paired_specs", "specs")
    add("C003", "audit", "Formal successful requests total", AUDIT, "formal_success_total", "requests")
    add("C004", "audit", "Formal successful BF16 requests", AUDIT, "formal_success_by_variant.bf16", "requests")
    add("C005", "audit", "Formal successful INT8 requests", AUDIT, "formal_success_by_variant.int8", "requests")
    add("C006", "audit", "Formal retries used", AUDIT, "formal_retries_used", "retries")
    add("C007", "audit", "Paired specifications present in both variants", AUDIT, "paired_specs_present", "specs")
    add("C008", "audit", "Early EOS formal requests total", PERF, "eos.early_eos_total", "requests")
    add("C009", "audit", "Early EOS BF16 formal requests", AUDIT, "early_eos_formal.bf16", "requests")
    add("C010", "audit", "Early EOS INT8 formal requests", AUDIT, "early_eos_formal.int8", "requests")
    add("C011", "audit", "Excluded accidental records from runner bug (archived, not counted)", AUDIT, "excluded_records.count", "records")
    add("C012", "audit", "Warmup requests excluded from formal count (per variant)", AUDIT, "warmup_rows.bf16", "requests")

    # Environment / model / load
    add("C020", "environment", "GPU architecture", ENV, "gpu_gcn_arch", "")
    add("C021", "environment", "PyTorch version", ENV, "torch", "")
    add("C022", "environment", "Base model file bytes", MODEL, "files.base_model.bytes", "bytes")
    add("C023", "environment", "VAE model file bytes", MODEL, "files.vae.bytes", "bytes")
    add("C024", "environment", "INT8 delta file bytes", MODEL, "files.int8_delta.bytes", "bytes")
    add("C030", "model_load", "INT8 checkpoint load verification verdict", LOAD, "verdict", "")
    add("C031", "model_load", "Quantized INT8 modules loaded", LOAD, "quantized_modules_count", "modules")
    add("C032", "model_load", "INT8 weight tensors", LOAD, "weight_int8_tensors", "tensors")
    add("C033", "model_load", "INT8 scale tensors", LOAD, "weight_scale_tensors", "tensors")
    add("C034", "model_load", "Total delta keys", LOAD, "total_keys", "tensors")
    add("C035", "model_load", "lm_head dtype", LOAD, "lm_head_weight_dtype", "")
    add("C036", "model_load", "Keep-BF16 down layers verified", LOAD, "down_keep_verified", "")
    add("C037", "model_load", "NAR untouched by INT8 patch", LOAD, "nar_untouched", "")

    # Kernel correctness/microbench
    add("C040", "kernel", "INT8 GEMV q/o speedup vs BF16 JIT GEMV", KM, "gemv_shapes.0.speedup_int8_vs_jit_gemv", "x")
    add("C041", "kernel", "INT8 GEMV q/o speedup vs BF16 F.linear", KM, "gemv_shapes.0.speedup_int8_vs_f_linear", "x")
    add("C042", "kernel", "INT8 GEMV lm_head speedup vs BF16 JIT GEMV", KM, "gemv_shapes.4.speedup_int8_vs_jit_gemv", "x")
    add("C043", "kernel", "INT8 GEMV lm_head speedup vs BF16 F.linear", KM, "gemv_shapes.4.speedup_int8_vs_f_linear", "x")
    add("C044", "kernel", "INT8 dequant reference relative L2 q/o", KM, "gemv_shapes.0.dequant_ref_rel_l2", "relative L2")
    add("C045", "kernel", "Fused activation quant speedup K=2048", KM, "activation_quant.0.speedup", "x")
    add("C046", "kernel", "Fused activation quant wall time K=2048", KM, "activation_quant.0.fused_kernel_us", "us")
    add("C047", "kernel", "Fused activation quant int8 element equality K=2048", KM, "activation_quant.0.int8_elements_equal_fraction", "fraction")
    add("C048", "kernel", "Fused activation quant int8 element equality K=6144", KM, "activation_quant.1.int8_elements_equal_fraction", "fraction")
    add("C049", "kernel", "Fused quant kernel average device time", KM, "kernel_profile.quantize_act_h128_kernel_avg_us", "us")
    add("C050", "kernel", "Flash Float topk adapter speedup on vocab shape", KM, "topk.speedup", "x")
    add("C051", "kernel", "Flash Float topk exact index match", KM, "topk.indices_exact_match", "")
    add("C052", "kernel", "INT8 GEMV launches in 4-step profiled decode", TR8, "int8_gemv_launches", "launches")
    add("C053", "kernel", "INT8 quant kernel launches in 4-step profiled decode", TR8, "int8_quant_launches", "launches")
    add("C054", "kernel", "BF16 GEMV launches in 4-step BF16 trace", TRB, "bf16_gemv_launches", "launches")
    add("C055", "kernel", "INT8 GEMV launches in BF16 trace", TRB, "int8_gemv_launches", "launches")
    add("C056", "kernel", "INT8 quant launches in BF16 trace", TRB, "int8_quant_launches", "launches")
    add("C057", "kernel", "Profiled decode steps in trace", TRM8, "decode_steps_profiled", "steps")
    add("C058", "kernel", "rocprofv3 kernel dispatches", RP, "kernel_dispatch_count", "dispatches")
    add("C059", "kernel", "rocprofv3 INT8 GEMV launches", RP, "gemv_int8_block_kernel_launches", "launches")
    add("C060", "kernel", "rocprofv3 INT8 quant launches", RP, "quantize_act_h128_kernel_launches", "launches")

    # Formal 40.96s results
    add("C100", "formal_40s", "40.96s ODE2 BF16 server mean", PERF, "full_40s.short_ode2.bf16.metrics.server_inference_s.mean", "s")
    add("C101", "formal_40s", "40.96s ODE2 INT8 server mean", PERF, "full_40s.short_ode2.int8.metrics.server_inference_s.mean", "s")
    add("C102", "formal_40s", "40.96s ODE2 BF16 sample count", PERF, "full_40s.short_ode2.bf16.n", "requests")
    add("C103", "formal_40s", "40.96s ODE2 INT8 sample count", PERF, "full_40s.short_ode2.int8.n", "requests")
    add("C104", "formal_40s", "40.96s ODE2 BF16/INT8 mean server ratio", PERF, "full_40s.short_ode2.ratio_bf16_mean_over_int8_mean.server_inference_s", "x")
    add("C105", "formal_40s", "40.96s ODE2 BF16 client wall mean", PERF, "full_40s.short_ode2.bf16.metrics.client_wall_s.mean", "s")
    add("C106", "formal_40s", "40.96s ODE2 INT8 client wall mean", PERF, "full_40s.short_ode2.int8.metrics.client_wall_s.mean", "s")
    add("C107", "formal_40s", "40.96s ODE2 BF16 AR mean", PERF, "full_40s.short_ode2.bf16.metrics.ar_total_seconds.mean", "s")
    add("C108", "formal_40s", "40.96s ODE2 INT8 AR mean", PERF, "full_40s.short_ode2.int8.metrics.ar_total_seconds.mean", "s")
    add("C109", "formal_40s", "40.96s ODE2 BF16 NAR mean", PERF, "full_40s.short_ode2.bf16.metrics.nar_seconds.mean", "s")
    add("C110", "formal_40s", "40.96s ODE2 INT8 NAR mean", PERF, "full_40s.short_ode2.int8.metrics.nar_seconds.mean", "s")
    add("C111", "formal_40s", "40.96s ODE2 BF16 VAE mean", PERF, "full_40s.short_ode2.bf16.metrics.vae_seconds.mean", "s")
    add("C112", "formal_40s", "40.96s ODE2 INT8 VAE mean", PERF, "full_40s.short_ode2.int8.metrics.vae_seconds.mean", "s")
    add("C113", "formal_40s", "40.96s ODE2 BF16 server RTF mean", PERF, "full_40s.short_ode2.bf16.metrics.rtf_server.mean", "ratio")
    add("C114", "formal_40s", "40.96s ODE2 INT8 server RTF mean", PERF, "full_40s.short_ode2.int8.metrics.rtf_server.mean", "ratio")
    add("C115", "formal_40s", "40.96s ODE2 BF16 ABC mean", PERF, "full_40s.short_ode2.bf16.metrics.abc_seconds.mean", "s")
    add("C116", "formal_40s", "40.96s ODE2 INT8 ABC mean", PERF, "full_40s.short_ode2.int8.metrics.abc_seconds.mean", "s")
    add("C117", "formal_40s", "40.96s ODE2 BF16 semantic mean", PERF, "full_40s.short_ode2.bf16.metrics.semantic_seconds.mean", "s")
    add("C118", "formal_40s", "40.96s ODE2 INT8 semantic mean", PERF, "full_40s.short_ode2.int8.metrics.semantic_seconds.mean", "s")
    add("C120", "formal_40s", "40.96s ODE32 BF16 server mean", PERF, "full_40s.short_ode32.bf16.metrics.server_inference_s.mean", "s")
    add("C121", "formal_40s", "40.96s ODE32 INT8 server mean", PERF, "full_40s.short_ode32.int8.metrics.server_inference_s.mean", "s")
    add("C122", "formal_40s", "40.96s ODE32 BF16/INT8 mean server ratio", PERF, "full_40s.short_ode32.ratio_bf16_mean_over_int8_mean.server_inference_s", "x")
    add("C123", "formal_40s", "40.96s ODE32 BF16 client wall mean", PERF, "full_40s.short_ode32.bf16.metrics.client_wall_s.mean", "s")
    add("C124", "formal_40s", "40.96s ODE32 INT8 client wall mean", PERF, "full_40s.short_ode32.int8.metrics.client_wall_s.mean", "s")
    add("C125", "formal_40s", "40.96s ODE32 BF16 AR mean", PERF, "full_40s.short_ode32.bf16.metrics.ar_total_seconds.mean", "s")
    add("C126", "formal_40s", "40.96s ODE32 INT8 AR mean", PERF, "full_40s.short_ode32.int8.metrics.ar_total_seconds.mean", "s")
    add("C127", "formal_40s", "40.96s ODE32 BF16 NAR mean", PERF, "full_40s.short_ode32.bf16.metrics.nar_seconds.mean", "s")
    add("C128", "formal_40s", "40.96s ODE32 INT8 NAR mean", PERF, "full_40s.short_ode32.int8.metrics.nar_seconds.mean", "s")
    add("C129", "formal_40s", "40.96s ODE32 BF16 VAE mean", PERF, "full_40s.short_ode32.bf16.metrics.vae_seconds.mean", "s")
    add("C130", "formal_40s", "40.96s ODE32 INT8 VAE mean", PERF, "full_40s.short_ode32.int8.metrics.vae_seconds.mean", "s")
    add("C131", "formal_40s", "40.96s ODE32 BF16 RTF mean", PERF, "full_40s.short_ode32.bf16.metrics.rtf_server.mean", "ratio")
    add("C132", "formal_40s", "40.96s ODE32 INT8 RTF mean", PERF, "full_40s.short_ode32.int8.metrics.rtf_server.mean", "ratio")
    add("C133", "formal_40s", "40.96s paired median BF16/INT8 server ratio", PERF, "full_40s.paired.metrics.server_inference_s.ratio_bf16_over_int8.median", "x")
    add("C134", "formal_40s", "40.96s paired median BF16/INT8 AR ratio", PERF, "full_40s.paired.metrics.ar_total_seconds.ratio_bf16_over_int8.median", "x")
    add("C135", "formal_40s", "40.96s paired median BF16/INT8 semantic ratio", PERF, "full_40s.paired.metrics.semantic_seconds.ratio_bf16_over_int8.median", "x")
    add("C136", "formal_40s", "40.96s paired median BF16/INT8 ABC ratio", PERF, "full_40s.paired.metrics.abc_seconds.ratio_bf16_over_int8.median", "x")
    add("C137", "formal_40s", "40.96s paired median BF16/INT8 NAR ratio", PERF, "full_40s.paired.metrics.nar_seconds.ratio_bf16_over_int8.median", "x")
    add("C138", "formal_40s", "40.96s paired median BF16/INT8 VAE ratio", PERF, "full_40s.paired.metrics.vae_seconds.ratio_bf16_over_int8.median", "x")
    add("C139", "formal_40s", "40.96s paired median BF16/INT8 RTF ratio", PERF, "full_40s.paired.metrics.rtf_server.ratio_bf16_over_int8.median", "x")
    add("C140", "formal_40s", "40.96s paired median BF16/INT8 client ratio", PERF, "full_40s.paired.metrics.client_wall_s.ratio_bf16_over_int8.median", "x")
    add("C141", "formal_40s", "Full-40.96s BF16 torch peak mean", MEM, "full40s_torch_peak_mean_mb.bf16", "MB")
    add("C142", "formal_40s", "Full-40.96s INT8 torch peak mean", MEM, "full40s_torch_peak_mean_mb.int8", "MB")
    add("C143", "formal_40s", "Full-40.96s BF16 board peak mean", MEM, "full40s_board_vram_peak_mean_gib.bf16", "GiB")
    add("C144", "formal_40s", "Full-40.96s INT8 board peak mean", MEM, "full40s_board_vram_peak_mean_gib.int8", "GiB")

    # Long / full song
    add("C150", "long_song", "2048-token ODE32 EN BF16 server mean", PERF, "groups.long2048_ode32_en.bf16.metrics.server_inference_s.mean", "s")
    add("C151", "long_song", "2048-token ODE32 EN INT8 server mean", PERF, "groups.long2048_ode32_en.int8.metrics.server_inference_s.mean", "s")
    add("C152", "long_song", "2048-token ODE32 ZH BF16 server mean", PERF, "groups.long2048_ode32_zh.bf16.metrics.server_inference_s.mean", "s")
    add("C153", "long_song", "2048-token ODE32 ZH INT8 server mean", PERF, "groups.long2048_ode32_zh.int8.metrics.server_inference_s.mean", "s")
    add("C154", "long_song", "2048-token ODE32 EN BF16 audio mean", PERF, "groups.long2048_ode32_en.bf16.metrics.audio_duration_s.mean", "s")
    add("C155", "long_song", "2048-token ODE32 EN INT8 audio mean", PERF, "groups.long2048_ode32_en.int8.metrics.audio_duration_s.mean", "s")
    add("C156", "full_song", "Full-song EN BF16 audio mean (early EOS)", PERF, "groups.full_ode32_en.bf16.metrics.audio_duration_s.mean", "s")
    add("C157", "full_song", "Full-song EN INT8 audio mean (early EOS)", PERF, "groups.full_ode32_en.int8.metrics.audio_duration_s.mean", "s")
    add("C158", "full_song", "Full-song EN BF16 RTF mean", PERF, "groups.full_ode32_en.bf16.metrics.rtf_server.mean", "ratio")
    add("C159", "full_song", "Full-song EN INT8 RTF mean", PERF, "groups.full_ode32_en.int8.metrics.rtf_server.mean", "ratio")
    add("C160", "full_song", "Full-song ZH BF16 audio mean (early EOS)", PERF, "groups.full_ode32_zh.bf16.metrics.audio_duration_s.mean", "s")
    add("C161", "full_song", "Full-song ZH INT8 audio mean (early EOS)", PERF, "groups.full_ode32_zh.int8.metrics.audio_duration_s.mean", "s")
    add("C162", "full_song", "Full-song ZH BF16 RTF mean", PERF, "groups.full_ode32_zh.bf16.metrics.rtf_server.mean", "ratio")
    add("C163", "full_song", "Full-song ZH INT8 RTF mean", PERF, "groups.full_ode32_zh.int8.metrics.rtf_server.mean", "ratio")
    add("C164", "full_song", "Longest diagnostic full-song INT8 audio duration", FS, "diagnostics.8.audio_duration_s", "s")
    add("C165", "full_song", "Longest diagnostic full-song INT8 RTF", FS, "diagnostics.8.rtf_server", "ratio")
    add("C166", "full_song", "Diagnostic full-song BF16 audio duration", FS, "diagnostics.2.audio_duration_s", "s")
    add("C167", "full_song", "Diagnostic full-song BF16 RTF", FS, "diagnostics.2.rtf_server", "ratio")
    add("C168", "overall", "All-formal BF16 server RTF mean", PERF, "variants.bf16.metrics.rtf_server.mean", "ratio")
    add("C169", "overall", "All-formal INT8 server RTF mean", PERF, "variants.int8.metrics.rtf_server.mean", "ratio")
    add("C170", "overall", "All-formal paired median per-token AR ratio", PERF, "paired.metrics.ar_ms_per_token.ratio_bf16_over_int8.median", "x")

    # Memory
    add("C180", "memory", "Fresh idle BF16 board VRAM", MEM, "bf16_idle_gib", "GiB")
    add("C181", "memory", "Fresh idle INT8 board VRAM", MEM, "int8_idle_gib", "GiB")
    add("C182", "memory", "Fresh idle INT8 minus BF16 VRAM", MEM, "delta_int8_minus_bf16_gib", "GiB")
    add("C183", "memory", "Fresh idle INT8 VRAM delta percent", MEM, "delta_pct_of_bf16", "%")
    add("C184", "memory", "Formal torch peak median BF16", MEM, "formal_torch_peak_median_mb.bf16", "MB")
    add("C185", "memory", "Formal torch peak median INT8", MEM, "formal_torch_peak_median_mb.int8", "MB")
    add("C186", "memory", "Formal board VRAM peak median BF16", MEM, "formal_board_vram_peak_median_gib.bf16", "GiB")
    add("C187", "memory", "Formal board VRAM peak median INT8", MEM, "formal_board_vram_peak_median_gib.int8", "GiB")
    add("C188", "memory", "Formal torch peak mean BF16", MEM, "formal_torch_peak_mean_mb.bf16", "MB")
    add("C189", "memory", "Formal torch peak mean INT8", MEM, "formal_torch_peak_mean_mb.int8", "MB")

    # Ablations
    add("C200", "ablation", "Author Python INT8 quant server mean", AB, "labels.int8_ref_ode2.metrics.server_inference_s.mean", "s")
    add("C201", "ablation", "Fused INT8 quant server mean", AB, "labels.int8_fused_ode2.metrics.server_inference_s.mean", "s")
    add("C202", "ablation", "Fused INT8 quant speedup over author Python quant", AB, "comparisons.int8_quant_kernel.server_inference_s_ratio_int8_ref_ode2_over_int8_fused_ode2", "x")
    add("C203", "ablation", "Author Python INT8 AR mean", AB, "labels.int8_ref_ode2.metrics.ar_total_seconds.mean", "s")
    add("C204", "ablation", "Fused INT8 AR mean", AB, "labels.int8_fused_ode2.metrics.ar_total_seconds.mean", "s")
    add("C205", "ablation", "Author Python INT8 semantic mean", AB, "labels.int8_ref_ode2.metrics.semantic_seconds.mean", "s")
    add("C206", "ablation", "Fused INT8 semantic mean", AB, "labels.int8_fused_ode2.metrics.semantic_seconds.mean", "s")
    add("C207", "ablation", "BF16 no-JIT-GEMV server mean", AB, "labels.bf16_nojit_ode2.metrics.server_inference_s.mean", "s")
    add("C208", "ablation", "BF16 JIT-GEMV server mean", AB, "labels.bf16_jit_ode2.metrics.server_inference_s.mean", "s")
    add("C209", "ablation", "BF16 no-JIT over JIT ratio", AB, "comparisons.bf16_jit_gemv.server_inference_s_ratio_bf16_nojit_ode2_over_bf16_jit_ode2", "x")
    add("C210", "vae", "VAE default MIOpen 1024 frames first call", VAE, "by_label.default_find_frames1024.first_call_seconds", "s")
    add("C211", "vae", "VAE default MIOpen 1024 frames steady", VAE, "by_label.default_find_frames1024.steady_seconds", "s")
    add("C212", "vae", "VAE FAST MIOpen 1024 frames first call", VAE, "by_label.fast_find_frames1024.first_call_seconds", "s")
    add("C213", "vae", "VAE FAST MIOpen 1024 frames steady", VAE, "by_label.fast_find_frames1024.steady_seconds", "s")
    add("C214", "vae", "VAE default MIOpen 256 frames first call", VAE, "by_label.default_find_frames256.first_call_seconds", "s")
    add("C215", "vae", "VAE FAST MIOpen 256 frames first call", VAE, "by_label.fast_find_frames256.first_call_seconds", "s")
    add("C216", "vae", "VAE benchmark=True FAST 256 frames first call", VAE, "by_label.benchmark_true_frames256.first_call_seconds", "s")
    add("C217", "vae", "VAE benchmark=True FAST 256 frames steady", VAE, "by_label.benchmark_true_frames256.steady_seconds", "s")

    # Quality
    add("C220", "quality", "BF16 objective RMS mean", QUAL, "variants.bf16.objective.rms.mean", "")
    add("C221", "quality", "INT8 objective RMS mean", QUAL, "variants.int8.objective.rms.mean", "")
    add("C222", "quality", "BF16 spectral centroid mean", QUAL, "variants.bf16.objective.spectral_centroid_hz.mean", "Hz")
    add("C223", "quality", "INT8 spectral centroid mean", QUAL, "variants.int8.objective.spectral_centroid_hz.mean", "Hz")
    add("C224", "quality", "BF16 spectral flatness mean", QUAL, "variants.bf16.objective.spectral_flatness.mean", "")
    add("C225", "quality", "INT8 spectral flatness mean", QUAL, "variants.int8.objective.spectral_flatness.mean", "")
    add("C226", "quality", "BF16 onset density mean", QUAL, "variants.bf16.objective.onset_density_per_s.mean", "per s")
    add("C227", "quality", "INT8 onset density mean", QUAL, "variants.int8.objective.onset_density_per_s.mean", "per s")
    add("C228", "quality", "BF16 ASR lyric error median", QUAL, "variants.bf16.asr.asr_error_rate.median", "ratio")
    add("C229", "quality", "INT8 ASR lyric error median", QUAL, "variants.int8.asr.asr_error_rate.median", "ratio")
    add("C230", "quality", "BF16 ASR lyric coverage median", QUAL, "variants.bf16.asr.lyric_coverage.median", "fraction")
    add("C231", "quality", "INT8 ASR lyric coverage median", QUAL, "variants.int8.asr.lyric_coverage.median", "fraction")
    add("C232", "quality", "BF16 ASR token recall median", QUAL, "variants.bf16.asr.token_recall.median", "fraction")
    add("C233", "quality", "INT8 ASR token recall median", QUAL, "variants.int8.asr.token_recall.median", "fraction")
    add("C234", "quality", "Paired median RMS ratio INT8/BF16", QUAL, "paired.metrics.rms.ratio_int8_over_bf16.median", "x")
    add("C235", "quality", "Early EOS total across formal groups", PERF, "eos.early_eos_total", "requests")

    # NFS archive check
    add("C240", "archive", "NFS roundtrip SHA-256 match", NFS, "roundtrip_sha256_match", "")

    out_csv = pkg / "blog" / "CLAIMS.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(claims[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(claims)

    def link(rel):
        return f"[{rel}]({base}/{rel})"

    lines = [
        "# Citations and Evidence Index — YuE2 INT8 H128 on Radeon PRO W7900",
        "",
        f"**Pinned evidence data commit:** `{sha}`",
        "",
        f"All permalinks below use fixed commit `{sha}` under `{PKG_REL}/`. "
        "The machine-readable claim index is [`blog/CLAIMS.csv`](CLAIMS.csv); "
        "every row is checked by `scripts/verify_public_package.py`.",
        "",
        "## How to trace and recompute a number",
        "",
        "1. Open the pinned evidence file plus JSON pointer from `CLAIMS.csv` (or the table below).",
        "2. Recompute the summary from public rows with `scripts/analyze_formal_results.py` / `scripts/quality_summary.py` / `scripts/summarize_ablations.py`.",
        "3. Verify all claims and paired counts with `python3 scripts/verify_public_package.py --package research/yue2-int8-blog`.",
        "4. Regenerate figures from public CSV with `python3 scripts/make_figures.py --package research/yue2-int8-blog`.",
        "",
        "Raw WAVs, server logs, artifacts, raw profiler traces and raw ASR transcripts are archived on persistent NFS (`archive_id: nfs-yue2-int8-blog-w7900-20261223`); "
        f"see {link('evidence/manifests/NFS_RAW_ARCHIVE.json')} for archive identity, sizes, SHA-256 and restricted-object reasons.",
        "",
        "## Core source, protocol and configuration links (pinned)",
        "",
        f"- Pre-registration (31 paired specs × 2 variants = 62 formal requests): {link('protocol/PREREGISTRATION.json')}",
        f"- Model manifest and SHA-256: {link('protocol/model_manifest.json')}",
        f"- Environment snapshot: {link('evidence/phase0/environment.json')}",
        f"- Serve configuration BF16 / INT8: {link('evidence/phase0/serve_config_bf16.json')}, {link('evidence/phase0/serve_config_int8.json')}",
        f"- Formal execution audit: {link('evidence/phase0/formal_execution_audit.json')}",
        f"- Patches: {link('patches/0001-sglang-gfx1100-compat-and-fused-int8-quant.patch')}, {link('patches/0002-flash-float-gfx1100.patch')}",
        f"- Methodology: {link('blog/METHODOLOGY.md')}",
        f"- Formal per-request numeric rows: {link('evidence/formal/formal_requests_public.jsonl')}, {link('evidence/formal/formal_requests_public.csv')}",
        f"- Paired table: {link('evidence/formal/pairwise_comparison.csv')}, summary: {link('evidence/formal/performance_summary.json')}",
        f"- Kernel load/microbench/trace/rocprof evidence: {link('evidence/kernel/int8_load_verification.json')}, {link('evidence/kernel/kernel_microbench.json')}, {link('evidence/kernel/trace_summary_int8.json')}, {link('evidence/kernel/trace_summary_bf16.json')}, {link('evidence/kernel/rocprof_summary_int8.json')}",
        f"- Quality evidence: {link('evidence/quality/quality_summary.json')}, {link('evidence/quality/audio_diagnostics.jsonl')}, {link('evidence/quality/asr_lyrics_coverage.jsonl')}, {link('evidence/quality/listening_manifest.json')}",
        f"- Ablation evidence: {link('evidence/ablations/ablation_summary.json')}, {link('evidence/ablations/vae_miopen_summary.json')}",
        f"- Figures and plotting data: {link('blog/FIGURES/fig1_stage_breakdown_40s.png')}, {link('blog/FIGURES/fig2_paired_speedup.png')}, {link('blog/FIGURES/fig3_peak_memory.png')}, {link('blog/FIGURES/fig4_audio_duration_eos.png')}, {link('blog/FIGURES/fig5_kernel_microbench.png')}, {link('blog/FIGURES/fig6_vae_miopen.png')}",
        "",
        "## Claim ledger",
        "",
        "| Claim | Statement | Value | Pinned evidence (file + JSON pointer) | Unit |",
        "|---|---|---:|---|---|",
    ]
    for c in claims:
        lines.append(
            f"| {c['claim_id']} | {c['statement']} | {c['claim_value']} | "
            f"[{c['evidence_file']}]({c['github_permalink']}) `{c['evidence_pointer']}` | {c['unit']} |")
    lines += [
        "",
        "## Claim-to-raw-data provenance notes",
        "",
        "- Formal 40.96 s numbers come only from paired formal requests where `semantic_output_tokens == 1024` and WAV duration is 40.9587 ± 0.05 s; sample counts are explicit in every claim.",
        "- Long-song (2048-token) formal rows reached 81.92 s audio in both variants; full-song (4096-token budget) formal rows all hit early EOS and produced different realizations across BF16/INT8, so paired RTF ratios for all 31 specs are reported with that caveat and the full-40.96 s subset is the primary like-for-like speed comparison.",
        "- Warmups (7 per variant), smoke/pilot runs and 4 excluded runner-bug attempts (3 completed archived, 1 cancelled) are not part of the 62 formal records; see formal execution audit and NFS archive.",
        "- The published INT8 delta requires the exact BF16 base revision and keep-list; base BF16 weights remain resident, so INT8 does not reduce resident VRAM — it adds the delta (~1.22 GiB idle board VRAM).",
        "- Kernel-execution proof uses two independent profilers: torch.profiler exported Chrome traces (INT8: 660 INT8 GEMV + 436 fused-quant launches in 4 profiled decode steps; BF16: 0 INT8 launches, 788 BF16 GEMV launches) and rocprofv3 kernel dispatch CSV (10,286 dispatches; 660 INT8 GEMV; 437 fused-quant including prewarm). Raw traces are on NFS; summary/timeline and SHA-256 are committed.",
        "- Quality evidence is reference-free objective audio diagnostics plus Whisper-small ASR lyric coverage; raw ASR transcripts are restricted and kept on NFS only. Human listening/MOS is pending; no official WildSongBench/MuQ/Q3O/PER INT8 scoring is claimed.",
        "- The fused activation-quantization kernel preserves the Python reference int8 elements (100% equal at K=2048; 99.97% at K=6144 with max abs diff 1) and uses the same bf16-rounded 1/sqrt(128) coefficient. Author Python path remains reproducible with `SGLANG_YUE2_INT8_FUSED_QUANT=0`.",
        "- MIOpen `MIOPEN_FIND_MODE=FAST` is an environment configuration fix; default exhaustive find was 46.5× slower on first 1024-frame VAE decode and 17.3× slower steady-state in the isolated benchmark, with matching RMS. `cudnn.benchmark=True` was counterproductive on this 1-D conv workload.",
        "- On W7900, author BF16 JIT GEMV showed per-shape microbenchmark wins but neutral/slightly slower end-to-end in the matched ablation (no-JIT/JIT = 0.996); this is retained as a negative result.",
        "",
        "## Verification commands (CPU-only)",
        "",
        "```bash",
        "python3 scripts/public_evidence_guard.py",
        "python3 research/yue2-int8-blog/scripts/verify_public_package.py \\",
        "  --package research/yue2-int8-blog",
        "```",
        "",
    ]
    out_md = pkg / "blog" / "CITATIONS.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(claims)} claims to {out_csv} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
