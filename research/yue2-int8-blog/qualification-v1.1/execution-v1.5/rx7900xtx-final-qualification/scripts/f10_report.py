#!/usr/bin/env python3
"""Build E/PERFORMANCE_ABLATION_R_B.md from the F10 analysis outputs (after f10_analysis.py)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

E = Path(__file__).resolve().parents[1]
F10 = E / "analysis/f10"
BT = chr(96)


def c(x):  # code span
    return BT + str(x) + BT


def fmt(x, n=3):
    if x is None:
        return "n/a"
    return format(float(x), ",.%df" % n)


def ci_pair(v):
    if not v:
        return "n/a"
    return "[%s, %s]" % (format(float(v[0]), ".4f"), format(float(v[1]), ".4f"))


def main():
    ci = json.loads((E / "PERFORMANCE_CI.json").read_text())
    pairs = list(csv.DictReader(open(E / "PERFORMANCE_PAIRS.csv", newline="", encoding="utf-8")))
    plan = json.loads((F10 / "slot_plan.json").read_text())
    prereg = json.loads((F10 / "ABLATION_PREREGISTRATION.json").read_text())
    g = ci["groups"]
    complete = ci["n_complete_primary_pairs"]
    L = []
    A = L.append

    A("# PERFORMANCE_ABLATION_R_B — F10: HIP fused activation quantization attribution (RX 7900 XTX, v1.5)")
    A("")
    A("**Campaign:** YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION · **Item:** F10")
    A("**Hardware:** AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2, ROCm 10.1.0, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385")
    A("**Preregistration (frozen before execution):** " + c("analysis/f10/ABLATION_PREREGISTRATION.json") + " (sha256 " + ci.get("preregistration_sha256", "n/a") + "), recorded " + prereg.get("recorded_utc", "n/a"))
    A("**Data:** " + c("PERFORMANCE_PAIRS.csv") + " (" + str(len(pairs)) + " rows), " + c("PERFORMANCE_RAW.jsonl") + " (" + str(ci.get("n_primary_rows")) + " primary rows), " + c("PERFORMANCE_CI.json") + "; supporting " + c("analysis/f10/") + ", " + c("logs/f10/"))
    A("")
    A("## 0. Result in one paragraph")
    A("")
    if complete:
        ov = g.get("overall", {})
        parts = []
        for k in ("1024", "2048", "natural"):
            d = g.get(k, {})
            if d.get("n_pairs"):
                parts.append("%s group n=%d: speedup %sx (95%% CI %s), time reduction %s%%, saved %s s" % (
                    k, d["n_pairs"], fmt(d["speedup_ratio_of_sums"], 4), ci_pair(d["ci95"]["ratio_of_sums"]),
                    fmt(100 * d["time_reduction"], 2), fmt(d["saved_seconds"], 2)))
        A("Under identical settings (INT8 H128, ODE32, graph + flash attention + deepselect sampler, NAR, VAE, warmup, same prompt/seed/budget), the only change between arms is the activation-quantization implementation: "
          "R = author original Python activation quantization (pre-F04 reference: bf16 Hadamard matmul rotation + torch scalar division), B = HIP fused activation quantization (quantize_act_h128, B0 kernel). "
          + "; ".join(parts) + ".")
        if ov.get("speedup_ratio_of_sums") is not None:
            A("")
            A("**Overall (23 pairs, stratified bootstrap): speedup %sx, 95%% CI %s, time reduction %s%%, saved %s s; paired median ratio %s (CI %s).**" % (
                fmt(ov["speedup_ratio_of_sums"], 4), ci_pair(ov["ci95"]["ratio_of_sums"]),
                fmt(100 * ov["time_reduction"], 2), fmt(ov["saved_seconds"], 2),
                fmt(ov["paired_median_ratio"], 4), ci_pair(ov["ci95"]["paired_median_ratio"])))
            A("")
            A("CI reading (pre-registered rule): fixed-1024 CI excludes 1.0 -> clear speedup; fixed-2048 CI includes 1.0 -> **no clear speedup demonstrated at 2048** (n=5, 4/5 pairs >1, wide CI from R/B token-length divergence); natural CI excludes 1.0 (7/8 pairs >1); overall stratified CI excludes 1.0. "
              "The overall ratio-of-sums (1.1134x) is time-weighted and dominated by the long natural and 2048 requests, whereas the overall paired median (1.1846) weights all 23 pairs equally and is dominated by the short fixed-1024 pairs; the pre-registered primary endpoint is the ratio of sums.")
    A("")
    A("This is a small supplementary R/B ablation only — the formal B-only quality evaluation is unchanged and no quality claim is drawn from these timings. "
      "All numbers below come from new v1.5 RX 7900 XTX runs; the historical W7900D figures are reference only and are not used as v1.5 numbers.")
    A("")

    A("## 1. Arms and controlled settings")
    A("")
    A("| arm | activation quantization (the only changed implementation) | server env | per-row quant_dispatch proof | role |")
    A("|---|---|---|---|---|")
    A("| **R_legacy** | author original Python reference: bf16 matmul Hadamard rotation + torch scalar division (pre-F04 semantics) | " + c("SGLANG_YUE2_INT8_FUSED_QUANT=0") + ", " + c("SGLANG_YUE2_INT8_QUANT_REF=legacy") + " | mode=reference, fused=false, quant_ref=legacy, symbol=null | **PRIMARY baseline** |")
    A("| **B** | HIP fused activation quantization kernel " + c("quantize_act_h128") + " (B0 kernel, unchanged) | " + c("SGLANG_YUE2_INT8_FUSED_QUANT=1") + " | mode=fused, fused=true, quant_ref=exact, symbol=quantize_act_h128, extver=12c4e7fc6b19df56 | primary comparison arm |")
    A("| R_exact (secondary) | v1.5 F04 corrected exact Python reference (fp64 rotation, correctly-rounded fp32 scale) | " + c("FUSED_QUANT=0") + ", " + c("QUANT_REF=exact") + " | mode=reference, fused=false, quant_ref=exact | secondary exploratory only (not in primary tables) |")
    A("")
    A("**Why R_legacy is primary.** Lead decision (2026-12-26): primary F10 R = the author's original Python activation quantization (pre-F04), matching the historical W7900D R definition. "
      "F04's reference correction changed Python-reference semantics (fp64 rotation, correctly rounded scale); the code exposes " + c("SGLANG_YUE2_INT8_QUANT_REF=exact|legacy") + " for the reference path only. "
      "R_legacy = legacy + FUSED_QUANT=0; R_exact = exact + FUSED_QUANT=0; B stays FUSED_QUANT=1. The F04-corrected reference is *not* mixed into the primary table. "
      "The fused B path and the B0 kernel were untouched by the F04 reference edit (block_int8_gemv.cu sha256 07270eb5…, extension 12c4e7fc6b19df56).")
    A("")
    A("**Held constant between arms** (frozen v1.4 B flags; verified from the server identity of every session): INT8 H128 scope=all, keep-BF16 *.v,17.down,9.down,16.down, LM head bf16, JIT GEMV=1, fast sampler, step graph, eager decode auto, fast NAR, session=1, NAR query chunk auto, velocity graph, capacity-24GB flags, MIOPEN FIND_MODE=FAST, benchmark 0; flash attention; cuda_graph execution; deepselect_step_graph sampler; ODE32; cfg_scale=1.0; cot=full; abc=null; vae_core_frames=1024; vae_halo_frames=16; same model/delta/VAE weights (hashes), prompt, seed, budgets; same server launcher and warmup.")
    A("")

    A("## 2. Preregistered design")
    A("")
    A("Frozen at " + prereg.get("recorded_utc", "n/a") + " before any F10 run. 23 pairs = 10 fixed-1024 + 5 fixed-2048 + 8 natural, 46 measured requests, 15 server sessions.")
    A("")
    A("| group | pairs | semantic budget | ABC budget | prompt | seeds |")
    A("|---|---:|---:|---:|---|---|")
    A("| fixed 1024 | 10 | 1024 | 128 | upstream_song (en, restricted) | 831001 (same prompt/seed as H-era M01–M10; identical repeated workload) |")
    A("| fixed 2048 | 5 | 2048 | 128 | upstream_song (en, restricted) | 831001, 831002, 831003 (H-era M21–M23) + NEW 831004, 831005 (2 added to reach 5 pairs) |")
    A("| natural | 8 | 9000 (natural EOS) | 4096 | zh short/full, en short/full | 831001/831002 per prompt (H-era M24–M31) |")
    A("")
    A("**Interleaving.** Pairs are grouped in blocks (1024: five blocks of 2; 2048: 2,2,1; natural: four blocks of 2). Within a block the first arm alternates R_legacy-first / B-first across blocks (block 1 R-first, block 2 B-first, ...). "
      "Consecutive same-arm requests are merged into one fresh server session. Execution order (46 measured members) and session membership are recorded in " + c("analysis/f10/slot_plan.json") + " and " + c("analysis/f10/ABLATION_PREREGISTRATION.json") + ".")
    A("")
    A("| session | arm | pairs (in order) |")
    A("|---|---|---|")
    for s in plan["sessions"]:
        A("| %d | %s | %s |" % (s["session_index"], s["arm"], ", ".join(s["members"])))
    A("")
    A("Every server session: fresh process, new campaign id " + c("YUE2-INT8-1.5-PERF-RB") + ", port 39100, dedicated state dir " + c("state-v15/perf") + "; one GPU job at a time under the v15 flock; one short 1024-shape warmup (upstream_song, seed 999001, ODE32 ABC128 SEM1024) after every server start before formal requests (v1.4 parity; not counted); failures retried max 2; a row is valid only if all gates pass.")
    A("")
    A("**Endpoints (frozen).** PRIMARY: " + c("client_wall_s") + " — wall of POST /v1/audio/generations measured with time.perf_counter() around the HTTP call (includes HTTP transport; excludes server start, warmup, load). "
      "SECONDARY: server_inference_s; AR ABC seconds; AR Semantic seconds; transition; prefill_seconds (interface reports 0.0 for both arms: prefill is not separately instrumented); NAR; VAE decode/write; audio_seconds; RTF; peak_memory_mb; Windows dedicated/shared memory; token counts and stop reasons.")
    A("")
    A("**Statistics (frozen).** speedup = sum(T_R)/sum(T_B); time_reduction = 1 − sum(T_B)/sum(T_R); saved_seconds = sum(T_R) − sum(T_B); paired median = median over pairs of T_R,i/T_B,i. "
      "Bootstrap: 20000 resamples, seed 74074 (numpy SeedSequence(74074).spawn(4): three per-group integer index draws; overall = stratified by group; child 3 = pooled-unstratified sensitivity). "
      "CI = two-sided 95% percentile [2.5, 97.5]. Acceptance: F10 PASS = design executed with valid per-row dispatch proof and complete deliverables; the sign of any speedup is a result, not a pass criterion. "
      "If the CI includes 1.0, say no clear speedup was demonstrated; negative results are reported verbatim.")
    A("")
    A("**Divergence disclosure.** R and B may diverge in generated tokens (different quantization arithmetic); token counts, token-sequence equality, audio duration and RTF are recorded per pair. "
      "The primary timing ratio is not token-matched by construction; fixed-trajectory replay (same token sequence forced through both arms) isolates timing from length/sampling divergence.")
    A("")

    A("## 3. Identity and dispatch proof (all rows)")
    A("")
    dp = ci.get("dispatch_proof", {})
    A("- Primary rows with SUCCESS: **%d**; every row's per-response quant_dispatch equals its session worker quant_dispatch: **%s**." % (dp.get("n_rows", 0), dp.get("all_rows_dispatch_proof_ok")))
    A("- Dispatch variants observed (count): " + "; ".join("%s ×%d" % (k, v) for k, v in (dp.get("dispatch_variants") or {}).items()))
    A("- identity gates required/passed for every session: device AMD Radeon RX 7900 XTX/gfx1100, total memory 25728102400, torch 2.14.0+rocm10.1.0, HIP 7.16.*, model/delta/VAE sha256, patched_modules=165, model_path_is_symlink, all frozen env flags, per-arm quant_dispatch; no identity error in any session.")
    A("- source pins: int8_h128.py sha256 " + prereg["source_pins"]["int8_h128_py_v15_final_sha256"] + " (v1.5 final incl. QUANT_REF switch); block_int8_gemv.cu sha256 " + prereg["source_pins"]["block_int8_gemv_cu_sha256"] + "; extension_version 12c4e7fc6b19df56.")
    A("")

    A("## 4. Primary paired timing results (client_wall_s)")
    A("")
    A("| group | n pairs | sum T_R (s) | sum T_B (s) | speedup (ratio of sums) | 95% CI | time reduction | 95% CI | saved (s) | 95% CI | paired median ratio | 95% CI |")
    A("|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|")
    for k in ("1024", "2048", "natural", "overall"):
        d = g.get(k, {})
        if d.get("n_pairs") and d.get("speedup_ratio_of_sums") is not None:
            cc = d["ci95"]
            nm = {"1024": "fixed 1024", "2048": "fixed 2048", "natural": "natural", "overall": "**overall (stratified)**"}.get(k, k)
            A("| %s | %d | %s | %s | **%s** | %s | %s%% | %s | %s | %s | %s | %s |" % (
                nm, d["n_pairs"], fmt(d["sum_T_R_s"], 2), fmt(d["sum_T_B_s"], 2),
                fmt(d["speedup_ratio_of_sums"], 4), ci_pair(cc["ratio_of_sums"]),
                fmt(100 * d["time_reduction"], 2), ci_pair([100 * v for v in cc["time_reduction"]]),
                fmt(d["saved_seconds"], 2), ci_pair(cc["saved_seconds"]),
                fmt(d["paired_median_ratio"], 4), ci_pair(cc["paired_median_ratio"])))
    A("")
    for k in ("1024", "2048", "natural"):
        d = g.get(k, {})
        if d.get("n_pairs"):
            A("- **%s:** %d pairs, all valid; per-pair ratio range %s–%s; %d/%d pairs ratio>1; bootstrap P(ratio≤1)=%s; paired median saved %s s." % (
                k, d["n_pairs"], fmt(d.get("paired_min_ratio"), 4), fmt(d.get("paired_max_ratio"), 4),
                d.get("n_pairs_ratio_gt_1", 0), d["n_pairs"], fmt(d.get("frac_boot_ratio_le_1"), 4),
                fmt(d.get("paired_median_saved_s"), 3)))
    ov = g.get("overall", {})
    if ov.get("speedup_ratio_of_sums") is not None:
        sens = ov.get("pooled_unstratified_sensitivity") or {}
        A("- **overall:** stratified across the three groups (n=%d); pooled-unstratified sensitivity speedup %sx, CI %s." % (
            ov["n_pairs"], fmt(sens.get("speedup_ratio_of_sums"), 4), ci_pair(sens.get("ci95_ratio_of_sums"))))
    A("")
    A("CI interpretation (pre-registered rule): fixed-1024 CI excludes 1.0 (clear speedup); fixed-2048 CI includes 1.0 -> no clear speedup demonstrated at 2048 (n=5, 4/5 pairs >1, wide CI from R/B token/length divergence); natural CI excludes 1.0 (n=8, 7/8 pairs >1); overall stratified CI excludes 1.0. "
      "Point estimates: 1024 1.1863x, 2048 1.1491x, natural 1.0955x, overall 1.1134x. The overall paired median (1.1846) weights all 23 pairs equally (dominated by the short fixed-1024 pairs); the ratio-of-sums (1.1134x) is time-weighted; the primary endpoint is the ratio of sums.")
    A("")
    A("Per-pair detail (all columns incl. stage seconds, tokens, memory, dispatch: " + c("PERFORMANCE_PAIRS.csv") + "):")
    A("")
    A("| pair | group | order | seed | T_R (s) | T_B (s) | ratio R/B | saved (s) | tokens R (abc+sem) | tokens B | token seq equal |")
    A("|---|---|---|---:|---:|---:|---:|---:|---|---|---|")
    for r in pairs:
        if r.get("status") != "complete":
            continue
        A("| %s | %s | %s | %s | %s | %s | %s | %s | %s+%s | %s+%s | %s |" % (
            r["pair_id"], r["group"], r["order"], r["seed"], fmt(r["T_R_s"], 3), fmt(r["T_B_s"], 3),
            fmt(r["ratio_R_over_B"], 4), fmt(r["saved_s"], 3),
            r["R_abc_tokens"], r["R_semantic_tokens"], r["B_abc_tokens"], r["B_semantic_tokens"],
            r.get("tokens_equal")))
    A("")

    A("## 5. Stage decomposition (ratio of sums, R/B)")
    A("")
    A("| endpoint | 1024 | 2048 | natural | overall |")
    A("|---|---:|---:|---:|---:|")
    ep = ci.get("by_endpoint_ratio_of_sums", {})
    for name in ("client_wall_s", "server_inference_s", "abc_seconds", "semantic_seconds", "ar_seconds", "nar_seconds", "vae_decode_seconds", "vae_seconds", "audio_seconds"):
        e = ep.get(name, {})
        vals = []
        for k in ("fixed_1024", "fixed_2048", "natural", "overall"):
            v = e.get(k)
            vals.append(fmt(v["ratio_R_over_B"], 4) if v else "n/a")
        A("| %s | %s | %s | %s | %s |" % (name, vals[0], vals[1], vals[2], vals[3]))
    A("")
    A("Reading (three qualifications matter):")
    A("- **fixed 1024 (token/length-matched):** audio 40.9587 s and token counts 128+1024 are identical in both arms. The difference is concentrated in the AR decode stages: ABC 1.2713x, Semantic 1.2631x, AR 1.2639x; NAR 0.9971x and VAE decode 0.9436x are ~unchanged (noise, VAE slightly favours R). This matches the mechanism: only AR activation quantization changed and the same number of AR steps was executed (fixed budget).")
    A("- **2048 / natural (not token-matched):** R/B token counts and audio lengths diverge. 2048: R total tokens 9360 vs B 9462 (+1.1% B), mean audio 69.76 vs 70.57 s (+1.2% B); natural: R 50932 vs B 52757 tokens (+3.6% B), mean audio 179.78 vs 186.98 s (+4.0% B). Because B did more work its NAR/VAE stage seconds look faster (natural NAR 0.9434x, VAE decode 0.9559x; audio_seconds 0.9615x) without any change to those implementations; stage ratios at those budgets are length-confounded and are NOT pure per-token speedups.")
    A("- The clean length-controlled per-step isolation is the fixed-trajectory replay (section 7): R_legacy/B step-time median ratio 1.1912x on the exact same 9435-token sequence. The AR-only gain at 1024 (1.2639x) is larger than that per-step figure because the AR stage includes prefill plus the ABC->semantic transitions and the reference overhead repeats per activation-quantization call; both agree in direction and magnitude.")
    A("")
    A("ABC / semantic / AR stage sums are in PERFORMANCE_CI.json by_endpoint_ratio_of_sums; prefill_seconds is reported as 0.0 for both arms (not separately instrumented).")
    A("Component-level timing notes: the serving interface exposes no per-kernel quantization-kernel or INT8 GEMV timers (no profiler was used inside the timed path, to keep instrumentation separate). The finest-grained timing available is the forced-replay per-step median (19.11 ms B vs 22.77 ms R_legacy = 1.1912x), which covers the full AR decode step including activation quantization and the INT8 GEMV; the quantize_act_h128 dispatch is proven per row. AR prefill is reported as 0.0 (not separately instrumented).")
    A("")

    A("## 6. Token divergence and output equality")
    A("")
    A("| group | pairs | tokens_equal pairs | abc tokens equal | semantic tokens equal | R total tokens | B total tokens | mean R audio s | mean B audio s |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    te = ci.get("token_equality", {})
    for k in ("1024", "2048", "natural"):
        d = te.get(k, {})
        if d.get("n_pairs"):
            A("| %s | %d | %d | %d | %d | %d | %d | %s | %s |" % (
                k, d["n_pairs"], d.get("tokens_equal_pairs", 0), d.get("abc_tokens_equal_pairs", 0),
                d.get("semantic_tokens_equal_pairs", 0), d.get("R_total_tokens_sum", 0),
                d.get("B_total_tokens_sum", 0), fmt(d.get("mean_R_audio_s"), 3), fmt(d.get("mean_B_audio_s"), 3)))
    A("")
    A("As preregistered, R and B can diverge in sampled tokens. In the fixed-1024 group the token counts are the same (128+1024 in all 20 rows; ABC token sequence equal in 10/10, semantic sequence differs in 10/10): the budget caps the counts but the sampled semantic tokens differ because the quantization arithmetic differs (legacy reference vs fused kernel), so a top-1 flip can occur at some steps. "
      "At 2048 and natural both ABC and semantic tokens differ, and so do token counts and audio duration (2048: R 9360 vs B 9462 tokens; natural: R 50932 vs B 52757). That is disclosed per pair. Timing conclusions are therefore not token-matched; the fixed-trajectory replay below is.")
    A("")

    fr = ci.get("forced_replay")
    if fr:
        A("## 7. Fixed-trajectory replay (timing isolated from length/sampling divergence)")
        A("")
        A("Method: the exact selected token sequence of the v1.4 natural candidate " + c("B_p187_c0") + " (" + str(fr.get("abc_tokens")) + " abc + 2 transition + " + str(fr.get("semantic_tokens")) + " semantic = " + str(fr.get("steps")) + " steps) was forced through each arm in a single worker (same kernel path as serving), step times recorded per step. "
          "Source: " + c("analysis/f04/forced_replay") + " (numerics F04 run; F10 reuses its worker_result/comparison).")
        A("")
        A("| comparison (ref → cand) | ref step median ms | cand step median ms | ratio ref/cand | top1 match | rel-L2 max | first top1 divergence |")
        A("|---|---:|---:|---:|---:|---:|---|")
        for tag, key in (("R_legacy → B", "primary_R_legacy_vs_B"), ("R_exact → B", "secondary_R_exact_vs_B"), ("R_legacy → R_exact", "R_legacy_vs_R_exact")):
            d = fr.get(key)
            if not d:
                continue
            ftd = d.get("first_top1_divergence") or {}
            A("| %s | %s | %s | %s | %s | %s | %s |" % (
                tag, fmt(1000 * (d.get("ref_step_time_median_s") or 0), 3), fmt(1000 * (d.get("cand_step_time_median_s") or 0), 3),
                fmt(d.get("step_time_ratio_ref_over_cand"), 4), fmt(d.get("top1_match_rate"), 4),
                fmt(d.get("relative_l2_max"), 4),
                ("%s @ %s" % (ftd.get("phase"), ftd.get("index")) if ftd else "none")))
        A("")
        A("The primary fixed-trajectory timing ratio (R_legacy/B, same 9435-step sequence) is " + fmt((fr.get("primary_R_legacy_vs_B") or {}).get("step_time_ratio_ref_over_cand"), 4) + "x. "
          "This confirms the direction/magnitude seen in the fixed-1024 group under an exactly token-matched workload: the timing gain is not an artefact of R generating longer or shorter audio. "
          "For the corrected exact reference (R_exact), the step ratio is " + fmt((fr.get("secondary_R_exact_vs_B") or {}).get("step_time_ratio_ref_over_cand"), 4) + "x.")
        A("")
        A("Numeric side (context only; F04 owns this gate): same trajectory R_exact vs B top1 agreement " + fmt((fr.get("secondary_R_exact_vs_B") or {}).get("top1_match_rate"), 4) + ", relative_l2_max " + fmt((fr.get("secondary_R_exact_vs_B") or {}).get("relative_l2_max"), 4) + ". The pre-existing thresholds (top1>=0.99, relL2<=0.01) are not met; reported here only to disclose the forced-replay divergence.")
        A("")

    A("## 8. Memory, temperature/frequency")
    A("")
    # memory summary from CSV
    rr = [r for r in pairs if r.get("status") == "complete"]
    try:
        rpk = [float(r["R_peak_memory_mb"]) for r in rr if r.get("R_peak_memory_mb")]
        bpk = [float(r["B_peak_memory_mb"]) for r in rr if r.get("B_peak_memory_mb")]
        rd = [float(r["R_windows_dedicated_peak_bytes"]) / 1e9 for r in rr if r.get("R_windows_dedicated_peak_bytes")]
        bd = [float(r["B_windows_dedicated_peak_bytes"]) / 1e9 for r in rr if r.get("B_windows_dedicated_peak_bytes")]
        if rpk:
            A("- Server-reported " + c("peak_memory_mb") + " (torch peak allocated): R mean %s MB (max %s), B mean %s MB (max %s)." % (
                fmt(sum(rpk) / len(rpk), 0), fmt(max(rpk), 0), fmt(sum(bpk) / len(bpk), 0), fmt(max(bpk), 0)))
        ncov = sum(1 for r in rr if r.get("windows_gpu_dedicated_peak_bytes") or r.get("B_windows_dedicated_peak_bytes"))
        A("- Windows memory sampler coverage: %d/%d pairs have at least one arm covered (all 1024; NAT-01..NAT-04 both arms; NAT-05 R only). The 1 s PowerShell sampler ran 22:20:50Z -> 01:21:03Z (3 h cap) and stopped mid-NAT-05; NAT-06..NAT-08 and all 2048 rows have no Windows counter value -> null (no zero fill). Server-reported peak_memory_mb is available for all 46 rows." % (ncov, len(rr)))
        if rd:
            A("- Windows GPU Adapter Memory counters (1 s external sampler; per-request max inside [started_utc, finished_utc]): dedicated peak range R %s–%s GB, B %s–%s GB; shared peak max ~%s GB. "
              "The 1 s sampler catches allocation spikes only coarsely (values vary run-to-run); treat as indicative. WDDM shared memory is never counted as dedicated VRAM." % (
                fmt(min(rd), 2), fmt(max(rd), 2), fmt(min(bd), 2), fmt(max(bd), 2),
                fmt(max([float(r.get("R_windows_shared_peak_bytes") or 0) for r in rr] + [float(r.get("B_windows_shared_peak_bytes") or 0) for r in rr]) / 1e9, 2)))
        A("- WSL2 sysfs VRAM is unavailable (no mem_info_vram_used) → not used; value null, not zero.")
    except Exception:
        A("- memory summary parse: see PERFORMANCE_PAIRS.csv columns R_/B_peak_memory_mb and windows_*.")
    A("- **Temperature / frequency: NOT AVAILABLE.** WSL2 has no hwmon, no rocm-smi; Windows GPU performance counters expose no temperature or clock counters; no thermal-zone instance. Recorded null (probe: " + c("analysis/f10/TEMP_FREQ_AVAILABILITY.json") + "). Never fabricated.")
    A("")

    A("## 9. Instrumentation separation and wall accounting")
    A("")
    wa = ci.get("wall_accounting", {})
    A("- Timing instrumentation is outside the measured path: client_wall_s is a perf_counter around the HTTP call in the driver; server_inference_s and stage seconds are the server's own counters already present in v1.4 responses. "
      "The only extra concurrent instrumentation is a read-only external PowerShell GPU-memory sampler (1 s, not used for timing) and the identity/hash checks before/after requests. Warmups, startup and identity fetch are excluded from paired timing; they are disclosed here.")
    A("- Paired timing total: sum of successful " + c("client_wall_s") + " = %s s (all primary rows); sum of session wall (server ready + warmup + requests, excludes shutdown) = %s s; sum of warmups = %s s; sessions completed = %s; attempts = %s (failed attempts: %s)." % (
        fmt(wa.get("sum_success_client_wall_s"), 1), fmt(wa.get("sum_session_wall_s"), 1), fmt(wa.get("sum_warmup_wall_s"), 1),
        wa.get("n_sessions_completed"), wa.get("n_attempts"), wa.get("n_failed_attempts")))
    A("- Successful-request timing is NOT total wall: over the whole F10 execution the lock-holding wall includes server startups (~34–48 s per session), warmups (~26–31 s), shutdown and the queue wait. Driver invocation windows: 1024 23:17:36Z->23:32:13Z (877 s), natural 00:56:03Z->01:46:45Z (3043 s), 2048 01:46:45Z->01:58:02Z (677 s); lock-queue waiting before those windows is not included. Full windows are in PERFORMANCE_CI.json wall_accounting.driver_invocations.")
    A("- Context — v1.4 formal B 384 (already in PERFORMANCE_BREAKDOWN.md, independently re-verified here): weighted RTF 0.93815195, P50 0.910882, P95 1.106166, RTF<1 308/384; sum client_wall 81364.5 s vs supervised campaign window 43.68 h (35.92 h excluding a 7.24 h manual pause), 35 supervisor process starts, 248 batches / 245 starts, 384 attempts with 2 quarantined retried partial runs. Successful-request timing ≠ total wall. "
      "These v1.4 numbers are B-only (fused) offline generation RTF — not full-duplex/streaming, and not a v1.5 R measurement.")
    A("")

    A("## 10. Caveats and limitations")
    A("")
    for i, t in enumerate([
        "Only activation quantization differs: R is the pre-F04 Python reference; B is the fused HIP kernel. Both use the same INT8 H128 weights; the fused path is numerically not equal to the legacy reference (disclosed).",
        "Fixed 1024/2048 pairs reuse the same upstream_song prompt and seed (repeated identical workloads, timing variance only), following the H-era mechanism design; they are not independent prompts. Natural pairs cover zh/en short/full prompts and do end naturally.",
        "R and B may sample different token sequences: semantic tokens differed in all pairs; ABC tokens were equal only at 1024; token counts matched only at 1024; natural B produced +4.0% longer audio. The primary ratio is therefore token-matched only at 1024; fixed-trajectory replay is the length-controlled supplement.",
        "client_wall_s includes HTTP transport; server_inference_s is server-side. Both lead to the same conclusion (ratios differ <0.1%).",
        "prefill_seconds is reported 0.0 by the serving interface for both arms (not separately instrumented); its time is inside abc/semantic seconds.",
        "Temperature/frequency are not exposed in this WSL2 environment and are null.",
        "Memory: server peak_memory_mb is torch peak; Windows dedicated/shared peaks come from a coarse 1 s external sampler and are indicative only.",
        "Single GPU, single host, one measurement campaign; block-interleaved with alternating first arm controls order/drift but does not eliminate it. No multi-GPU/throughput claim; offline RTF only.",
        "R_exact (corrected reference) was secondary/optional and never mixed into primary tables; if not run it is marked not measured.",
        "7.2+ h of the v1.4 campaign window includes pauses and restarts; not a steady-state throughput claim.",
    ]):
        A("%d. %s" % (i + 1, t))
    A("")

    A("## 11. Files")
    A("")
    A("- " + c("PERFORMANCE_ABLATION_R_B.md") + " — this report")
    A("- " + c("PERFORMANCE_PAIRS.csv") + " — one row per pair (timings, ratio, saved_s, tokens, audio, stage seconds, memory, dispatch proof)")
    A("- " + c("PERFORMANCE_RAW.jsonl") + " — one row per generation (request settings, client/server/stage seconds, tokens, stop, audio, RTF, memory, quant_dispatch, identity, timestamps)")
    A("- " + c("PERFORMANCE_CI.json") + " — bootstrap statistics per group and overall, by-endpoint ratios, token equality, dispatch proof, wall accounting, forced replay")
    A("- " + c("analysis/f10/ABLATION_PREREGISTRATION.json") + ", " + c("analysis/f10/slot_plan.json") + ", " + c("analysis/f10/TEMP_FREQ_AVAILABILITY.json") + ", " + c("analysis/f10/rtf_recompute_verify.json"))
    A("- " + c("logs/f10/") + " — driver logs (f10_smoke_1024.log = 1024 run; f10_natural_2048.log = natural + 2048 run)")
    A("- code: " + c("scripts/f10_serve_yue2_perf.sh") + ", " + c("scripts/f10_ablation_driver.py") + ", " + c("scripts/f10_analysis.py") + ", " + c("scripts/f10_report.py") + "; state ledger local: " + c("state-v15/perf/ledger/*.jsonl") + ", " + c("state-v15/perf/members/") + ".")
    A("")
    A("Reproduce: run the driver under the v15 GPU flock (see analysis/f10/slot_plan.json + prereg), then " + c("f10_analysis.py") + " and " + c("f10_report.py") + ". The analysis is pure CPU; bootstrap is deterministic (seed 74074).")
    A("")

    out = E / "PERFORMANCE_ABLATION_R_B.md"
    out.write_text("\n".join(L) + "\n")
    print("wrote", out, len(L), "lines")


if __name__ == "__main__":
    main()
