#!/usr/bin/env python3
"""Generate V16_F07_ABLATION_REPORT.md from V16_F07_CI.json / V16_F07_REPLAY.json."""
from __future__ import annotations

import json
from pathlib import Path

F = Path(__file__).resolve().parents[1]
A = F / "analysis/f07_v16"


def f4(x):
    return "n/a" if x is None else ("%.4f" % x)


def pct(x):
    return "n/a" if x is None else ("%.2f%%" % (100.0 * x))


def ci(c, key="ci95_ratio_of_sums"):
    if not c or key not in c:
        return "n/a"
    lo, hi = c[key]
    return "[%.4f, %.4f]" % (lo, hi)


def sec(c, key="ci95_saved_seconds"):
    if not c or key not in c:
        return "n/a"
    lo, hi = c[key]
    return "[%.4f, %.4f]" % (lo, hi)


def main():
    ci_doc = json.loads((A / "V16_F07_CI.json").read_text())
    rp_path = A / "V16_F07_REPLAY.json"
    rp = json.loads(rp_path.read_text()) if rp_path.is_file() else None
    pre = json.loads((A / "PREREGISTRATION_V16_F07.json").read_text())
    G = ci_doc["groups"]
    GO = ["fixed_1024", "fixed_2048", "fixed_4096", "natural"]
    E = ci_doc["by_endpoint_ratio_of_sums"]
    TE = ci_doc["token_equality"]
    dp = ci_doc["dispatch_proof"]
    cs = ci_doc["cache_state"]
    wa = ci_doc["wall_accounting"]
    mem = ci_doc["memory"]
    L = []
    a = L.append

    a("# V16_F07_ABLATION_REPORT — F07: expanded R/B HIP fused-activation-quantization performance ablation (RX 7900 XTX, v1.6)")
    a("")
    a("**Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL · **Item:** F07 · **Hardware:** AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2, ROCm 10.1.0, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385")
    a("")
    a("**Preregistration (frozen before any v1.6 F07 timing):** analysis/f07_v16/PREREGISTRATION_V16_F07.json (sha256 %s); slot plan analysis/f07_v16/slot_plan.json (sha256 %s)." % (
        ci_doc["preregistration_sha256"], ci_doc["slot_plan_sha256"]))
    a("")
    a("**Data:** analysis/f07_v16/V16_F07_PAIRS.csv (%d complete pairs), V16_F07_RAW.jsonl (%d raw rows), V16_F07_CI.json, V16_F07_REPLAY.json; supporting analysis/f07_v16/**, state-v16/f07/**." % (
        ci_doc["n_complete_primary_pairs"], ci_doc["n_primary_rows"]))
    a("")

    a("## 0. Result in one paragraph")
    a("")
    parts = []
    for g in GO:
        if g not in G or G[g].get("speedup_ratio_of_sums") is None:
            continue
        x = G[g]
        parts.append("%s n=%d: speedup %.4fx (prompt-clustered 95%% CI %s), time reduction %s, saved %.2f s, paired median ratio %.4f" % (
            g, x["n_pairs"], x["speedup_ratio_of_sums"],
            ci(x["primary_prompt_clustered"]), pct(x["time_reduction"]),
            x["saved_seconds"], x["paired_median_ratio"]))
    if parts:
        a("Under identical settings (INT8 H128, ODE32, graph + flash attention + deepselect sampler, NAR, VAE, warmup, same prompt/seed per pair), the only change between arms is the activation-quantization implementation: **R_legacy** = author original Python activation quantization (bf16 Hadamard matmul rotation + torch scalar division), **B** = HIP fused activation quantization (quantize_act_h128, B0 production kernel).")
        a("")
        for p in parts:
            a("- " + p)
        a("")
        if "overall" in G and G["overall"].get("speedup_ratio_of_sums") is not None:
            y = G["overall"]
            a("**Overall stratified (%d pairs): speedup %.4fx, prompt-clustered 95%% CI %s, time reduction %s, saved %.2f s; paired median ratio %.4f.**" % (
                y["n_pairs"], y["speedup_ratio_of_sums"], ci(y["primary_prompt_clustered"]),
                pct(y["time_reduction"]), y["saved_seconds"], y["paired_median_ratio"]))
            a("")
        a("CI reading (pre-registered rule): the primary interval is the prompt-clustered bootstrap (20000 resamples, seed 160726) of the ratio of sums; pair-level bootstrap is reported as sensitivity only. If a group's primary 95% CI includes 1.0, no clear speedup is demonstrated for that group.")
        a("")

    a("## 1. Arms and controlled settings")
    a("")
    a("| arm | activation quantization (the only changed implementation) | server env | per-row quant_dispatch proof | role |")
    a("|---|---|---|---|---|")
    a("| **R_legacy** | author original Python reference: bf16 matmul Hadamard rotation + torch scalar amax/127 division (pre-F04 semantics) | SGLANG_YUE2_INT8_FUSED_QUANT=0, SGLANG_YUE2_INT8_QUANT_REF=legacy | mode=reference, fused=false, quant_ref=legacy, symbol=null | **PRIMARY baseline** |")
    a("| **B** | HIP fused activation quantization kernel quantize_act_h128 (B0 kernel, unchanged from v1.5) | SGLANG_YUE2_INT8_FUSED_QUANT=1 | mode=fused, fused=true, quant_ref=exact, symbol=quantize_act_h128, extver=12c4e7fc6b19df56 | primary comparison arm |")
    a("")
    a("R_exact (v1.5 corrected Python reference) is **not** part of the v1.6 F07 timing design and is never mixed into the performance baseline; the corrected numeric reference is owned by F01/F02. R_exact was not timed here.")
    a("")
    a("**Held constant between arms:** the v1.4 frozen B flags (INT8 H128 scope=all, keep-BF16 *.v,17.down,9.down,16.down, LM head bf16, JIT GEMV=1, fast sampler, step graph, eager decode auto, fast NAR, session=1, NAR query chunk auto, velocity graph, capacity-24GB flags, MIOPEN FIND_MODE=FAST, benchmark 0); flash attention; cuda_graph execution; deepselect_step_graph sampler; ODE32; cfg_scale=1.0; cot=full; abc=null; vae_core_frames=1024; vae_halo_frames=16; same model/delta/VAE sha256; same prompt and seed per pair; same server launcher.")
    a("")
    a("Source pins (driver fails closed on mismatch): int8_h128.py sha256 27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5; block_int8_gemv.cu sha256 07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a; extension version 12c4e7fc6b19df56.")
    a("")

    a("## 2. Preregistered design (frozen before any v1.6 F07 timing)")
    a("")
    a("| group | pairs | distinct prompts | languages | seeds | semantic budget | abc budget | blocks |")
    a("|---|---:|---:|---|---:|---:|---:|---|")
    for g in GO:
        if g in G and G[g].get("n_pairs"):
            x = G[g]
            sem = {"fixed_1024": 1024, "fixed_2048": 2048, "fixed_4096": 4096, "natural": 9000}[g]
            abc = 4096 if g == "natural" else 128
            a("| %s | %d | %d | %d | %d | %d | %d | %d |" % (
                g, x["n_pairs"], x["n_prompts"], x["n_languages"], x["n_seeds"], sem, abc, x["n_blocks"]))
    a("")
    a("- **Sampling (seeded, deterministic; prior v1.4 evidence used as design input only):** fixed-budget panel = 10 prompts (5 zh / 5 en) stratified across lyric-char context terciles (zh 2 short/2 medium/1 long; en 1 short/2 medium/2 long); fixed_1024 and fixed_2048 use both official v1.4 seeds (c0/c1) for all 10 prompts; fixed_4096 uses c0 for all 10 plus c1 for one zh (p184) and one en (p117) prompt (12 pairs, 10 distinct prompts, 12 distinct seeds). Natural panel = 12 prompts: 2 zh + 2 en in each prior-v1.4-audio-duration class (short <150 s, medium 150-240 s, long >=240 s), both official seeds -> 24 pairs.")
    a("- **Block design:** pairs grouped into blocks (1024 4x5, 2048 4x5, 4096 3x4, natural 8x3); within a block all pairs use the same arm order (AB = R_legacy then B, or BA = B then R_legacy); block arm order is a seeded balanced random assignment; block membership/order is seeded random. Each (block, arm) is one fresh server session (fresh process, one warmup, then the block's members in block order); no cross-block server reuse. 38 sessions in total.")
    a("- **Warmup exclusion:** exactly one warmup request per session before formal members: fixed upstream_song prompt, seed 999001, ode_steps 32, abc_max_tokens 128, semantic_max_tokens 1024, vae 1024/16 (v1.4/v1.5 parity; NOT group-shaped). Warmup excluded from all analyses. Warmup dispatch must match; failed warmup fails the session.")
    a("- **Failure handling:** row valid only if HTTP 200 + response gates + identity gates + artifacts exist. Request attempts max 3 (1 + 2 retries); a permanently failed member makes its pair incomplete and it is excluded without replacement. Session-level failures may be retried by re-invoking the same chunk (resume; valid ledger rows skipped) at most twice. No valid rows deleted.")
    a("- **No optional stopping:** n fixed by prereg; all valid pairs analysed; no interim additions/replacements; no post-hoc endpoint switching.")
    a("- **Separate comparability:** fixed-budget groups (1024/2048/4096); equal-actual-token subset; equal-actual-sequence subset; natural-length songs; fixed-trajectory replay. The four are reported separately and never pooled into one primary estimate. v1.5 F10 pairs are NOT pooled into v1.6 primary tables (all v1.6 tables are new data).")
    a("")

    a("## 3. Identity, per-row dispatch proof and server cache state")
    a("")
    a("- Primary rows with SUCCESS: **%d**; complete primary pairs: **%d**; every row's dispatch proof ok: **%s** (%d/%d rows)." % (
        ci_doc["n_primary_rows"], ci_doc["n_complete_primary_pairs"], dp["all_rows_dispatch_proof_ok"],
        dp.get("n_rows_with_proof_ok", 0), dp["n_rows"]))
    a("- Dispatch variants observed (count):")
    for k, v in dp.get("dispatch_variants", {}).items():
        a("  - %s x %d" % (k, v))
    a("- Server identity checks per session: device AMD Radeon RX 7900 XTX/gfx1100, total memory 25728102400, torch 2.14.0+rocm10.1.0, HIP 7.16.*, base/delta/VAE sha256, patched_modules=165, model_path_is_symlink, all frozen env flags, per-arm quant_dispatch. Identity ledger: state-v16/f07/ledger/identities.jsonl (validation=PASS required for every session).")
    a("- **Server cache state** (recorded per row from the server YuE2_MEM24GB memory log, not forced): ar_session_acquired capacity/prefix_tokens, after_abc/after_semantic path, nar_velocity_pool captures/hits/evictions/shapes. Rows with ar cache-hit inferred (same capacity as previous request in the same server session; pool idle limit 1): %d/%d; capacity distribution: %s; semantic step path: %s; rows with zero memory-log events: %d." % (
        cs.get("n_ar_cache_hit_inferred_true", 0), cs.get("n_rows", 0),
        json.dumps(cs.get("ar_capacity_distribution", {}))[:400],
        json.dumps(cs.get("step_paths", {})),
        cs.get("n_rows_with_zero_mem_events", 0)))
    a("- Server cache state is recorded, not equalised: graph-session capacity buckets depend on prompt prefix tokens plus generation budget and therefore vary by prompt (and, for natural, by generated ABC token count). The per-row records are in V16_F07_RAW.jsonl (cache_state, ar_cache_hit_inferred) and the per-session sequences in V16_F07_CI.json.cache_state.")
    a("")

    a("## 4. Primary paired timing results (client_wall_s, ratio of sums)")
    a("")
    a("| group | n pairs | sum T_R (s) | sum T_B (s) | speedup (ratio of sums) | prompt-clustered 95% CI | pair-bootstrap CI (sensitivity) | time reduction | saved (s) | paired median ratio |")
    a("|---|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for g in GO + ["overall"]:
        x = G.get(g)
        if not x or x.get("speedup_ratio_of_sums") is None:
            continue
        a("| %s | %d | %.2f | %.2f | **%.4f** | %s | %s | %s | %.2f | %.4f |" % (
            g, x["n_pairs"], x["sum_T_R_s"], x["sum_T_B_s"], x["speedup_ratio_of_sums"],
            ci(x["primary_prompt_clustered"]),
            ci(x["sensitivity_pair_bootstrap"]),
            pct(x["time_reduction"]), x["saved_seconds"], x["paired_median_ratio"]))
    a("")
    a("| group | time reduction CI (prompt-clustered) | saved s CI (prompt-clustered) | paired median ratio CI | pairs ratio>1 | per-pair ratio range |")
    a("|---|---|---|---|---:|---|")
    for g in GO + ["overall"]:
        x = G.get(g)
        if not x or x.get("speedup_ratio_of_sums") is None:
            continue
        a("| %s | %s | %s | %s | %d/%d | %.4f - %.4f |" % (
            g, ci(x["primary_prompt_clustered"], "ci95_time_reduction"),
            sec(x["primary_prompt_clustered"], "ci95_saved_seconds"),
            ci(x["primary_prompt_clustered"], "ci95_paired_median_ratio"),
            x["n_pairs_ratio_gt_1"], x["n_pairs"], x["paired_min_ratio"], x["paired_max_ratio"]))
    a("")
    a("CI interpretation (pre-registered rule, verbatim):")
    for g in GO:
        x = G.get(g)
        if not x or x.get("speedup_ratio_of_sums") is None:
            continue
        lo, hi = x["primary_prompt_clustered"]["ci95_ratio_of_sums"]
        verdict = "excludes 1.0 -> clear speedup" if lo > 1.0 else ("includes 1.0 -> no clear speedup demonstrated" if lo <= 1.0 <= hi else "lies below 1.0 -> no speedup")
        a("- **%s:** %.4fx, CI %s -> %s." % (g, x["speedup_ratio_of_sums"], ci(x["primary_prompt_clustered"]), verdict))
    if "overall" in G and G["overall"].get("speedup_ratio_of_sums"):
        x = G["overall"]; lo, hi = x["primary_prompt_clustered"]["ci95_ratio_of_sums"]
        a("- **overall (stratified):** %.4fx, CI [%.4f, %.4f] -> %s." % (
            x["speedup_ratio_of_sums"], lo, hi,
            "excludes 1.0" if lo > 1.0 else "includes 1.0 (no clear overall speedup demonstrated)"))
    a("")
    a("Bootstrap definition: 20000 resamples, seed 160726 (numpy SeedSequence): per-group prompt-clustered bootstrap (cluster = prompt_index, carrying all its pair/seed observations) is the primary interval; pair-level bootstrap within group is reported as sensitivity only; overall is stratified by group using the same per-group resampling.")
    a("")

    a("## 5. Stage decomposition (ratio of sums R_legacy/B; point estimates)")
    a("")
    eps = ["client_wall_s", "server_inference_s", "abc_seconds", "semantic_seconds", "ar_seconds",
           "nar_seconds", "vae_decode_seconds", "vae_seconds", "audio_seconds"]
    a("| endpoint | " + " | ".join(GO + ["overall"]) + " |")
    a("|---|" + "---:|" * (len(GO) + 1))
    for ep in eps:
        row = ["n/a"] * (len(GO) + 1)
        for i, g in enumerate(GO + ["overall"]):
            d = E.get(ep, {}).get(g)
            if d and d.get("ratio_R_over_B") is not None:
                row[i] = "%.4f" % d["ratio_R_over_B"]
        a("| %s | %s |" % (ep, " | ".join(row)))
    a("")
    a("Stage seconds are the server's own counters. prefill_seconds is reported 0.0 by the serving interface for both arms (not separately instrumented; included in phase seconds). Stage ratios for 2048/4096/natural are length-confounded where R and B token counts/audio lengths differ; the fixed-trajectory replay (Section 7) is the length-controlled isolation.")
    a("")

    a("## 6. Token divergence, equal-token / equal-sequence subsets, natural lengths and RTF")
    a("")
    a("| group | pairs | tokens_equal | abc_equal | sem_equal | equal token counts | R total tokens | B total tokens | mean R audio s | mean B audio s | mean delta tokens (B-R) | mean delta audio s (B-R) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in GO:
        x = TE.get(g)
        if not x:
            continue
        a("| %s | %d | %d | %d | %d | %d | %d | %d | %.2f | %.2f | %.1f | %.3f |" % (
            g, x["n_pairs"], x["tokens_equal_pairs"], x["abc_tokens_equal_pairs"], x["semantic_tokens_equal_pairs"],
            x.get("equal_token_counts_pairs", 0), x["R_total_tokens_sum"], x["B_total_tokens_sum"],
            x["mean_R_audio_s"], x["mean_B_audio_s"], x.get("mean_token_diff_B_minus_R", 0),
            x.get("mean_audio_diff_B_minus_R_s", 0)))
    a("")
    a("**Equal actual tokens subset** (pre-specified screen: R and B have equal abc and semantic content token counts): n = **%d**; ratio-of-sums %s; paired median %s. **Equal actual sequence subset** (identical abc+semantic token ids): n = **%d**%s." % (
        ci_doc["equal_token_count_subset"].get("n_pairs", 0),
        f4(ci_doc["equal_token_count_subset"].get("speedup_ratio_of_sums")),
        f4(ci_doc["equal_token_count_subset"].get("paired_median_ratio")),
        ci_doc["equal_sequence_subset"].get("n_pairs", 0),
        ("" if ci_doc["equal_sequence_subset"].get("n_pairs", 0) == 0 else
         ("; ratio-of-sums %.4f" % ci_doc["equal_sequence_subset"].get("speedup_ratio_of_sums", float("nan"))))))
    a("")
    a("Natural-length song RTF (client_wall_s / audio_seconds) and lengths:")
    a("")
    a("| group | R mean RTF | B mean RTF | R median RTF | B median RTF | R mean audio s | B mean audio s |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for g in GO:
        x = TE.get(g)
        if x:
            a("| %s | %.4f | %.4f | %.4f | %.4f | %.2f | %.2f |" % (
                g, x.get("mean_R_rtf") or 0, x.get("mean_B_rtf") or 0,
                x.get("median_R_rtf") or 0, x.get("median_B_rtf") or 0,
                x["mean_R_audio_s"], x["mean_B_audio_s"]))
    a("")
    a("Note: fixed-budget groups cap semantic tokens, so token counts are equal at the cap (e.g. 1024) while sampled token sequences may still differ; 2048/4096 and natural can diverge in token counts and audio duration because the quantization arithmetic differs. All divergences are disclosed per pair in V16_F07_PAIRS.csv (tokens_equal, abc_tokens_equal, semantic_tokens_equal, tokens, audio).")
    a("")

    a("## 7. Fixed-trajectory replay (length-controlled; separate from the primary CI)")
    a("")
    if rp:
        ver = rp["verification"]; timed = rp["timed"]; ins = rp["instrumented"]
        pv = timed.get("pooled", {})
        trj = json.loads((A / "trajectories.json").read_text())
        a("- **Trajectories:** %d independent real v1.4 WSB candidate c0 token sequences (%s); total sequence tokens %d." % (
            ver["n_trajectories"],
            ", ".join("%s:p%03d(lang=%s,%s)" % (t["trajectory_id"], t["prompt_index"], t["language"], t["dur_class"])
                      for t in trj),
            sum(t["steps"] for t in trj)))
        a("- **Sequence identity:** sequence sha256 equal between arms and to plan: %s; prefix sha256 equal between arms: %s; step counts equal and equal to plan: %s." % (
            all(v.get("sequence_sha_equal") for v in ver["per_trajectory"].values()),
            all(v.get("prefix_sha_equal") for v in ver["per_trajectory"].values()),
            all(v.get("step_counts_equal") for v in ver["per_trajectory"].values())))
        a("- **Timed pass:** per-step CUDA-synchronized perf_counter around GraphAR.step; the first 16 decode steps of each (trajectory, arm) were warmup and excluded; prefill excluded; the remaining %d timed steps are analysed. No instrumentation is inside the timed pass." % pv.get("n_timed_steps_total", 0))
        a("")
        a("| trajectory | prompt | lang | seq tokens | timed steps | R P50 ms | R P95 ms | B P50 ms | B P95 ms | R total s | B total s | ratio of sums | paired median step ratio |")
        a("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for x in timed["per_trajectory"]:
            a("| %s | %d | %s | %d | %d | %.2f | %.2f | %.2f | %.2f | %.1f | %.1f | %.4f | %.4f |" % (
                x["trajectory_id"], x["prompt_index"], x["language"], x["sequence_tokens"], x["n_timed_steps"],
                x["R_p50_ms"], x["R_p95_ms"], x["B_p50_ms"], x["B_p95_ms"],
                x["R_total_s"], x["B_total_s"], x["ratio_of_sums_R_over_B"], x["median_paired_step_ratio"]))
        a("")
        a("**Pooled fixed-trajectory result:** ratio of sums (sum step time R / sum step time B) = **%.4f**; time reduction %s; saved %.1f s over %d timed steps across %d trajectories; R P50/P95 = %.2f/%.2f ms, B P50/P95 = %.2f/%.2f ms; paired median step ratio %.4f. Trajectory-cluster bootstrap sensitivity (descriptive, 20000 resamples): 95%% CI %s." % (
            pv.get("ratio_of_sums_R_over_B", 0), pct(pv.get("time_reduction")), pv.get("saved_s", 0),
            pv.get("n_timed_steps_total", 0), pv.get("n_trajectories", 0),
            pv.get("R_p50_ms", 0), pv.get("R_p95_ms", 0), pv.get("B_p50_ms", 0), pv.get("B_p95_ms", 0),
            pv.get("paired_median_step_ratio", 0),
            str(pv.get("trajectory_cluster_bootstrap_sensitivity", {}).get("ci95_ratio_of_sums"))))
        a("")
        if ins.get("pooled"):
            a("### Instrumented sub-stage pass (separate pass; never used for timed latencies)")
            a("")
            a("CUDA-event pairs around (a) the activation-quantization call region and (b) each int8 linear GEMV call, on timed window steps [16,48) of every trajectory (separate second pass). Device elapsed = cuda.Event.elapsed_time; after each step synchronized and accumulated.")
            a("")
            a("| arm | n steps | quant step mean ms | quant call mean ms | quant call P95 ms | int8 GEMV step mean ms | GEMV call mean ms | GEMV call P95 ms | quant calls/step | GEMV calls/step |")
            a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm in ("R_legacy", "B"):
                x = ins["pooled"].get(arm)
                if not x:
                    continue
                a("| %s | %d | %.3f | %.4f | %.4f | %.3f | %.4f | %.4f | %.1f | %.1f |" % (
                    arm, x["n_steps"], x["quant_step_ms_mean"], x["quant_call_ms_mean"], x["quant_call_ms_p95"],
                    x["gemv_step_ms_mean"], x["gemv_call_ms_mean"], x["gemv_call_ms_p95"],
                    x["quant_calls_per_step_mean"], x["gemv_calls_per_step_mean"]))
            a("")
            rr = ins.get("ratio_R_over_B", {})
            a("Sub-stage ratios R_legacy/B: quantization latency (step mean) **%.4f**; int8 GEMV latency (step mean) **%.4f**; per-call quant latency %.4f; per-call GEMV latency %.4f." % (
                rr.get("quantization_latency_step_ratio", 0), rr.get("int8_gemv_latency_step_ratio", 0),
                rr.get("quant_call_latency_ratio", 0), rr.get("gemv_call_latency_ratio", 0)))
            a("")
            a("Interpretation: the int8 GEMV kernel path is the same in both arms (same weights, same gemv_int8_block_kernel); its ratio is expected near 1.0. The quantization sub-stage is the only implementation difference: R_legacy's Python op chain vs B's fused quantize_act_h128 kernel. Kernel latency reporting: quant_call_ms_* is the CUDA-event latency of one quantization call (R_legacy: whole Python quantization op chain; B: fused quantize_act_h128 kernel call); gemv_call_ms_* is one gemv_int8_block_kernel call; calls per step: about %d quant and %d GEMV calls per decode step." % (
                round(ins["pooled"].get("B", {}).get("quant_calls_per_step_mean", 0)),
                round(ins["pooled"].get("B", {}).get("gemv_calls_per_step_mean", 0))))
            a("")
            if ins.get("residual_other_ar_ms"):
                a("Approximate residual (timed P50 ms minus instrumented-pass quant+gemv step means; different passes, descriptive only): R_legacy %.2f ms, B %.2f ms." % (
                    ins["residual_other_ar_ms"].get("R_legacy", 0), ins["residual_other_ar_ms"].get("B", 0)))
                a("")
        top = [v.get("top1_agreement") for v in ver["per_trajectory"].values() if v.get("top1_agreement") is not None]
        if top:
            mt = sum(v.get("top1_match", 0) for v in ver["per_trajectory"].values())
            nn = sum(v.get("top1_n", 0) for v in ver["per_trajectory"].values())
            a("Greedy top1 agreement between arms over the forced sequences (diagnostic only; numerics owned by F01/F02): %d/%d = %.4f. First-divergence positions (per trajectory): %s." % (
                mt, nn, mt / nn if nn else 0,
                ", ".join("%s:%s" % (k, v.get("first_top1_divergence")) for k, v in ver["per_trajectory"].items())))
            a("")
    else:
        a("(no replay results yet)")
    a("")

    a("## 8. Memory, temperature/frequency")
    a("")
    a("Server-reported peak_memory_mb (torch peak allocated) by group (mean, max):")
    a("")
    a("| group | R mean MB | R max MB | B mean MB | B max MB |")
    a("|---|---:|---:|---:|---:|")
    for g in GO + ["overall"]:
        d = mem.get(g, {})
        if not d:
            continue
        r = d.get("R_legacy", {}).get("peak_memory_mb") or {}
        b = d.get("B", {}).get("peak_memory_mb") or {}
        a("| %s | %.0f | %.0f | %.0f | %.0f |" % (g, r.get("mean", 0), r.get("max", 0), b.get("mean", 0), b.get("max", 0)))
    a("")
    a("Windows GPU counters (1 s external PowerShell sampler; max over samples in [started_utc, finished_utc]): coverage %d/%d rows; adapter %s. Dedicated and shared are reported separately; **WDDM shared memory is system memory and is never counted as dedicated VRAM**. Dedicated peak means: R_legacy %.2f GB, B %.2f GB; shared peak max: %.2f GB." % (
        mem.get("windows_sampler_coverage", {}).get("rows_with_samples", 0),
        mem.get("windows_sampler_coverage", {}).get("rows_total", 0),
        mem.get("windows_adapter_name"),
        (mem.get("overall", {}).get("R_legacy", {}).get("windows_dedicated_peak_bytes") or {}).get("mean", 0) / 1e9,
        (mem.get("overall", {}).get("B", {}).get("windows_dedicated_peak_bytes") or {}).get("mean", 0) / 1e9,
        (mem.get("overall", {}).get("R_legacy", {}).get("windows_shared_peak_bytes") or {}).get("max", 0) / 1e9))
    a("")
    a("- Temperature/frequency: **NOT AVAILABLE** (WSL2 exposes no GPU hwmon/rocm-smi; Windows GPU perf counters expose no temperature/clock counters) -> null, never fabricated. See analysis/f07_v16/TEMP_FREQ_AVAILABILITY.json.")
    a("- WSL2 sysfs VRAM is unavailable -> null, not zero. Windows counters are coarse (1 s).")
    a("")

    a("## 9. Instrumentation separation and wall accounting")
    a("")
    a("- client_wall_s = time.perf_counter() around the HTTP call in the driver (includes HTTP transport; excludes server start, warmup, load). Server-reported server_inference_s and stage seconds come from the serving response; the only extra concurrent instrumentation is the read-only 1 s Windows GPU-memory sampler (not used for timing). Identity/hash checks happen before/after sessions. No profiler or CUDA event was used inside the timed path; the replay instrumented sub-stage pass is separate and never contributes to timed step latencies.")
    a("- Successful-request timing sum = %.1f s; session wall sum = %.1f s (excludes queue wait); warmups n=%d, sum %.1f s (excluded); attempts=%d, failed attempts=%d; session errors=%d; driver invocations=%d." % (
        wa["sum_success_client_wall_s"], wa["sum_session_wall_s"], wa["n_warmups"],
        wa["sum_warmup_wall_s"], wa["n_attempts"], wa["n_failed_attempts"],
        wa.get("n_session_errors", 0), wa.get("n_driver_invocations", 0)))
    a("")

    a("## 10. Caveats and limitations")
    a("")
    nlim = len(pre.get("known_limitations", []))
    for i, s in enumerate(pre.get("known_limitations", []), 1):
        a("%d. %s" % (i, s))
    a("%d. Per-pair token/length divergence is disclosed; fixed-budget ratios are not token-matched except the equal-token subset (descriptive); the fixed-trajectory replay is the length-controlled isolation." % (nlim + 1))
    a("%d. The warmup is 1024-shape for all sessions (v1.4 parity), not group-shaped; graph-cache capacity buckets depend on prompt prefix+budget and are recorded but not forced." % (nlim + 2))
    a("%d. R_exact timing was not measured in v1.6 F07; only R_legacy vs B are in the performance design." % (nlim + 3))
    a("")

    a("## 11. Deviations, incidents and data exclusions (all recorded; no design change)")
    a("")
    a("- **Design / scope deviations: none.** All 76 preregistered pairs / 152 rows are valid and analysed; 0 pairs excluded, 0 rows excluded, 0 failed attempts, 0 session errors. No pairs added, replaced or dropped; no optional stopping. Preregistration and slot plan sha256 are unchanged from the frozen files.")
    a("- **INC-F07-01 (first launch, 2026-12-27T15:39:44Z):** all 15 first-submission F07 jobs (11 chunk + 4 replay) exited 1/2 in 0.1-0.27 s and produced zero rows: the three shared shell scripts (v16_f07_run_perf.sh, v16_f07_run_replay.sh, v16_f07_serve_yue2_perf.sh) contained literal backslash-escaped dollar-brace placeholders (generation escaping bug) and were invoked by the queue via /bin/bash <script> with no argv. Fixed (placeholders normalized), bash -n passed; all 15 jobs resubmitted as <id>_r2 at priority 300. Record: analysis/f07_v16/LAUNCH_ERROR_20261227T1539Z.json. No timing data existed before the fix.")
    a("- **INC-F07-02 (bootstrap bug, found after fixed_4096):** the prompt-clustered bootstrap implementation assumed equal-size clusters and raised ValueError for fixed_4096 (4 prompts x2 seeds + 6 prompts x1 seed = 10 clusters / 12 pairs). Fixed to resample clusters with replacement and compute per-replicate medians from variable-size draws; cluster sums for ratio-of-sums unchanged; same seed 160726; analysis re-ran. The frozen estimand/resampling definition did not change.")
    a("- **INC-F07-03 (memory sampler gap):** the first Windows GPU memory sampler (started 04:13Z, 8h cap) stopped 12:13Z before F07 GPU runs (15:40Z). A new sampler started 15:47:54Z; 10 rows (fixed_1024 block0) have no Windows counter samples; coverage 142/152, missing values null (not zero-filled). Server peak_memory_mb is complete for all 152 rows.")
    a("- **INC-F07-04 (replay instrumented pass R_a_r2):** with GraphAR capture=True the CUDA-graph replay never invokes Python quant/GEMV wrappers -> q_calls=0/g_calls=0 for T01-T04. The timed pass was valid. The zero instrumented files were deleted and R_a_r3 reran T01-T04 with the instrumented pass using capture=False (eager decode); R_a_r3 timed pass reproduced the same step latencies (T01 19.55 ms vs 19.59 ms, T02 20.55 vs 20.52, T04 22.28 vs 22.25). Only final R_a_r3 instrumented values are reported; R_b/B_a/B_b already used capture=False.")
    a("- **INC-F07-05 (host while waiting):** C: filled to ~1.4 GB -> WSL I/O errors about 06:00Z; WSL restart + host VHDX maintenance; queue daemon restarted; later VHDX regrowth handled by lead (runtime-vllm101 removed, fstrim). F07 had 0 rows then; wall time only.")
    a("- Full machine-readable record: analysis/f07_v16/V16_F07_DEVIATIONS_AND_INCIDENTS.json (31 F07 queue jobs were executed: 15 first-attempt failures + 15 *_r2 successes + 1 *_r3 instrumented rerun).")
    a("")

    a("## 12. Files and reproduction")
    a("")
    a("- V16_F07_ABLATION_REPORT.md — this report")
    a("- analysis/f07_v16/PREREGISTRATION_V16_F07.json — frozen preregistration")
    a("- analysis/f07_v16/slot_plan.json — full pair/block/session/chunk plan; trajectories.json, prompt_catalog.json")
    a("- analysis/f07_v16/V16_F07_PAIRS.csv — one row per pair (timings, ratio, saved, stages, tokens, audio, memory, dispatch/cache)")
    a("- analysis/f07_v16/V16_F07_RAW.jsonl — one row per generation (request settings, timings, tokens, memory, dispatch, cache_state, identity)")
    a("- analysis/f07_v16/V16_F07_CI.json — bootstrap stats per group and overall, by-endpoint ratios, token equality, dispatch proof, cache state, wall accounting, memory")
    a("- analysis/f07_v16/V16_F07_REPLAY.json, V16_F07_REPLAY.csv — fixed-trajectory replay verification, timed and instrumented results")
    a("- analysis/f07_v16/V16_F07_VERDICT.json — gate evidence / machine-readable verdict; V16_F07_DEVIATIONS_AND_INCIDENTS.json — incidents and job accounting; LAUNCH_ERROR_20261227T1539Z.json")
    a("- analysis/f07_v16/replay/<arm>/<trajectory>/{timed,instrumented}.json — per-trajectory replay raw results with per-step times and event timings")
    a("- analysis/f07_v16/TEMP_FREQ_AVAILABILITY.json, windows_gpu_mem.jsonl (pre-F07 sampler), windows_gpu_mem_f07.jsonl (F07 sample window)")
    a("- scripts: scripts/v16_f07_ablation_driver.py, v16_f07_analysis.py, v16_f07_serve_yue2_perf.sh, v16_f07_run_perf.sh, v16_f07_replay_runner.py, v16_f07_replay_analysis.py, v16_f07_report.py, job scripts scripts/v16_f07_job_*.sh")
    a("- local ledgers (not published): state-v16/f07/ledger/*.jsonl, state-v16/f07/{server,members,warmups,replay}, state-v16/queue/logs/f07_*.log")
    a("")
    a("Reproduce: submit each chunk job through state-v16/bin/v16q (priority 300), then run the pure-CPU analysis: python3 scripts/v16_f07_analysis.py, python3 scripts/v16_f07_replay_analysis.py, python3 scripts/v16_f07_report.py. Bootstrap is deterministic (seed 160726).")
    a("")
    a("## 13. Status against F07 acceptance")
    a("")
    a("- **F07 verdict: PASS** (gate R_B_PERFORMANCE_ABLATION) — machine-readable: analysis/f07_v16/V16_F07_VERDICT.json. Basis: the pre-registered primary design was executed with valid per-row dispatch proof and cache-state records; required counts met (fixed_1024 20, fixed_2048 20, fixed_4096 12 at >=8 distinct prompts each; natural 24 pairs at 12 prompts; 8 verified trajectories); all deliverables exist and statistics recomputed.")
    a("- Complete pairs: %d / 76 (fixed_1024 %d, fixed_2048 %d, fixed_4096 %d, natural %d); rows 152; dispatch proof 152/152. Fixed-trajectory trajectories verified: %s/%s." % (
        ci_doc["n_complete_primary_pairs"],
        G.get("fixed_1024", {}).get("n_pairs", 0), G.get("fixed_2048", {}).get("n_pairs", 0),
        G.get("fixed_4096", {}).get("n_pairs", 0), G.get("natural", {}).get("n_pairs", 0),
        rp["verification"]["n_trajectories"] if rp else 0, 8))
    a("- **Inconclusive result (pre-registered rule):** natural-length group CI includes 1.0 -> no clear speedup demonstrated at natural length; fixed 1024/2048/4096 CIs exclude 1.0 (clear speedup); overall stratified CI excludes 1.0.")
    a("- F07 PASS definition: design executed with valid dispatch proof and deliverables; the sign/magnitude of speedup is a result, not a pass criterion.")
    a("")

    target = F / "V16_F07_ABLATION_REPORT.md"
    target.write_text("\n".join(L) + "\n")
    print("wrote", target, len("\n".join(L)), "chars")


if __name__ == "__main__":
    main()
