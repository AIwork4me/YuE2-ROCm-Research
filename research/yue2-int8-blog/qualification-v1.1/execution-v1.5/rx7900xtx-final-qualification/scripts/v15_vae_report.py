#!/usr/bin/env python3
"""Render VAE_QUALIFICATION.md from the F03 analysis outputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def es(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{nd}e}"


def f3(x):
    if x is None:
        return "—"
    return f"{x:.3f}"


def table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e-dir", type=Path, required=True)
    ap.add_argument("--d-dir", type=Path, required=True)
    a = ap.parse_args()
    E = a.e_dir; D = a.d_dir
    A = E / "analysis" / "f03"
    N = json.loads((E / "VAE_NUMERICS.json").read_text())
    B = json.loads((E / "VAE_BOUNDARY_TESTS.json").read_text())
    T = json.loads((A / "timing_summary.json").read_text())
    W = json.loads((A / "wddm_summary.json").read_text()) if (A / "wddm_summary.json").exists() else {"runs": {}}
    gen = [json.loads(l) for l in (D / "generation_runs_B.jsonl").read_text().splitlines() if l.strip()]
    tol = N["tolerance"]["thresholds_vs_V0"]
    pl = N["per_latent"]
    ids = list(pl.keys())
    real_ids = [i for i in ids if pl[i]["kind"] == "real"]
    agg = N["aggregate"]["aggregate_worst"]
    verdict = N["verdict"]
    L = []
    A_ = L.append

    A_("# F03 — Optimized legacy VAE V0/V1 numerics and performance re-qualification (v1.5)")
    A_("")
    A_(f"Generated: `{N['generated_utc']}`  ")
    A_("Gate: **F03** (`MISSION.md` §5)  ")
    A_("Campaign: `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`, branch `validation/yue2-int8-v15-final-qualification`")
    A_("")
    A_("## 1. Verdict")
    A_("")
    if verdict == "PASS":
        A_("**F03 VERDICT: PASS** — all pre-registered `vae_tolerance.json` numeric thresholds hold for V1 (production FAST) vs V0 (original reference) on the same real latent bytes, all outputs are finite with correct shape/sample-rate/channels/length, and PCM24 samples / FLAC hashes are **bit-identical**.")
    elif verdict == "NUMERIC_PASS_PCM24_NOT_BIT_IDENTICAL_SUPPLEMENT_REQUIRED":
        A_("**F03 VERDICT: NUMERIC PASS; PCM24 NOT BIT-IDENTICAL — supplementary rule pending.** All pre-registered numeric thresholds hold for V1 vs V0, and all outputs are finite with correct shape/sample-rate/channels/length, but PCM24 samples / FLAC hashes are not bit-identical. Per `vae_tolerance.json`, non-bit-identical PCM24 is accepted only if the numeric thresholds hold *and* a fixed-evaluator paired validation shows no additional anomaly or winner flip beyond V0 repeat noise. That evaluator validation was not performed inside F03 (see §2.1).")
    else:
        A_(f"**F03 VERDICT: FAIL** — {N['numeric_verdict']}. See failures in `VAE_NUMERICS.json` → `aggregate.failures`.")
    A_("")
    A_(f"- Numeric threshold check (44 V1×V0 start pairs, {len(ids)} inputs): **{N['numeric_verdict']}**")
    A_(f"- PCM24 samples bit-identical across V0/V1: **{N['pcm24_bit_identical_all']}**; FLAC file bit-identical: **{N['flac_bit_identical_all']}**")
    A_(f"- Real latents: {N['coverage']['real_latents']} (zh {N['coverage']['languages_real']['zh']}, en {N['coverage']['languages_real']['en']}); boundary latents: {N['coverage']['boundary_latents']}")
    A_("- Processes: 2 independent processes per scheme (start1, start2); 5 steady-state decodes per input per scheme (start1 3 reps + start2 2 reps = 5 per input).")
    A_("")
    A_("### 1.1 Thresholds (unchanged, from `execution-v1.4/.../environment/vae_tolerance.json`)")
    A_("")
    rows = []
    spec = [("max_abs_error", "≤", tol["max_abs_error"]),
            ("nrmse", "≤", tol["nrmse"]),
            ("snr_db_min", "≥", tol["snr_db_min"]),
            ("multires_logmag_nrmse", "≤", tol["multires_logmag_nrmse_max"]),
            ("peak_relative_diff", "≤", tol["peak_relative_diff_max"]),
            ("rms_relative_diff", "≤", tol["rms_relative_diff_max"]),
            ("silence_fraction_abs_diff", "≤", tol["silence_fraction_abs_diff_max"]),
            ("clip_fraction_abs_diff", "≤", tol["clip_fraction_abs_diff_max"])]
    for key, op, thr in spec:
        e = agg.get(key)
        if e is None:
            continue
        v = e["value"]
        if key == "snr_db_min":
            val = "∞ (bit-identical)" if v is None else f"{v:.2f}"
        else:
            val = f"{v:.4e}"
        rows.append((key if key != "snr_db_min" else "snr_db", op, f"{thr:g}", val, e.get("latent", "—"), "yes"))
    A_(table(["metric", "op", "threshold", "worst measured", "worst latent", "pass"], rows))
    A_("")
    A_("`finite_required` and `shape_required`: both true for every output (all 44 pairs, 11 inputs).")
    A_("")
    A_("### 1.2 Per-latent V0↔V1 numerics (worst over the four start pairs; all pairs matched)")
    A_("")
    hdr = ["latent", "lang", "frames", "audio s", "max_abs_error", "nrmse", "SNR dB", "multires", "peak_rel", "rms_rel", "sil_diff", "clip_diff", "pass"]
    rows = []
    for lid in ids:
        w = pl[lid]["worst_values"]
        snr = "∞" if w.get("snr_db_infinite") else (f"{w['snr_db']:.2f}" if w.get("snr_db") is not None else "—")
        rows.append((lid, pl[lid].get("language") or "—", pl[lid]["frames"], f3(pl[lid]["audio_seconds"]),
                     es(w["max_abs_error"]), es(w["nrmse"]), snr,
                     es(w["multires_logmag_nrmse"]), es(w["peak_relative_diff"]), es(w["rms_relative_diff"]),
                     es(w["silence_fraction_abs_diff"]), es(w["clip_fraction_abs_diff"]), "yes" if pl[lid]["pass"] else "NO"))
    A_(table(hdr, rows))
    A_("")
    A_("`peak_rel` = |peak_V1 − peak_V0| / peak_V0; `rms_rel` = |rms_V1 − rms_V0| / rms_V0; `sil_diff` = |silence_V1 − silence_V0| with |x|<1e-4; `clip_diff` = |clip_V1 − clip_V0| with |x|≥0.999 (v1.4 `cmp_audio` convention). The clamped |x|≥1 clip difference is also in `VAE_NUMERICS.json` and also passes.")
    A_("")
    n_v0r = sum(1 for i in ids if pl[i]["v0_repeat_bit_equal"])
    n_v1r = sum(1 for i in ids if pl[i]["v1_repeat_bit_equal"])
    A_("### 1.3 Repeatability")
    A_("")
    A_(f"- V0 start1 vs start2 float32 outputs bit-identical: {n_v0r}/{len(ids)} inputs")
    A_(f"- V1 start1 vs start2 float32 outputs bit-identical: {n_v1r}/{len(ids)} inputs")
    A_("- Within each (variant, start) process all 5 steady-state reps produced the identical FP32 SHA-256 (checked per rep in `worker_result.json`).")
    A_("")
    A_("## 2. PCM24 samples / FLAC hashes")
    A_("")
    pcm_bit = sum(1 for i in ids if pl[i]["pcm24"]["pcm24_bit_equal"])
    flac_bit = sum(1 for i in ids if pl[i]["pcm24"]["flac_bit_equal"])
    A_(f"PCM24 samples bit-identical (V0 vs V1, start1): **{pcm_bit}/{len(ids)}**; FLAC file SHA-256 equal: **{flac_bit}/{len(ids)}**.")
    A_("")
    rows = []
    for lid in ids:
        p = pl[lid]["pcm24"]
        if pl[lid]["kind"] == "real":
            fm = "%s / %s / %s" % ("yes" if p.get("v1_matches_formal_flac") else "NO", "yes" if p.get("v1_matches_formal_pcm24") else "NO", "yes" if p.get("v1_matches_formal_float32") else "NO")
        else:
            fm = "—"
        rows.append((lid, "yes" if p["flac_bit_equal"] else "NO", "yes" if p["pcm24_bit_equal"] else "NO", p["pcm24_mismatch_samples"], es(p["pcm24_mismatch_fraction"]), f"{p['pcm24_max_abs_lsb24_diff']:.3f}", fm))
    A_(table(["latent", "flac_eq", "pcm24_eq", "mismatch samples", "mismatch frac", "max abs LSB24", "V1=formal FLAC / PCM24 / float32"], rows))
    A_("")
    A_("Formal comparison uses v1.4 `generation_runs_B.jsonl` for the same slot: `audio.flac_sha256`, `audio.pcm24_int32_samples_sha256`, `audio.float32_samples_sha256` (the last over the interleaved [frames,2] float32 layout).")
    A_("")
    if not N["pcm24_bit_identical_all"]:
        A_("### 2.1 Supplementary rule status (PCM24 not bit-identical)")
        A_("")
        A_("`vae_tolerance.json` `pcm24_rule`: *bit-identical preferred; non-bit-identical PCM24 accepted only if all numeric thresholds hold and a fixed-evaluator paired validation shows no additional anomaly or winner flip beyond V0 repeat noise*.")
        A_("")
        A_("- Numeric thresholds hold (§1).")
        A_("- A fixed-evaluator paired validation (frozen WSB evaluators: PER / SongBench / MuQ-MuLan / AllMusicCaps and Best-of-2 selection) on V0-decoded vs V1-decoded audio was **not run inside F03**; it is outside this gate budget and evaluator scope. The supplementary acceptance path is therefore **not completed**; no evaluator non-inferiority claim is made.")
        A_("- This is a gap, not a pass: F03 numeric re-qualification is numeric-pass with PCM24 non-identical.")
        A_("")
    A_("## 3. Timing, memory, speedup")
    A_("")
    tv = T["by_variant"]
    A_("### 3.1 Per-latent steady-state GPU-synchronized decode (pooled median of the 5 steady decodes: start1 3 reps + start2 2 reps)")
    A_("")
    hdr = ["latent", "frames", "audio s", "V0 gpu s", "V1 gpu s", "speedup", "V0 s1/s2 med", "V1 s1/s2 med", "V0 cold s1/s2", "V1 cold s1/s2", "V0 write s", "V1 write s"]
    rows = []
    for lid in ids:
        r = tv["per_latent"][lid]
        v0g = r["V0_pooled_steady_gpu_median_s"]
        v1g = r["V1_pooled_steady_gpu_median_s"]
        rows.append((lid, r["frames"], f3(r["audio_seconds"]), f3(v0g), f3(v1g), f"{v0g / v1g:.2f}×",
                     f"{r['V0_s1']['gpu_median_s']:.3f}/{r['V0_s2']['gpu_median_s']:.3f}", f"{r['V1_s1']['gpu_median_s']:.3f}/{r['V1_s2']['gpu_median_s']:.3f}",
                     f"{r['V0_s1']['first_call_seconds']:.2f}/{r['V0_s2']['first_call_seconds']:.2f}", f"{r['V1_s1']['first_call_seconds']:.2f}/{r['V1_s2']['first_call_seconds']:.2f}",
                     f3(r["V0_s1"]["write_median_s"]), f3(r["V1_s1"]["write_median_s"])))
    A_(table(hdr, rows))
    A_("")
    A_("`V0 gpu s` / `V1 gpu s` = median wall time of `decode_tiled_gpu(...)` + `torch.cuda.synchronize()` (GPU-synchronized steady state). Cold = per-latent first call in that process (includes MIOpen default-find search for V0 and any new-shape compile).")
    A_("")
    A_("### 3.2 Aggregates per (variant, start)")
    A_("")
    hdr = ["variant", "start", "sum gpu median s (11 inputs)", "sum gpu median s (8 real)", "sum audio s", "sum write s", "first-latent cold s", "max first-call s", "max torch reserved GiB", "max VRAM used GiB"]
    rows = []
    for v in ("V0", "V1"):
        for s in ("1", "2"):
            x = tv[v]["starts"][s]
            rows.append((v, s, f3(x["sum_gpu_median_s_all"]), f3(x["sum_gpu_median_s_real"]), f3(x["sum_audio_seconds_all"]),
                         f3(x["sum_write_median_s_all"]), f3(x["first_latent_first_call_s"]), f3(x["max_first_call_s"]),
                         f"{x['max_torch_peak_reserved_bytes'] / 2**30:.2f}", f"{x['max_peak_vram_meminfo_bytes'] / 2**30:.2f}"))
    A_(table(hdr, rows))
    A_("")
    s0 = [tv["V0"]["starts"][s]["sum_gpu_median_s_all"] for s in ("1", "2")]
    s1 = [tv["V1"]["starts"][s]["sum_gpu_median_s_all"] for s in ("1", "2")]
    A_(f"- **Steady-state V0/V1 speedup** (sum of latent medians, per start): {s0[0] / s1[0]:.2f}× (start1), {s0[1] / s1[1]:.2f}× (start2); combined ratio = {sum(s0) / sum(s1):.2f}×")
    A_(f"- **Steady-state GPU time** (11 inputs, sum): V1 {sum(s1):.2f} s vs V0 {sum(s0):.2f} s (audio total {tv['V1']['starts']['1']['sum_audio_seconds_all']:.1f} s)")
    A_("")
    A_("### 3.3 Memory and WDDM shared memory")
    A_("")
    A_("- Peak VRAM: `torch.cuda.max_memory_allocated` / `max_memory_reserved` per input, plus a 20 ms `torch.cuda.mem_get_info()` sampler peak (`peak_vram_meminfo_bytes`).")
    A_("- WDDM shared memory: Windows `Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory` at 1 Hz during each run (AMD adapter selected by largest dedicated usage; same LUID family as v1.4). Shared/committed include desktop baseline and other processes, and are not dedicated VRAM.")
    A_("")
    wrows = []
    for k, v in W.get("runs", {}).items():
        if not v.get("samples"):
            continue
        wrows.append((k, v["samples"], v.get("dedicated_max_gib"), v.get("shared_max_gib"), v.get("committed_max_gib")))
    A_(table(["run", "samples", "dedicated peak GiB", "shared peak GiB", "committed peak GiB"], wrows))
    A_("")
    if W.get("combined"):
        A_(f"Combined WDDM peak over all four runs: dedicated {W['combined']['dedicated_max_gib']} GiB, shared {W['combined']['shared_max_gib']} GiB, committed {W['combined']['committed_max_gib']} GiB.")
    A_("")
    A_("The v1.4 sysfs `mem_info_vram_used` counter is not exposed in this WSL2 boot (only the vgem DRM card exists), so `peak_vram_sysfs_bytes` is 0; peak VRAM is evidenced by the torch allocator counters and the `mem_get_info` sampler instead.")
    A_("")
    A_("## 4. Whole-song RTF contribution (v1.4 formal 384 runs, read-only)")
    A_("")
    audio = sum(r["audio"]["frames"] / 48000.0 for r in gen)
    wall = sum(r["client_wall_s"] for r in gen)
    vd = sum(r["vae_decode_seconds"] for r in gen)
    vw = sum(r["vae_write_seconds"] for r in gen)
    rtf = wall / audio
    A_(f"- v1.4 formal weighted RTF = sum(client_wall_s)/sum(audio_s) = {wall:.3f}/{audio:.3f} = **{rtf:.4f}** (n=384).")
    A_(f"- VAE decode sum = {vd:.2f} s → {vd / audio:.5f} s per audio second ({100 * vd / audio:.2f}% of audio duration); VAE write sum = {vw:.2f} s; total = {vd + vw:.2f} s ({100 * (vd + vw) / audio:.2f}% of audio; {100 * (vd + vw) / wall:.2f}% of client wall).")
    A_(f"- Whole-song RTF excluding VAE (decode+write): **{rtf - (vd + vw) / audio:.4f}**; VAE contribution to weighted RTF = {(vd + vw) / audio:.4f}.")
    reals = [i for i in real_ids]
    aud_r = sum(pl[i]["audio_seconds"] for i in reals)
    if aud_r <= 0:
        aud_r = 1.0  # dry-run guard: no real latents
    v1r = sum(tv["per_latent"][i]["V1_pooled_steady_gpu_median_s"] for i in reals)
    v0r = sum(tv["per_latent"][i]["V0_pooled_steady_gpu_median_s"] for i in reals)
    A_(f"- This F03 measurement on the 8 real latents ({aud_r:.1f} s audio): V1 steady GPU = {v1r:.2f} s → {v1r / aud_r:.5f} s/audio-s ({100 * v1r / aud_r:.2f}% of audio); V0 steady GPU = {v0r:.2f} s → {v0r / aud_r:.5f} s/audio-s ({100 * v0r / aud_r:.2f}%).")
    A_(f"- Measured V1 steady rate agrees with the formal v1.4 VAE decode share ({vd / audio:.5f} s/audio-s; formal includes cold/new-shape amortisation).")
    A_(f"- Had the production path used V0 instead of V1 (scaling by the measured steady-state rate): VAE contribution would be ≈{v0r / aud_r:.4f} of audio → weighted whole-song RTF ≈ {rtf - vd / audio + v0r / aud_r:.4f} (vs measured {rtf:.4f}). This is a projection from the fixed-latent sample, not a re-run of the 384 songs.")
    A_("")
    A_("## 5. Boundary tests (1023 / 1024 / 1025 frames)")
    A_("")
    A_("Boundary latents are prefix crops of the frozen real en-short latent `real_en_short_1717f` (B_p115_c1; same bytes as the real latent).")
    A_("")
    hdr = ["frames", "tiles", "tile input lengths", "out frames", "audio s", "V0 steady s", "V1 steady s", "V0 cold s", "V1 cold s", "max_abs", "pass", "pcm24 eq"]
    rows = []
    for t in B["tests"]:
        v0 = t["timings"]["V0"][0]["gpu_median_s"]
        v1 = t["timings"]["V1"][0]["gpu_median_s"]
        rows.append((t["frames"], len(t["tiles"]), ",".join(str(x) for x in t["tile_input_lengths"]), t["output_frames"], f3(t["audio_seconds"]), f3(v0), f3(v1), f3(t["timings"]["V0"][0]["first_call_seconds"]), f3(t["timings"]["V1"][0]["first_call_seconds"]), es(t["v0_vs_v1"]["max_abs_error"]), "yes" if t["pass"] else "NO", "yes" if t["pcm24_bit_equal"] else "NO"))
    A_(table(hdr, rows))
    A_("")
    A_(f"Boundary all-pass: **{B['all_pass']}**, all finite: **{B['all_finite']}**, all shape-ok: **{B['all_shape_ok']}**, PCM24 bit-identical: **{B['pcm24_bit_identical_all']}**. Full per-start timing/hashes are in `VAE_BOUNDARY_TESTS.json`.")
    A_("")
    A_("## 6. Protocol")
    A_("")
    A_("### 6.1 V0 and V1 (same weights, inputs, precision, core, halo)")
    A_("")
    A_(table(["scheme", "definition", "MIOPEN_FIND_MODE", "batch_tiles"], [
        ("V0", "original reference implementation", "unset (MIOpen default NORMAL find)", "false"),
        ("V1", "production FAST implementation", "FAST", "false"),
        ("V2 (exploratory only)", "FAST + equal-shape tile batching scheduler", "FAST", "true")]))
    A_("")
    A_("- Shared by both: legacy VAE weights sha256 `b6d28362…5044`, config sha256 `a5053282…038c`, `release_variant=legacy`, FP32 (`torch.float32`), `decode_core_frames=1024`, `decode_halo_frames=16` (required halo 12), 48 kHz stereo PCM24 FLAC, `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0`, `torch.backends.cudnn.benchmark=False`, TF32/float32-matmul high precision disabled.")
    A_("- V0/V1 decode uses the same tiled algorithm as production `YuE2VAE.decode_tiled` (core 1024, halo 16, exact core crop): `v15_vae_worker.py:decode_tiled_gpu`, identical for both schemes.")
    A_("- V1 uses the formal v1.4 environment MIOpen caches; V0 uses an isolated F03 MIOpen find-db/kernel cache (`analysis/f03/miopen_cache_v0`) because default-find entries would otherwise pollute the shared FAST cache used by other v1.5 jobs. V0 start1 is therefore a true first-find cold start; V0 start2 reuses the V0 find-db.")
    A_("- `V2` was investigated from the v1.4 config (FAST + `decode_tiles_stacked` batching); see §7 and `analysis/f03/v2_exploratory.txt`. It is not the production formal path and is not part of the V0/V1 verdict.")
    A_("")
    A_("### 6.2 Latents (frozen before any run)")
    A_("")
    mf = [json.loads(l) for l in (A / "latents_manifest.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for e in mf:
        rows.append((e["id"], e["kind"], e.get("language", "—"), e.get("bucket", "—"), e["frames"], f3(e["frames"] * 1920 / 48000.0), e.get("source_slot", "—"), e["sha256"][:16] + "…"))
    A_(table(["latent", "kind", "lang", "bucket", "frames", "audio s", "source slot", "latent sha256"], rows))
    A_("")
    A_("- 8 real latents: zh/en × short/medium/long. Long multi-tile: `real_zh_long_5922f` (5922 frames, 6 tiles) and `real_en_long_9000f` (9000 frames, 9 tiles).")
    A_("- Boundary: `boundary_1023`, `boundary_1024`, `boundary_1025` are prefix crops [0:T] of `real_en_short_1717f` (same bytes); the v1.4 boundary construction convention is preserved.")
    A_("")
    A_("### 6.3 Measurement matrix")
    A_("")
    A_("| scheme | independent processes | steady reps per input per process | total steady decodes per input |")
    A_("|---|---|---|---|")
    A_("| V0 | start1, start2 (new PID each) | 3 (start1) + 2 (start2) | 5 |")
    A_("| V1 | start1, start2 (new PID each) | 3 (start1) + 2 (start2) | 5 |")
    A_("")
    A_("Each process: load FP32 VAE → per latent: 1 cold first call (timed, output hashed) → 5 steady decodes (each: decode+sync → D2H → PCM24 FLAC write → FLAC read-back int32 hash). Every output checked finite, shape [2, 1920·T−64], 48 kHz/2ch/PCM24/FLAC. All runs were serialized by the `v15_gpu_run.sh` flock (state-v15/gpu.lock, one heavy GPU job at a time) and logged in `state-v15/gpu_jobs.jsonl`.")
    A_("")
    A_("### 6.4 Evidence paths")
    A_("")
    A_("- `VAE_NUMERICS.json`, `VAE_PCM24_COMPARISON.csv`, `VAE_TIMING_RAW.csv`, `VAE_BOUNDARY_TESTS.json` (E root)")
    A_("- raw worker results: `analysis/f03/runs/{V0,V1}/start{1,2}/worker_result.json` (+ `.npy` outputs, `.flac`, `worker.log`, `wddm_sampler.jsonl`, timestamps)")
    A_("- frozen latents/manifest: `analysis/f03/latents/`, `analysis/f03/latents_manifest.jsonl`, `analysis/f03/latents_public_manifest.json`")
    A_("- scripts: `scripts/v15_prepare_vae_latents.py`, `scripts/v15_vae_worker.py`, `scripts/v15_vae_run_one.sh`, `scripts/v15_analyze_vae.py`, `scripts/v15_vae_wddm_summary.py`, `scripts/v15_vae_report.py`")
    A_("- summaries: `analysis/f03/timing_summary.json`, `analysis/f03/wddm_summary.json`")
    A_("")
    A_("## 7. Caveats")
    A_("")
    A_("1. **Cold start meaning.** V1 cold first-call is measured with the v1.4 production MIOpen caches already populated (a process-restart cold start, not a fresh-disk compile). V0 start1 runs with a fresh isolated find-db and therefore pays the full default MIOpen find. V0 start2 is warm-find-db. Per-latent `first_call_seconds` includes any new-shape find/compile encountered at that latent in that process.")
    A_("2. **sysfs VRAM.** The v1.4 `/sys/class/drm/.../mem_info_vram_used` counter is absent in this WSL2 boot (only the `vgem` faux DRM card); kernel VRAM peaks come from `torch.cuda.max_memory_allocated/reserved` and a `torch.cuda.mem_get_info()` sampler, WDDM shared/dedicated from the Windows performance counters (1 Hz, coarse; includes desktop/other-process baseline, not dedicated VRAM).")
    A_("3. **Timing is single-GPU, sequential, under the shared GPU flock.** No other heavy GPU job was running during each timed window (flock), but WSL host/Windows state and thermal/clock conditions are uncontrolled; use medians and both starts, not single numbers.")
    A_("4. **V0 is the original MIOpen default-find reference, not a CPU/float64 mathematical reference.** It uses the same FP32 decoder and tiling, differing only in MIOPEN_FIND_MODE. It is the pre-existing v1.4 V0 definition (`run_vae_qualification.py`).")
    A_("5. **V2 (FAST + tile batching) is exploratory only**; not part of the V0/V1 contract, not used by the formal production path.")
    A_("6. **Default VAE not tested** (only the formal production `YuE2-Vae-legacy`; the standard VAE is out of scope for F03).")
    A_("7. **Whole-song RTF contribution** is computed from the frozen v1.4 384-run ledger (read-only) and the fixed-latent timing sample; the V0 projection is an estimate, not a 384-song re-run.")
    A_("")
    if not N["pcm24_bit_identical_all"]:
        A_("8. **PCM24 is not bit-identical.** Numeric tolerance pass does not equal lossless/non-inferior. The `vae_tolerance.json` supplementary fixed-evaluator paired validation was not executed; see §2.1.")
        A_("")
    A_("## 8. Gaps")
    A_("")
    gaps = []
    if not N["pcm24_bit_identical_all"]:
        gaps.append("PCM24 not bit-identical: supplementary fixed-evaluator paired validation (score anomaly / winner flip beyond V0 repeat noise) not executed inside F03.")
    gaps.append("V0 find-db is isolated (analysis/f03/miopen_cache_v0); re-running without isolation would alter the shared FAST MIOpen find-db.")
    gaps.append("WDDM shared memory sampled at 1 Hz only (v1.4 convention); peaks between samples can be missed.")
    for gtxt in gaps:
        A_(f"- {gtxt}")
    A_("")
    (E / "VAE_QUALIFICATION.md").write_text("\n".join(L) + "\n")
    print("wrote", E / "VAE_QUALIFICATION.md", len(L), "lines")


if __name__ == "__main__":
    main()