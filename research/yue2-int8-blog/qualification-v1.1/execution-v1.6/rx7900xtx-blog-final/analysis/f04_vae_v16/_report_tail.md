## 5. MIOpen solver / kernel / cache state (recorded)

- V0 (MIOPEN_FIND_MODE unset → default find; isolated find-db `F/analysis/f04_vae_v16/miopen_cache_v0`): before start1 280 user_db records / 446 solver entries (43,455 B); after start1 1,000 records (156,355 B): GemmFwdRest 400, ConvBinWinogradRxSf2x3g1 307, ConvBinWinogradRxSf3x2 307, GemmBwdRest 300, GemmFwd1x1_0_1 300. Custom kernel cache 139,264 B sha f8f7c637… (unchanged).
- V1 (MIOPEN_FIND_MODE=FAST, formal v1.4 cache): 0 user_db records (FAST heuristics, no find search); custom cache 86,016 B sha e63b04ced3… before/after both starts.
- Pre-prereg probe (v1.5 boundary latent, inherited V0 find-db): boundary_1024 first call 64.165 s, boundary_1023 60.22 s, boundary_1025 61.028 s, then boundary_1024 repeat 6.157 s → the default-find cost repeats in every new process; the inherited cache does not remove the first-call find. This is why V0 cold sum is 3529.3 s vs V1 156.2 s (sum first calls over 48 real latents).
- Actual per-launch convolution solver names are not traced driver-level; the recorded user_db contains the candidate solver lists/timings and the cache state. No claim is made beyond this recorded state.

## 6. B_p105_c0 RCA — historical 635.499% vs V0 19.799%

| arm | fallback PER | fallback edits | fallback trunc | native PER | native edits | native trunc |
|---|---|---|---|---|---|---|
| V0_c0 | 48.18% | 623 | 0/4 | 29.47% | 381 | 0/4 |
| V0_c1 | 98.92% | 1279 | 4/4 | 98.76% | 1277 | 4/4 |
| V1_c0 | 635.50% | 8217 | 4/4 | 28.77% | 372 | 0/4 |
| V1_c1 | 98.92% | 1279 | 4/4 | 98.76% | 1277 | 4/4 |

- **Waveform** (B_p105_c0 ↔ v1.5 latent real_en_medium_3862f): max_abs 1.784e-5, nrmse 1.515e-6, SNR 116.39 dB; FP32 not bit-equal; PCM24 differs in 74.0% values, max 150 LSB24. So the V0 waveform is numerically almost identical but PCM24 is not bit-identical.
- **Transcode**: v1.4 formal mp3 sha `0399cdba…`, V0 mp3 sha `f59bc308…` (different source audio → different mp3). Same frozen ffmpeg (libmp3lame 192k) path for both.
- **ASR truncation is the dominant driver**: v1.4 fallback V1-c0 = 4/4 repeats truncated at 4096 tokens (edits 8217, 14910 chars) → 635.499%; V0-c0 fallback = 0/4 truncated → 48.18%. Under the formal native evaluator V1-c0 was already 28.77% with 0/4 truncation (734 tokens) and V0-c0 is 29.47% (0/4) → the 635.499% truncation outlier is fallback-path only and is not reproduced natively.
- **ASR numeric sensitivity**: same V0 audio, same mp3 sha, same frozen fallback config: v1.5 supplementary obtained 19.799% (256 edits, text 2079 chars) but the v1.6 rerun gives 48.18% (623 edits, 2692 chars), 4/4 repeats identical within each run. Texts share the same opening and diverge later (difflib ratio 0.855). So the exact 19.799% is not a stable anchor; the non-truncated fallback PER itself varies with run/batch composition.
- **Evaluator environment / back-end**: on the same V0-c0 audio fallback gives 48.18% and native gives 29.47% — the two backends are not interchangeable; they must not be mixed.
- **Cross-version mixing**: 635.499% is v1.4 fallback + 4/4 truncation; 28.77% is v1.5 native; 19.799% is v1.5-supplementary fallback; 48.18% is v1.6 fallback. Comparing 635.499% with native values is not a like-for-like quality change.
- Under native: winner unchanged (c0 in both V1 28.77 vs 98.76 and V0 29.47 vs 98.76; margin ~69.3/70.0 pp). Under fallback only, p105 flips c1→c0: V1 635.50/98.92 → c1; V0 48.18/98.92 → c0 (margin 50.7 pp V0, 536.6 pp V1).
- Verdict for p105: the 635.499% historical PER is a 4/4-truncation fallback outlier, resolved by the V0 audio under fallback; the residual non-truncated fallback PER is unstable (19.799% vs 48.18% on identical audio), so no stable quality claim can be attached to it. Under the formal native evaluator there is no p105 anomaly and no flip (28.77% V1 → 29.47% V0, +0.70 pp).

## 7. Winner stability — strict PCM24-rule evaluation

- Numeric thresholds PASS 51/51, but PCM24 is not bit-identical (0/51). The inherited `pcm24_rule` therefore requires the fixed-evaluator paired validation to show no additional anomaly or winner flip beyond V0 repeat noise.
- Self-repeat noise (within-audio, 4 ASR repeats): 0.000 pp in every V0 and V1 arm (all 4 repeats text-identical), so any flip is beyond repeat noise.
- **Native (formal) evaluator: 1/24 winner flip — prompt 12.** V0-c0 31.35% / V0-c1 33.45% → c0; V1-c0 31.35% / V1-c1 29.07% → c1; margins 2.10 / 2.28 pp. Cause: V0-c1 has a new 4/4 4096-token truncation (V0 33.45%, trunc 4/4; V1 29.07%, 0/4). New truncation on V0: `B_p012_c1`. → additional anomaly + winner flip; **no-winner-flip clause NOT satisfied**.
- **Fallback evaluator: 6/24 winner flips — prompts 71, 75, 103, 105, 114, 149.** Details in the table in §4. New fallback truncation on V0: B_p071_c0 (48.58%, 4/4; V1 52.12%, 0/4). Resolved: B_p105_c0, B_p164_c0. Fallback shifts are dominated by the known v1.4-fallback numeric instability (see p105 RCA and anchor shifts).
- 4-metric differences are tiny: SongBench mean Δ 0.00059 (max |Δ| 0.0132), MuQ-MuLan mean −0.00012 (max 0.0101), AllMusicCaps mean −0.00008 (max 0.0026).
- **VAE_WINNER_STABILITY = NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN (numeric PASS; PCM24 rule not cleanly satisfied).**

## 8. Deviations, incidents, remaining gaps

- **V0 two-process repeatability is partial (unresolved deviation).** 17/51 inputs have V0 evidence from two independent processes: 8 inherited v1.5 anchors (2 procs × 5 steady), boundary 1023/1024/1025 and a 6-new-latent repeat subset (v1.6 start2). The other 34/51 new V0 inputs are single-process (5 steady timings in one process). Literal all-input two-independent-process requirement is NOT claimed for V0; V1 is 51/51 two-process × 5 steady. (PREREGISTRATION_V16_F04_ADDENDUM_1.json.)
- **V0 timing coverage**: 51/51 inputs have >=5 steady timings (40 new + boundary3 in v1.6 start1 with reps=5; 8 anchors from v1.5 2-proc × (3+2)); boundary3 also have one extra start2 rep. Addendum 1 changed V0 start1 reps 1→5 before any v1.6 decode; cost +94 min.
- **Inherited anchors**: 8 v1.5 real latents (B_p115_c1, B_p115_c0, B_p185_c1, B_p105_c0, B_p025_c1, B_p005_c1, B_p059_c0, B_p164_c1) reuse the v1.5 V0/V1 outputs after sha256 equality was verified; V1 was re-decoded in v1.6 and matches (48/48 formal).
- **V1 cold-vs-steady**: start1 51/51 equal; start2 50/51 (B_p029_c1 cold hash differs from steady, as in v1.5 behavior); steady reps and across-process hashes are equal 51/51.
- **Incidents**: (1) 06:00–06:07Z host disk-full → WSL I/O errors; WSL restarted, f04_vae_v1_pair INTERRUPTED after start1 (51/51) and partial start2; start2 was retried (f04_vae_v1_s2_retry, 508 s, exit 0). (2) f04_vae_fallback_per hit its 3600 s timeout at 10:22:30Z with 24/48 slots checkpointed; the queue timeout killed only the bash wrapper so the probe remained alive and raced the resume job — orphan pid 43293 was killed; f04_vae_fallback_per_r2 (priority 901, timeout 7200) resumed from the checkpoint and completed all 48. Batch grouping stayed contiguous groups of 8 in manifest order (chunks 1–3 original, 4–6 resumed). (3) f04_vae_native_per exit_code=1 is a wrapper bug: the final `tail | cut` pipeline returns 1 under pipefail after all three phases printed rc=0; outputs are complete (192 rows, 0 missing). No scientific data lost in any incident.
- **Fallback PER is not deterministic across batch composition/runs** on identical audio: 3/8 anchor values equal v1.5 supplementary, 5/8 differ (largest B_p105_c0 19.799% → 48.18%). Reported as ASR numeric sensitivity; all V0 fallback numbers are from the single frozen v1.6 run (chunks of 8 in manifest order).
- Not measured/re-used only: WDDM shared memory was not re-sampled in v1.6 (v1.5 evidence stands); no driver-level per-launch solver trace; V1 fallback was not independently re-scored (frozen v1.4 fallback ledger used after byte identity proof); V2 (tile batching) out of scope; default (non-legacy) VAE out of scope.
- What remains unmeasured to fully satisfy the literal two-process requirement: a second independent V0 process over the remaining 34 new latents (est. +75–90 min; not run — explicitly excluded by lead addendum-1 decision).

## 9. Evidence index

All under `F/analysis/f04_vae_v16/` unless noted:

- `PREREGISTRATION_V16_F04.json`, `PREREGISTRATION_V16_F04_ADDENDUM_1.json`
- `latents_manifest.jsonl` (51 inputs + sha256), `latents_manifest_48.jsonl`, `latents_manifest_v0_s1.jsonl`, `latents_manifest_v0_repeat.jsonl`, `latents/`, `reference_v1_arms.json`, `reference_v15_supp_v0_fallback.json`, `selected_prompts_24.csv`
- `VAE_NUMERICS_V16.json`, `VAE_TIMING_RAW_V16.csv`, `VAE_TIMING_SUMMARY_V16.json`, `VAE_REPEATABILITY_V16.json`, `VAE_BOUNDARY_TESTS_V16.json`, `V1_IDENTITY_CHECK.json`, `V16_F04_QUALITY_ANALYSIS.json`, `V16_F04_SUMMARY.json`
- runs: `runs/V1/start1|start2/worker_result.json` (+npy/flac), `runs/V0/start1|start2/worker_result.json`, cache_state*.json, worker.log; probe: `probe_v0_cache/probe_result.json`
- quality: `quality/fallback_v0_per.json` + `fallback_v0_per_summary.json`, `fallback_v0_records.json`, `fallback_v0_audio/`, `native_v0_per_repeats.jsonl`, `native_v0_raw_gen.jsonl`, `native_v0_wav_manifest.json`, `native_v0_engine_info.json`, `metrics_v0/{songbench,mulan,allmusiccaps}.jsonl` + receipts, `quality/logs/`
- scripts: `F/scripts/v16_vae_*` (worker, run wrappers, cache snapshot, fallback/native PER, metrics, analyze, summarize, quality analyze, identity check, report generator); also `v15_analyze_vae.py` (unchanged metric code imported)
- report: `F/V16_F04_VAE_REPORT.md`

