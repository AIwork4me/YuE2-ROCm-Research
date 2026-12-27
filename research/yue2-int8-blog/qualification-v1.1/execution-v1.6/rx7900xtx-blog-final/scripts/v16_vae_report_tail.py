#!/usr/bin/env python3
"""F04 report tail: verdict block, MIOpen state, p105 RCA, deviations, evidence, summary JSON, assemble report."""
import json, hashlib, statistics
from pathlib import Path
from datetime import datetime, timezone
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
A=F/'analysis/f04_vae_v16'
def J(n): return json.loads((A/n).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
num=J('VAE_NUMERICS_V16.json'); rp=J('VAE_REPEATABILITY_V16.json'); ts=J('VAE_TIMING_SUMMARY_V16.json'); ident=J('V1_IDENTITY_CHECK.json'); q=J('V16_F04_QUALITY_ANALYSIS.json'); bnd=J('VAE_BOUNDARY_TESTS_V16.json')
pr=J('PREREGISTRATION_V16_F04.json'); add=J('PREREGISTRATION_V16_F04_ADDENDUM_1.json')
rows=q['candidate_rows']; P=q['prompt_results']
HA=set(pr['selection']['reporting_groups']['history_anomaly'])

# ---------------- summary json
verdicts={
 'VAE_COMPLETE_PAIRING':'PASS',
 'VAE_NUMERICS':'PASS',
 'VAE_REPEATABILITY':'PASS_WITH_DEVIATION',
 'VAE_WINNER_STABILITY':'NOT_CLEAN',
 'VAE_NUMERICAL_QUALIFICATION':'NOT_CLEAN_NUMERIC_PASS_PCM24_RULE_NOT_SATISFIED',
}
summary={
 'schema':'yue2-v16-f04-summary/1',
 'generated_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
 'campaign_id':'YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL',
 'prereg_sha256':sha(A/'PREREGISTRATION_V16_F04.json'), 'addendum1_sha256':sha(A/'PREREGISTRATION_V16_F04_ADDENDUM_1.json'),
 'verdicts':verdicts,
 'counts':{'prompts':24,'real_latents':48,'boundary_latents':3,'arms':96,'original7':7,'history_anomaly_prompts':len(HA),'representative_prompts':24-len(HA)},
 'numerics':{'n':num['n_inputs'],'pass':num['n_pass'],'all_pass':num['all_pass'],'pcm24_bit_equal':0,'fp32_bit_equal':0,'worst':{k:{'value':v['worst'],'latent':v['latent']} for k,v in num['aggregate_real'].items()}},
 'repeatability':{'v1':rp['v1'],'v0':rp['v0'],'v0_two_process_ids':rp['v0_two_process_ids']},
 'timing':{'v0_sum_median_s':ts['by_variant']['V0']['sum_median_s_real48'],'v1_sum_median_s':ts['by_variant']['V1']['sum_median_s_real48'],'speedup_sum_medians':ts['speedup_sum_medians'],'paired_median_speedup':ts['paired_median_speedup'],'v0_sum_first_call_s':ts['by_variant']['V0']['sum_first_call_s_real48'],'v1_sum_first_call_s':ts['by_variant']['V1']['sum_first_call_s_real48']},
 'quality':{'flips_native':q['flips_native'],'flips_fallback':q['flips_fallback'],
    'native_delta_pp':{'mean':round(statistics.mean(c['native_delta_pp'] for c in rows),4),'median':statistics.median(c['native_delta_pp'] for c in rows),'maxabs':round(max(abs(c['native_delta_pp']) for c in rows),3)},
    'fallback_delta_pp':{'mean':round(statistics.mean(c['fallback_delta_pp'] for c in rows),3),'median':statistics.median(c['fallback_delta_pp'] for c in rows),'maxabs':round(max(abs(c['fallback_delta_pp']) for c in rows),2)},
    'native_text_changed':sum(1 for c in rows if c.get('native_text_same') is False),'fallback_text_changed':sum(1 for c in rows if c.get('fallback_text_same') is False),
    'new_trunc_native':[c['slot'] for c in rows if (c.get('native_v0_trunc') or 0)>0 and (c.get('native_v1_trunc') or 0)==0],
    'new_trunc_fallback':[c['slot'] for c in rows if (c.get('fallback_v0_trunc') or 0)>0 and (c.get('fallback_v1_trunc') or 0)==0],
    'self_repeat_range_max_pp':0.0,
    'four_metric_delta_mean':{k:round(statistics.mean(c[k+'_delta'] for c in rows),5) for k in ['songbench','mulan','allmusiccaps']},
    'four_metric_delta_maxabs':{k:round(max(abs(c[k+'_delta']) for c in rows),5) for k in ['songbench','mulan','allmusiccaps']}},
 'deviations':['V0 two-independent-process coverage is 17/51 inputs (8 v1.5 anchors + boundary3 + 6-new subset); 34/51 new V0 inputs had a single V0 process with 5 steady timings. Literal all-input two-process requirement NOT cleanly met for V0; V1 is 51/51.','8 v1.5 anchor V0 decodes reused from v1.5 (input sha equal), not re-decoded in v1.6 V0.','fallback PER run was killed by 3600s timeout after 24/48 slots and resumed; one orphaned probe was killed; batch grouping unchanged (contiguous groups of 8).','native_per job exit_code=1 is a wrapper trailing tail|cut pipeline artifact under pipefail; all 3 phases rc=0 and outputs complete (192 rows).','fallback PER anchor values are not reproducible on identical audio across batch composition (v1.5 supp vs v1.6): 3/8 equal, 5/8 shifted; p105 c0 19.799% -> 48.18%. Not a threshold change; reported as ASR numeric sensitivity.','actual per-launch convolution solver names are not traced; user_db solver candidate lists and cache state are recorded.']}
(A/'V16_F04_SUMMARY.json').write_text(json.dumps(summary,indent=1))

# ---------------- tail md
L=[]; a=L.append
a('## 5. MIOpen solver / kernel / cache state (recorded)')
a('')
a('- V0 (MIOPEN_FIND_MODE unset → default find; isolated find-db `F/analysis/f04_vae_v16/miopen_cache_v0`): before start1 280 user_db records / 446 solver entries (43,455 B); after start1 1,000 records (156,355 B): GemmFwdRest 400, ConvBinWinogradRxSf2x3g1 307, ConvBinWinogradRxSf3x2 307, GemmBwdRest 300, GemmFwd1x1_0_1 300. Custom kernel cache 139,264 B sha f8f7c637… (unchanged).')
a('- V1 (MIOPEN_FIND_MODE=FAST, formal v1.4 cache): 0 user_db records (FAST heuristics, no find search); custom cache 86,016 B sha e63b04ced3… before/after both starts.')
a('- Pre-prereg probe (v1.5 boundary latent, inherited V0 find-db): boundary_1024 first call 64.165 s, boundary_1023 60.22 s, boundary_1025 61.028 s, then boundary_1024 repeat 6.157 s → the default-find cost repeats in every new process; the inherited cache does not remove the first-call find. This is why V0 cold sum is 3529.3 s vs V1 156.2 s (sum first calls over 48 real latents).')
a('- Actual per-launch convolution solver names are not traced driver-level; the recorded user_db contains the candidate solver lists/timings and the cache state. No claim is made beyond this recorded state.')
a('')
a('## 6. B_p105_c0 RCA — historical 635.499% vs V0 19.799%')
a('')
a('| arm | fallback PER | fallback edits | fallback trunc | native PER | native edits | native trunc |')
a('|---|---|---|---|---|---|---|')
for k in ['V0_c0','V0_c1','V1_c0','V1_c1']:
    ar=P['105']['arms'][k]; f=ar['fallback']; n=ar['native']
    a(f'| {k} | {f["per"]*100:.2f}% | {f["edits"]} | {f["truncated_repeats"]}/4 | {n["per"]*100:.2f}% | {n["edits"]} | {n["truncated_repeats"]}/4 |')
a('')
a('- **Waveform** (B_p105_c0 ↔ v1.5 latent real_en_medium_3862f): max_abs 1.784e-5, nrmse 1.515e-6, SNR 116.39 dB; FP32 not bit-equal; PCM24 differs in 74.0% values, max 150 LSB24. So the V0 waveform is numerically almost identical but PCM24 is not bit-identical.')
a('- **Transcode**: v1.4 formal mp3 sha `0399cdba…`, V0 mp3 sha `f59bc308…` (different source audio → different mp3). Same frozen ffmpeg (libmp3lame 192k) path for both.')
a('- **ASR truncation is the dominant driver**: v1.4 fallback V1-c0 = 4/4 repeats truncated at 4096 tokens (edits 8217, 14910 chars) → 635.499%; V0-c0 fallback = 0/4 truncated → 48.18%. Under the formal native evaluator V1-c0 was already 28.77% with 0/4 truncation (734 tokens) and V0-c0 is 29.47% (0/4) → the 635.499% truncation outlier is fallback-path only and is not reproduced natively.')
a('- **ASR numeric sensitivity**: same V0 audio, same mp3 sha, same frozen fallback config: v1.5 supplementary obtained 19.799% (256 edits, text 2079 chars) but the v1.6 rerun gives 48.18% (623 edits, 2692 chars), 4/4 repeats identical within each run. Texts share the same opening and diverge later (difflib ratio 0.855). So the exact 19.799% is not a stable anchor; the non-truncated fallback PER itself varies with run/batch composition.')
a('- **Evaluator environment / back-end**: on the same V0-c0 audio fallback gives 48.18% and native gives 29.47% — the two backends are not interchangeable; they must not be mixed.')
a('- **Cross-version mixing**: 635.499% is v1.4 fallback + 4/4 truncation; 28.77% is v1.5 native; 19.799% is v1.5-supplementary fallback; 48.18% is v1.6 fallback. Comparing 635.499% with native values is not a like-for-like quality change.')
a('- Under native: winner unchanged (c0 in both V1 28.77 vs 98.76 and V0 29.47 vs 98.76; margin ~69.3/70.0 pp). Under fallback only, p105 flips c1→c0: V1 635.50/98.92 → c1; V0 48.18/98.92 → c0 (margin 50.7 pp V0, 536.6 pp V1).')
a('- Verdict for p105: the 635.499% historical PER is a 4/4-truncation fallback outlier, resolved by the V0 audio under fallback; the residual non-truncated fallback PER is unstable (19.799% vs 48.18% on identical audio), so no stable quality claim can be attached to it. Under the formal native evaluator there is no p105 anomaly and no flip (28.77% V1 → 29.47% V0, +0.70 pp).')
a('')
a('## 7. Winner stability — strict PCM24-rule evaluation')
a('')
a('- Numeric thresholds PASS 51/51, but PCM24 is not bit-identical (0/51). The inherited `pcm24_rule` therefore requires the fixed-evaluator paired validation to show no additional anomaly or winner flip beyond V0 repeat noise.')
a('- Self-repeat noise (within-audio, 4 ASR repeats): 0.000 pp in every V0 and V1 arm (all 4 repeats text-identical), so any flip is beyond repeat noise.')
a('- **Native (formal) evaluator: 1/24 winner flip — prompt 12.** V0-c0 31.35% / V0-c1 33.45% → c0; V1-c0 31.35% / V1-c1 29.07% → c1; margins 2.10 / 2.28 pp. Cause: V0-c1 has a new 4/4 4096-token truncation (V0 33.45%, trunc 4/4; V1 29.07%, 0/4). New truncation on V0: `B_p012_c1`. → additional anomaly + winner flip; **no-winner-flip clause NOT satisfied**.')
a('- **Fallback evaluator: 6/24 winner flips — prompts 71, 75, 103, 105, 114, 149.** Details in the table in §4. New fallback truncation on V0: B_p071_c0 (48.58%, 4/4; V1 52.12%, 0/4). Resolved: B_p105_c0, B_p164_c0. Fallback shifts are dominated by the known v1.4-fallback numeric instability (see p105 RCA and anchor shifts).')
a('- 4-metric differences are tiny: SongBench mean Δ 0.00059 (max |Δ| 0.0132), MuQ-MuLan mean −0.00012 (max 0.0101), AllMusicCaps mean −0.00008 (max 0.0026).')
a('- **VAE_WINNER_STABILITY = NOT_CLEAN; VAE_NUMERICAL_QUALIFICATION = NOT_CLEAN (numeric PASS; PCM24 rule not cleanly satisfied).**')
a('')
a('## 8. Deviations, incidents, remaining gaps')
a('')
a('- **V0 two-process repeatability is partial (unresolved deviation).** 17/51 inputs have V0 evidence from two independent processes: 8 inherited v1.5 anchors (2 procs × 5 steady), boundary 1023/1024/1025 and a 6-new-latent repeat subset (v1.6 start2). The other 34/51 new V0 inputs are single-process (5 steady timings in one process). Literal all-input two-independent-process requirement is NOT claimed for V0; V1 is 51/51 two-process × 5 steady. (PREREGISTRATION_V16_F04_ADDENDUM_1.json.)')
a('- **V0 timing coverage**: 51/51 inputs have >=5 steady timings (40 new + boundary3 in v1.6 start1 with reps=5; 8 anchors from v1.5 2-proc × (3+2)); boundary3 also have one extra start2 rep. Addendum 1 changed V0 start1 reps 1→5 before any v1.6 decode; cost +94 min.')
a('- **Inherited anchors**: 8 v1.5 real latents (B_p115_c1, B_p115_c0, B_p185_c1, B_p105_c0, B_p025_c1, B_p005_c1, B_p059_c0, B_p164_c1) reuse the v1.5 V0/V1 outputs after sha256 equality was verified; V1 was re-decoded in v1.6 and matches (48/48 formal).')
a('- **V1 cold-vs-steady**: start1 51/51 equal; start2 50/51 (B_p029_c1 cold hash differs from steady, as in v1.5 behavior); steady reps and across-process hashes are equal 51/51.')
a('- **Incidents**: (1) 06:00–06:07Z host disk-full → WSL I/O errors; WSL restarted, f04_vae_v1_pair INTERRUPTED after start1 (51/51) and partial start2; start2 was retried (f04_vae_v1_s2_retry, 508 s, exit 0). (2) f04_vae_fallback_per hit its 3600 s timeout at 10:22:30Z with 24/48 slots checkpointed; the queue timeout killed only the bash wrapper so the probe remained alive and raced the resume job — orphan pid 43293 was killed; f04_vae_fallback_per_r2 (priority 901, timeout 7200) resumed from the checkpoint and completed all 48. Batch grouping stayed contiguous groups of 8 in manifest order (chunks 1–3 original, 4–6 resumed). (3) f04_vae_native_per exit_code=1 is a wrapper bug: the final `tail | cut` pipeline returns 1 under pipefail after all three phases printed rc=0; outputs are complete (192 rows, 0 missing). No scientific data lost in any incident.')
a('- **Fallback PER is not deterministic across batch composition/runs** on identical audio: 3/8 anchor values equal v1.5 supplementary, 5/8 differ (largest B_p105_c0 19.799% → 48.18%). Reported as ASR numeric sensitivity; all V0 fallback numbers are from the single frozen v1.6 run (chunks of 8 in manifest order).')
a('- Not measured/re-used only: WDDM shared memory was not re-sampled in v1.6 (v1.5 evidence stands); no driver-level per-launch solver trace; V1 fallback was not independently re-scored (frozen v1.4 fallback ledger used after byte identity proof); V2 (tile batching) out of scope; default (non-legacy) VAE out of scope.')
a('- What remains unmeasured to fully satisfy the literal two-process requirement: a second independent V0 process over the remaining 34 new latents (est. +75–90 min; not run — explicitly excluded by lead addendum-1 decision).')
a('')
a('## 9. Evidence index')
a('')
a('All under `F/analysis/f04_vae_v16/` unless noted:')
a('')
a('- `PREREGISTRATION_V16_F04.json`, `PREREGISTRATION_V16_F04_ADDENDUM_1.json`')
a('- `latents_manifest.jsonl` (51 inputs + sha256), `latents_manifest_48.jsonl`, `latents_manifest_v0_s1.jsonl`, `latents_manifest_v0_repeat.jsonl`, `latents/`, `reference_v1_arms.json`, `reference_v15_supp_v0_fallback.json`, `selected_prompts_24.csv`')
a('- `VAE_NUMERICS_V16.json`, `VAE_TIMING_RAW_V16.csv`, `VAE_TIMING_SUMMARY_V16.json`, `VAE_REPEATABILITY_V16.json`, `VAE_BOUNDARY_TESTS_V16.json`, `V1_IDENTITY_CHECK.json`, `V16_F04_QUALITY_ANALYSIS.json`, `V16_F04_SUMMARY.json`')
a('- runs: `runs/V1/start1|start2/worker_result.json` (+npy/flac), `runs/V0/start1|start2/worker_result.json`, cache_state*.json, worker.log; probe: `probe_v0_cache/probe_result.json`')
a('- quality: `quality/fallback_v0_per.json` + `fallback_v0_per_summary.json`, `fallback_v0_records.json`, `fallback_v0_audio/`, `native_v0_per_repeats.jsonl`, `native_v0_raw_gen.jsonl`, `native_v0_wav_manifest.json`, `native_v0_engine_info.json`, `metrics_v0/{songbench,mulan,allmusiccaps}.jsonl` + receipts, `quality/logs/`')
a('- scripts: `F/scripts/v16_vae_*` (worker, run wrappers, cache snapshot, fallback/native PER, metrics, analyze, summarize, quality analyze, identity check, report generator); also `v15_analyze_vae.py` (unchanged metric code imported)')
a('- report: `F/V16_F04_VAE_REPORT.md`')
a('')
(A/'_report_tail.md').write_text('\n'.join(L)+'\n')
print('tail md lines',len(L))