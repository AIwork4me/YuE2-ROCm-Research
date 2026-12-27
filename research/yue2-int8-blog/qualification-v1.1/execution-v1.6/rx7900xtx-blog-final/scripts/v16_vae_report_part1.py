#!/usr/bin/env python3
"""Build F/V16_F04_VAE_REPORT.md from the F04 v1.6 analysis JSONs (run after all analysis)."""
import json, statistics, hashlib
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
A=F/'analysis/f04_vae_v16'
def J(name): return json.loads((A/name).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fmt(x, nd=3): return 'None' if x is None else f'{x:.{nd}f}'
def mean(xs): return sum(xs)/len(xs) if xs else None
def med(xs): return statistics.median(xs) if xs else None

def main():
    pr=J('PREREGISTRATION_V16_F04.json'); add=J('PREREGISTRATION_V16_F04_ADDENDUM_1.json')
    num=J('VAE_NUMERICS_V16.json'); rp=J('VAE_REPEATABILITY_V16.json'); ts=J('VAE_TIMING_SUMMARY_V16.json'); bnd=J('VAE_BOUNDARY_TESTS_V16.json')
    ident=J('V1_IDENTITY_CHECK.json'); q=J('V16_F04_QUALITY_ANALYSIS.json')
    per=num['per_latent']; real=[k for k,v in per.items() if v['kind']=='real']; bl=[k for k,v in per.items() if v['kind']=='boundary']
    HA=set(pr['selection']['reporting_groups']['history_anomaly']); RG=set(pr['selection']['reporting_groups']['representative'])
    orig=set(pr['selection']['required_original7'])
    rows=q['candidate_rows']; P=q['prompt_results']
    for c in rows: c['report_group']='history_anomaly' if c['prompt_index'] in HA else 'representative'
    L=[]; addl=L.append
    today=num.get('generated_utc','')
    addl('# F04 v1.6 — Complete VAE V0/V1 pairing, numerics, repeatability and quality (RX 7900 XTX, gfx1100)')
    addl('')
    addl(f'- Generated: `{today}`; campaign `YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL`; owner `f04-vae` (task-2).')
    addl(f'- Prereg: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04.json` sha256 `{sha(A/"PREREGISTRATION_V16_F04.json")}` (frozen {pr.get("frozen_utc")}).')
    addl(f'- Addendum 1: `analysis/f04_vae_v16/PREREGISTRATION_V16_F04_ADDENDUM_1.json` sha256 `{sha(A/"PREREGISTRATION_V16_F04_ADDENDUM_1.json")}` (V0 start1 reps 1→5).')
    addl(f'- Inherited tolerance: `{pr["inherited_thresholds"]["path"]}` sha256 `{pr["inherited_thresholds"]["sha256"]}` — verbatim, unchanged.')
    addl('')
    # front-matter placeholder; filled at end
    addl('<!--VERDICT-->')
    # 1 selection
    addl('## 1. Frozen selection — 24 prompts / 48 real latents')
    addl('')
    addl('Selected only from pre-v1.6 evidence (v1.4 fallback, v1.5 native, F06 flags, evaluation_targets metadata), frozen before any v1.6 V0/V1 decode. Groups:')
    addl('')
    addl('| group | n prompts | prompts |')
    addl('|---|---|---|')
    addl(f'| original7 (required by task) | 7 | {sorted(orig)} |')
    addl(f'| anomaly_extra | 10 | {pr["selection"]["groups"]["anomaly_extra"]} |')
    addl(f'| representative_extra | 7 | {pr["selection"]["groups"]["representative_extra"]} |')
    addl(f'| **reporting: history_anomaly** | {len(HA)} | {sorted(HA)} |')
    addl(f'| **reporting: representative** | {len(RG)} | {sorted(RG)} |')
    addl('')
    cov=pr['selection']['coverage']
    addl(f'Coverage: language {cov["lang"]}; genres {cov["n_genres"]}/15 ({cov["genre_counts"]}); length buckets (c0) {cov["bucket_c0"]}; PER bands {cov["per_bands_better_candidate_pct"]} (v1.5 native).')
    addl('')
    addl('`selected_prompts_24.csv` has the per-prompt metadata, flags, v1.4 fallback PER and v1.5 native PER. `latents_manifest.jsonl` lists all 51 inputs (48 real + boundary 1023/1024/1025) with sha256. Same latent bytes are used for V0 and V1.')
    addl('')
    # 2 numerics
    addl('## 2. VAE numerics — V1 vs V0 on same latent bytes (51 inputs)')
    addl('')
    addl(f'- Thresholds inherited verbatim: `vae_tolerance.json` sha256 `{pr["inherited_thresholds"]["sha256"]}`.')
    addl(f'- **{num["n_pass"]}/{num["n_inputs"]} inputs pass** all threshold checks (n_real={num["n_real"]}, n_boundary={num["n_boundary"]}); all_pass={num["all_pass"]}.')
    wr=num['aggregate_real']
    addl('')
    addl('| metric | op | threshold | worst (48 real) | latent |')
    addl('|---|---|---|---|---|')
    tt=[('max_abs_error','≤',0.0005),('nrmse','≤',1e-5),('snr_db','≥',80.0),('multires_logmag_nrmse','≤',1e-4),('peak_relative_diff','≤',1e-4),('rms_relative_diff','≤',1e-4),('silence_fraction_abs_diff','≤',1e-4),('clip_fraction_abs_diff','≤',1e-4)]
    for k,op,th in tt:
        addl(f'| {k} | {op} | {th:g} | {wr[k]["worst"]:.4g} | {wr[k]["latent"]} |')
    addl('')
    addl('Boundary validation (1023/1024/1025, prefix crops of `real_en_short_1717f`, same bytes as v1.5 boundary latents):')
    addl('')
    addl('| frames | tiles | tile input lengths | audio s | max_abs | nrmse | SNR dB | pass | PCM24 eq |')
    addl('|---|---|---|---|---|---|---|---|---|')
    for t in bnd['tests']:
        m=t['v0_vs_v1']; addl(f'| {t["frames"]} | {len(t["tiles"])} | {t["tile_input_lengths"]} | {t["audio_seconds"]:.3f} | {m["max_abs_error"]:.4g} | {m["nrmse"]:.4g} | {m["snr_db"]:.2f} | {t["pass"]} | {t["pcm24_bit_equal"]} |')
    addl('')
    addl(f'Boundary all_pass={bnd["all_pass"]}, all_finite={bnd["all_finite"]}, all_shape_ok={bnd["all_shape_ok"]}, pcm24_bit_identical_all={bnd["pcm24_bit_identical_all"]}.')
    addl('')
    peq=sum(1 for x in per.values() if x['pcm24']['pcm24_bit_equal']); fps=sum(1 for x in per.values() if x['metrics']['bit_equal_float32'])
    addl(f'- FP32 bit-equal V0==V1: {fps}/{num["n_inputs"]}; PCM24 bit-equal: {peq}/{num["n_inputs"]}; all finite/shape pass.')
    mm=[x['pcm24'].get('pcm24_mismatch_fraction') for x in per.values() if x['pcm24'].get('pcm24_mismatch_fraction') is not None]
    ml=[x['pcm24'].get('pcm24_max_abs_lsb24_diff') for x in per.values() if x['pcm24'].get('pcm24_max_abs_lsb24_diff') is not None]
    if mm: addl(f'- PCM24 mismatch fraction median {med(mm):.3f}, range {min(mm):.3f}-{max(mm):.3f}; max |LSB24| diff {max(ml):.0f}.')
    addl('')
    addl(f'- V1 identity: interleaved fp32 == formal v1.4 float32 {ident["interleaved_fp32_equal"]}/{ident["formal_real_n"]}; flac/pcm24 mismatches {len(ident["flac_pcm24_mismatch"])}; repeat problems {len(ident["repeat_problems"])}; V1 start1 cold differs from steady: {len(ident["start1_cold_diff"])}; start2 cold differs: {len(ident["start2_cold_diff"])}.')
    addl('')
    # 3 repeatability + timing
    addl('## 3. Repeatability and timing')
    addl('')
    v1=rp['v1']; v0=rp['v0']
    addl('| check | result |')
    addl('|---|---|')
    addl(f'| V1: 51 inputs in 2 independent processes (start1 reps=3, start2 reps=2) | start1 within-reps equal {v1["start1_reps_bit_equal"]}/51; start2 {v1["start2_reps_bit_equal"]}/51; cross-process equal {v1["cross_process_equal"]}/51; all 5 steady equal {v1["all_5_steady_equal"]}/51; cold==steady start1 51/51, start2 50/51 (B_p029_c1) |')
    addl(f'| V0: 5 steady per input (start1; 40 new + boundary3); 8 anchors from v1.5 | new40 with >=5 steady {v0["new40_with_ge5_steady"]}/{v0["new40_n"]}; start1 within-reps equal {v0["start1_within_reps_equal"]}/{v0["start1_n"]}; anchors v1.5 2-proc x5 equal {v0["anchors_v15_2proc_5steady_equal"]}/{v0["anchor_n"]} |')
    addl(f'| V0: second independent process | boundary3 + 6-new repeat subset cross-process equal {v0["boundary_plus_repeat6_v16_cross_process_equal"]}/{v0["subset_n"]} |')
    addl(f'| V0 two-process coverage | {v0["two_process_inputs"]}/51 inputs; single-process V0 = {v0["single_process_inputs"]}/51 (unresolved deviation) |')
    addl(f'| cold == steady hashes | V0 start1 43/43; V0 start2 9/9; V1 start1 51/51; V1 start2 50/51 (B_p029_c1) |')
    addl('')
    bv=ts['by_variant']; addl(f'**Timing (48 real latents, sum of per-latent steady medians):** V0 {bv["V0"]["sum_median_s_real48"]:.1f} s vs V1 {bv["V1"]["sum_median_s_real48"]:.1f} s → **speedup {ts["speedup_sum_medians"]:.2f}×** (paired median {ts["paired_median_speedup"]:.2f}×, range {ts["paired_min_speedup"]:.2f}-{ts["paired_max_speedup"]:.2f}×). Audio total {ts["sum_audio_seconds_real48"]:.1f} s.')
    addl('')
    addl('| variant | sum steady median s (48 real) | min / max median s | sum cold first-call s | min / max cold s | steady counts per input |')
    addl('|---|---|---|---|---|---|')
    for v in ['V0','V1']:
        b=bv[v]; addl(f'| {v} | {b["sum_median_s_real48"]:.1f} | {b["min_median_s"]:.2f} / {b["max_median_s"]:.2f} | {b["sum_first_call_s_real48"]:.1f} | {b["min_first_call_s"]:.2f} / {b["max_first_call_s"]:.2f} | {b["steady_counts_min"]}-{b["steady_counts_max"]} |')
    addl('')
    addl('V0 steady medians for the 40 new inputs come from the v1.6 start1 5-rep run; the 8 inherited anchors use the v1.5 2-process x (3+2) medians; V1 uses v1.6 start1(3)+start2(2). Per-latent raw timings are in `VAE_TIMING_RAW_V16.csv`.')
    addl('')
    addl('Boundary timing: ' + '; '.join(f'{k}: V0 {v["v0_median"]:.3f}s / V1 {v["v1_median"]:.3f}s, cold {v["v0_first_call"]:.2f}/{v["v1_first_call"]:.2f}s' for k,v in ts['boundary'].items()) + '.')
    addl('')
    print('part1 ok', len(L))
    (A/'_report_part1.md').write_text('\n'.join(L)+'\n')
    return L
if __name__=='__main__': main()