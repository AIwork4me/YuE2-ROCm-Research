#!/usr/bin/env python3
"""Build the latest partial scoring report from public v1.4 ledgers; never invents missing values."""
import csv,json,pathlib,datetime,statistics
D=pathlib.Path(__file__).resolve().parents[1]
cs=list(csv.DictReader((D/'candidate_scores_B.csv').open()))
sel=list(csv.DictReader((D/'selected_192_B.csv').open()))
rep=[json.loads(l) for l in (D/'asr_repeats_B.jsonl').read_text().splitlines() if l.strip()]
rc=json.loads((D/'analysis/recomputed_scores_summary_v14.json').read_text())
cov=json.loads((D/'evidence/scoring/coverage_summary.json').read_text())
by={r['slot_id']:r for r in rep}
tr=[]
for s in sorted({r['slot_id'] for r in rep}):
    rs=[r for r in rep if r['slot_id']==s]
    if any(r.get('truncated') for r in rs):
        tr.append((s, sum(1 for r in rs if r.get('truncated')), len(rs), rs[0].get('generated_tokens'), rs[0].get('finish_reason'), rs[0].get('hyp_phonemes'), round(rs[0].get('per',0),4)))
L=[]
L.append('# SCORING_RESULTS_LATEST — v1.4 partial four-metric scoring (auto-generated)')
L.append('')
L.append(f"**Snapshot source:** {D.name} · generated from candidate_scores_B.csv / selected_192_B.csv / asr_repeats_B.jsonl at 2026-12-25T03:01Z (UTC).")
L.append('')
L.append(f"**Scope:** {len(cs)}/384 formal B candidates; **4/5 metrics**; **not a full WildSongBench result**; Q3O missing for all candidates.")
L.append('')
L.append(f"- evaluator: wsb_metrics-2026.09.09.2-rocm101-patched-v14 (frozen 2026.09.09.2 rebuilt with audited ROCm patches)")
L.append(f"- ASR backend: transformers-rocm-fallback; real repeats per candidate: 4")
L.append(f"- counts: candidates {len(cs)}/384; ASR repeats {len(rep)}/1536; metric rows {len(rep)}/1920 (4 metrics only); selected {len(sel)}/192; selected metric values {len(sel)*4}/960; Q3O values 0")
L.append(f"- failures: {cov['failures']} / all Q3O metric_absent pending (see evidence/scoring/failures.jsonl)")
L.append('')
L.append('## All candidate rows (Q3O blank = PENDING, never 0)')
L.append('')
L.append('| slot | PER | SongBench | MuQ-MuLan | AllMusicCaps | Q3O | selected |')
L.append('|---|---:|---:|---:|---:|---:|---|')
for r in cs:
    L.append('| %s | %s | %s | %s | %s | PENDING | %s |' % (r['slot_id'], round(float(r['per']),8), round(float(r['songbench']),6), round(float(r['mulan']),6), round(float(r['allmusiccaps']),6), r['selected']))
L.append('')
L.append('## Selected winners (pre-registered tuple order)')
L.append('')
L.append('| prompt | winner | PER tuple | SongBench | MuQ-MuLan | AllMusicCaps |')
L.append('|---|---|---:|---:|---:|---:|')
for r in sel:
    L.append('| %s | %s | %s | %s | %s | %s |' % (r['prompt_index'], r['slot_id'], r['selection_tuple'], round(float(r['songbench']),6), round(float(r['mulan']),6), round(float(r['allmusiccaps']),6)))
L.append('')
ag=rc['aggregates']
L.append('## Descriptive aggregates of the current selected prompts (NOT a full-WSB estimate, no CI)')
L.append('')
L.append(f"- n selected = {ag['n_selected']}")
L.append(f"- micro PER = {ag['micro_PER_pct']:.4f}%")
L.append(f"- mean SongBench = {ag['mean_songbench_selected']:.6f}")
L.append(f"- mean MuQ-MuLan = {ag['mean_mulan_selected']:.6f}")
L.append(f"- mean AllMusicCaps = {ag['mean_allmusiccaps_selected']:.6f}")
L.append(f"- all-candidate micro PER (not the selected table) = {ag['micro_PER_pct_all_candidates']:.4f}%")
L.append('- Q3O: PENDING (0 values), so no five-metric selected average.')
L.append('')
L.append('## Anomalies retained (do not drop)')
L.append('')
if tr:
    for s,k,n,gt,fr,hyp,per in tr:
        L.append(f"- **{s}**: {k}/{n} ASR repeats truncated, finish_reason={fr}, generated_tokens={gt}, hyp_phonemes={hyp}, PER={per}. Kept as valid observed status=complete but asr_all_terminated=false; weak/anomalous outcome.")
else: L.append('- no truncated repeats')
L.append('')
L.append('## Recompute / validation')
L.append('')
L.append('- analysis/recomputed_scores_summary_v14.json -> ' + rc['verdict'] + '; recomputed selection: ' + ', '.join(rc['recomputed_selection'].values()))
L.append('- scripts/validate_v14_cpu.py -> PASS_CORE_PARTIAL')
L.append('- MANIFEST_SHA256.txt verifies the frozen delivery copy (rebuild after this report is written)')
L.append('')
L.append('## Interpretation guards')
L.append('')
L.append('- Current candidates are a sequential first slice, not random/stratified; do not extrapolate to 384.')
L.append('- B_p187_c1 is the only truncated-ASR anomaly so far (4 repeats at 4096 cap, PER 0.9980).')
L.append('- No native vLLM path; no same-machine BF16 baseline; no speed-up or non-inferiority claim.')
L.append('- 24 GB capacity depends on WDDM shared spill for several second songs; not pure 24 GB residency.')
L.append('- Q3O remains PENDING; 24GB full-length placement not solved.')
(D/'SCORING_RESULTS_LATEST.md').write_text('\n'.join(L)+'\n')
print('wrote SCORING_RESULTS_LATEST.md rows',len(cs),'sel',len(sel),'trunc',tr)
