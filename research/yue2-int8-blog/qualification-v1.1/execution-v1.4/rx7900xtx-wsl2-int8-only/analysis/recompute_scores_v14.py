#!/usr/bin/env python3
"""Independent CPU recomputation of v1.4 scoring tables from public ledgers."""
import argparse, csv, json, math, pathlib, statistics, sys

def read_jsonl(p): return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]
def f(x): return float(x) if x not in (None,'') else None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]); ap.add_argument('--out',type=pathlib.Path)
    a=ap.parse_args(); root=a.root; errors=[]; warnings=[]
    cand=list(csv.DictReader((root/'candidate_scores_B.csv').open()))
    sel=list(csv.DictReader((root/'selected_192_B.csv').open()))
    reps=read_jsonl(root/'asr_repeats_B.jsonl'); mets=read_jsonl(root/'metric_results_B.jsonl')
    if {r.get('arm') for r in reps}!={'B'}: errors.append('non-B ASR rows')
    if {r.get('metric') for r in mets} - {'PER','SongBench','MuQ-MuLan','AllMusicCaps'}: warnings.append('additional metrics')
    if len(cand)!=384: warnings.append(f'candidate count={len(cand)}/384 (partial WSB snapshot)')
    # 1) verify candidate per equals best repeat tuple
    bys={}
    for r in reps: bys.setdefault(r['slot_id'],[]).append(r)
    for c in cand:
        ss=bys.get(c['slot_id'],[])
        if len(ss)!=4: errors.append(c['slot_id']+f' repeats={len(ss)}')
        best=min(ss,key=lambda r:(float(r['per']),int(r['edits']),abs(int(r['hyp_phonemes'])-int(r['reference_phonemes'])),int(r['repeat_index'])))
        if abs(float(c['per'])-float(best['per']))>1e-12: errors.append(c['slot_id']+' per mismatch')
        if int(c['asr_edits'])!=int(best['edits']): errors.append(c['slot_id']+' edits mismatch')
        if int(c['asr_ref_phonemes'])!=int(best['reference_phonemes']): errors.append(c['slot_id']+' ref mismatch')
        if int(c['asr_hyp_phonemes'])!=int(best['hyp_phonemes']): errors.append(c['slot_id']+' hyp mismatch')
        if str(c['selected'])!='True' and str(c['selected'])!='False': errors.append(c['slot_id']+' selected field not bool')
    # 2) selection recompute for complete pairs
    byprompt={}
    for c in cand: byprompt.setdefault(int(c['prompt_index']),{})[int(c['candidate_index'])]=c
    expected_sel={}
    for i,cc in byprompt.items():
        if set(cc)=={0,1}:
            w=min((cc[0],cc[1]),key=lambda c:(float(c['per']),int(c['asr_edits']),abs(int(c['asr_hyp_phonemes'])-int(c['asr_ref_phonemes'])),int(c['candidate_index'])))
            expected_sel[i]=w['slot_id']
            for j,c in cc.items():
                want=(c['slot_id']==w['slot_id'])
                if (str(c['selected'])=='True')!=want: errors.append(c['slot_id']+' selected flag mismatch')
    got={int(r['prompt_index']):r['slot_id'] for r in sel}
    if got!=expected_sel: errors.append('selected_192_B mismatch recomputed')
    # 3) aggregates
    selrows=[c for c in cand if str(c['selected'])=='True']
    def micro(rows): return 100*sum(int(r['asr_edits']) for r in rows)/sum(int(r['asr_ref_phonemes']) for r in rows) if rows else None
    ag={'n_selected':len(selrows),'micro_PER_pct':micro(selrows),'micro_PER_pct_all_candidates':micro(cand),'mean_songbench_selected':statistics.mean(float(r['songbench']) for r in selrows) if selrows else None,'mean_mulan_selected':statistics.mean(float(r['mulan']) for r in selrows) if selrows else None,'mean_allmusiccaps_selected':statistics.mean(float(r['allmusiccaps']) for r in selrows) if selrows else None,'q3o_present':sum(1 for r in cand if r.get('q3o') not in (None,''))}
    out={'schema':'yue2-v14-independent-score-recompute/1','candidate_rows':len(cand),'asr_repeats':len(reps),'metric_rows':len(mets),'selected_rows':len(sel),'recomputed_selection':expected_sel,'aggregates':ag,'errors':errors,'warnings':warnings,'verdict':'PASS_PARTIAL' if not errors else 'FAIL'}
    if a.out: a.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2)); return 0 if not errors else 2
if __name__=='__main__': sys.exit(main())
