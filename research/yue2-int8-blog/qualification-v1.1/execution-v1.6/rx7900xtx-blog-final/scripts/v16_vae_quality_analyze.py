#!/usr/bin/env python3
"""F04 v1.6 quality analysis: complete 24-prompt, 4-arm V0/V1 evaluation summary."""
import json, hashlib, statistics, difflib
from pathlib import Path
from collections import defaultdict, Counter
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
A=F/'analysis/f04_vae_v16'; Q=A/'quality'
man=[json.loads(l) for l in (A/'latents_manifest_48.jsonl').read_text().splitlines() if l.strip()]
byid={e['id']:e for e in man}
ref=json.loads((A/'reference_v1_arms.json').read_text())
prompts=sorted(set(e['prompt_index'] for e in man))

def load_jsonl(p): return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def opt(p): return json.loads(p.read_text()) if p.exists() else None

fb=opt(Q/'fallback_v0_per.json'); fb_by={r['slot']: r for r in fb['results']} if fb else {}
nat_rows=load_jsonl(Q/'native_v0_per_repeats.jsonl') if (Q/'native_v0_per_repeats.jsonl').exists() else []
nat_by=defaultdict(dict)
for r in nat_rows: nat_by[r['slot_id']][int(r['repeat_index'])]=r
metrics={}
for m in ['songbench','mulan','allmusiccaps']:
    p=Q/'metrics_v0'/(m+'.jsonl'); metrics[m]={} 
    if p.exists():
        for r in load_jsonl(p): metrics[m][r['v0_slot']]=r['result']

def sel_repeat(reps):
    # frozen rule: min(PER, edits, abs(hyp-ref), repeat_index)
    return min(reps, key=lambda r:(r['per'], r['edits'], abs(r['hyp_phonemes']-r['reference_phonemes']), r['repeat_index']))

def build_arm(slot, variant):
    e=byid[slot]; out={'slot':slot,'variant':variant,'prompt_index':e['prompt_index'],'candidate_index':e['candidate_index'],'language':e['language'],'genre':e['genre'],'group':e.get('group'),'frames':e['frames']}
    if variant=='V1':
        r=ref[slot]; f=r['fallback']; n=r['native']; fr=r['fallback_receipt']; frr=r['fallback_repeats']; nr=r['native_repeats']
        out['fallback']={'per':f['per'],'edits':f['edits'],'ref_phonemes':f['ref_phonemes'],'hyp_phonemes':f['hyp_phonemes'],'selected_repeat':f['asr_best_repeat'],'truncated_repeats':frr['truncated'],'empty_repeats':frr['empty'],'texts':fr['texts'],'pers':fr['pers'],'text_equal_to_other':None}
        out['native']={'per':n['per'],'edits':n['edits'],'ref_phonemes':n['ref_phonemes'],'hyp_phonemes':n['hyp_phonemes'],'selected_repeat':n['asr_best_repeat'],'truncated_repeats':nr['truncated'],'empty_repeats':nr['empty'],'texts':nr['texts'],'pers':nr['pers']}
        out['metrics']={'songbench':n.get('songbench'),'mulan':n.get('mulan'),'allmusiccaps':n.get('allmusiccaps')}
    else:
        f=fb_by.get(slot); n=nat_by.get(slot)
        if f is not None:
            reps=[]
            for x in f['asr_repeats']:
                reps.append({'per':x['per'],'edits':x['edits'],'hyp_phonemes':len(x.get('phonemes',[])),'reference_phonemes':f['reference_phonemes'],'repeat_index':x['repeat'],'text':x.get('text'),'truncated':bool(x.get('truncated')),'empty':(len(x.get('phonemes',[]))==0)})
            sr=sel_repeat(reps)
            out['fallback']={'per':sr['per'],'edits':sr['edits'],'ref_phonemes':f['reference_phonemes'],'hyp_phonemes':sr['hyp_phonemes'],'selected_repeat':sr['repeat_index'],'truncated_repeats':sum(1 for x in reps if x['truncated']),'empty_repeats':sum(1 for x in reps if x['empty']),'texts':[x['text'] for x in reps],'pers':[x['per'] for x in reps]}
        if n and len(n)==4:
            reps=[n[i] for i in range(4)]; sr=sel_repeat(reps)
            out['native']={'per':sr['per'],'edits':sr['edits'],'ref_phonemes':sr['reference_phonemes'],'hyp_phonemes':sr['hyp_phonemes'],'selected_repeat':sr['repeat_index'],'truncated_repeats':sum(1 for x in reps if x.get('truncated')),'empty_repeats':sum(1 for x in reps if x.get('empty')),'texts':[x.get('text') for x in reps],'pers':[x.get('per') for x in reps]}
        mm={}
        for m in ['songbench','mulan','allmusiccaps']:
            r=metrics[m].get(slot)
            if r is None: mm[m]=None
            elif m=='songbench': mm[m]=r.get('scores',{}).get('Global Avg', r.get('scores',{}).get('global_avg'))
            else: mm[m]=r.get('scores',{}).get(m)
        out['metrics']=mm
    return out

arms={}
for e in man:
    for v in ['V0','V1']:
        arms[(e['id'],v)]=build_arm(e['id'],v)

def choose_arm(a0, a1):
    # frozen selection tuple: (PER, edits, abs(hyp-ref), candidate_index)
    t0=(a0['per'],a0['edits'],abs(a0['hyp_phonemes']-a0['ref_phonemes']),0)
    t1=(a1['per'],a1['edits'],abs(a1['hyp_phonemes']-a1['ref_phonemes']),1)
    return (0 if t0<=t1 else 1)

prompt_res={}
flips_native=[]; flips_fb=[]
for pi in prompts:
    slots=[f'B_p{pi:03d}_c0', f'B_p{pi:03d}_c1']
    rec={'prompt_index':pi,'lang':byid[slots[0]]['language'],'genre':byid[slots[0]]['genre'],'group':byid[slots[0]]['group'],'arms':{}}
    for s in slots:
        for v in ['V0','V1']:
            a=arms[(s,v)]
            rec['arms'][f'{v}_{s[-2:]}']=a
    for bk in ['native','fallback']:
        pv={v:[arms[(s,v)].get(bk,{}).get('per') for s in slots] for v in ['V0','V1']}
        if any(x is None for x in pv['V0']+pv['V1']): continue
        for v in ['V0','V1']:
            w=choose_arm(arms[(slots[0],v)][bk],arms[(slots[1],v)][bk])
            rec.setdefault('winners',{}).setdefault(bk,{})[v]=w
        w0=rec['winners'][bk]['V0']; w1=rec['winners'][bk]['V1']
        rec.setdefault('winner_flip',{})[bk]= (w0!=w1)
        rec.setdefault('winner_margin_pp',{})[bk]={'V0':round(abs(pv['V0'][0]-pv['V0'][1])*100,4),'V1':round(abs(pv['V1'][0]-pv['V1'][1])*100,4)}
        if w0!=w1:
            (flips_native if bk=='native' else flips_fb).append(pi)
    prompt_res[pi]=rec

# candidate-level deltas
cand=[]
for e in man:
    s=e['id']; d={'slot':s,'prompt_index':e['prompt_index'],'candidate_index':e['candidate_index'],'language':e['language'],'genre':e['genre'],'group':e.get('group')}
    for bk in ['native','fallback']:
        a=arms[(s,'V0')].get(bk); b=arms[(s,'V1')].get(bk)
        if a and b:
            d[bk+'_v0_per']=a['per']; d[bk+'_v1_per']=b['per']; d[bk+'_delta_pp']=round((a['per']-b['per'])*100,4)
            d[bk+'_text_same']=(a['texts'][a['selected_repeat']]==b['texts'][b['selected_repeat']])
            d[bk+'_v0_trunc']=a['truncated_repeats']; d[bk+'_v1_trunc']=b['truncated_repeats']; d[bk+'_v0_empty']=a['empty_repeats']; d[bk+'_v1_empty']=b['empty_repeats']
            d[bk+'_v0_repeat_range_pp']=round((max(a['pers'])-min(a['pers']))*100,4)
            d[bk+'_v1_repeat_range_pp']=round((max(b['pers'])-min(b['pers']))*100,4)
            d[bk+'_v0_text_distinct']=len(set(a['texts'])); d[bk+'_v1_text_distinct']=len(set(b['texts']))
    for m in ['songbench','mulan','allmusiccaps']:
        a=arms[(s,'V0')]['metrics'].get(m); b=arms[(s,'V1')]['metrics'].get(m)
        d[m+'_v0']=a; d[m+'_v1']=b; d[m+'_delta']=(round(a-b,6) if (a is not None and b is not None) else None)
    cand.append(d)

out={'schema':'yue2-v16-f04-quality-analysis/1','n_prompts':len(prompts),'n_candidates':len(cand),'prompt_results':prompt_res,'candidate_rows':cand,'flips_native':flips_native,'flips_fallback':flips_fb}
(A/'V16_F04_QUALITY_ANALYSIS.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('prompts',len(prompts),'candidates',len(cand))
print('flips native',flips_native,'fallback',flips_fb)
import statistics
for bk in ['native','fallback']:
    ds=[c[bk+'_delta_pp'] for c in cand if bk+'_delta_pp' in c]
    print(bk,'delta_pp n',len(ds),'mean',round(statistics.mean(ds),3) if ds else None,'median',round(statistics.median(ds),3) if ds else None,'maxabs',round(max(abs(x) for x in ds),2) if ds else None)
    print(bk,'text_same',sum(1 for c in cand if c.get(bk+'_text_same')),'/',len(ds))
for m in ['songbench','mulan','allmusiccaps']:
    ds=[c[m+'_delta'] for c in cand if c.get(m+'_delta') is not None]
    print(m,'n',len(ds),'mean',round(statistics.mean(ds),5) if ds else None,'maxabs',round(max(abs(x) for x in ds),4) if ds else None)