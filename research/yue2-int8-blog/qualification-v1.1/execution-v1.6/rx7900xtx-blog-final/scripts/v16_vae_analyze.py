#!/usr/bin/env python3
"""F04 v1.6 VAE analysis: V0/V1 numerics, timing, repeatability, boundary, for 48 real + 3 boundary latents.
Reuses the exact v1.5 numeric metric code (v15_analyze_vae.scalar_metrics/multires/threshold_checks/pcm24_compare).
Inputs: latents_manifest.jsonl, runs/{V0,V1}/start*/worker_result.json + npy/flac, inherited v1.5 runs for 8 anchors.
"""
import json, csv, hashlib, importlib.util, math, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
D=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only')
A=F/'analysis/f04_vae_v16'
spec=importlib.util.spec_from_file_location('v15an', str(F/'scripts/v15_analyze_vae.py')); v15an=importlib.util.module_from_spec(spec); spec.loader.exec_module(v15an)
scalar_metrics=v15an.scalar_metrics; multires=v15an.multires; threshold_checks=v15an.threshold_checks; pcm24_compare=v15an.pcm24_compare
tol_doc=json.loads((D/'environment/vae_tolerance.json').read_text()); tol=tol_doc['thresholds_vs_V0']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jw(p): return json.loads(Path(p).read_text())

man=[json.loads(l) for l in (A/'latents_manifest.jsonl').read_text().splitlines() if l.strip()]
byid={e['id']:e for e in man}

def load_workers():
    out={}
    for v in ['V0','V1']:
        for st in ['start1','start2']:
            p=A/'runs'/v/st/'worker_result.json'
            if p.exists(): out[(v,st)]=jw(p)
    return out
v16w=load_workers()
v15w={}
for v in ['V0','V1']:
    for st in ['start1','start2']:
        p=E/'analysis/f03/runs'/v/st/'worker_result.json'
        if p.exists(): v15w[(v,st)]=jw(p)

def v15rec(v,st,latent_id):
    for r in v15w[(v,st)]['results']:
        if r['id']==latent_id: return r
    raise KeyError((v,st,latent_id))

def canon(e, variant):
    """return dict of canonical arrays/flac/timing for this latent and variant."""
    i=e['id']; inherited = (e['kind']=='real' and e.get('inherited_v15'))
    if inherited:
        vid=e['inherited_v15_latent_id']
        npy=E/'analysis/f03/runs'/variant/'start1'/(vid+'.npy')
        flac=E/'analysis/f03/runs'/variant/'start1'/(vid+'.flac')
        w1=v15rec(variant,'start1',vid); w2=v15rec(variant,'start2',vid)
        steady=w1['steady_gpu_seconds']+w2['steady_gpu_seconds']
        src='v1.5_inherited'
    else:
        if (variant,'start1') not in v16w: return None
        npy=A/'runs'/variant/'start1'/(i+'.npy'); flac=A/'runs'/variant/'start1'/(i+'.flac')
        rr=[r for r in v16w[(variant,'start1')]['results'] if r['id']==i]
        if not rr: return None
        w1=rr[0]
        steady=list(w1['steady_gpu_seconds'])
        w2=None
        if (variant,'start2') in v16w:
            r2=[r for r in v16w[(variant,'start2')]['results'] if r['id']==i]
            if r2: w2=r2[0]; steady+=list(w2['steady_gpu_seconds'])
        src='v1.6'
    if not npy.exists(): return None
    return {'npy':npy,'flac':flac,'w1':w1,'w2':w2,'steady':steady,'source':src,'steady_median': round(float(np.median(steady)),6) if steady else None, 'first_call': w1.get('first_call_seconds'), 'first_call_s2': (w2.get('first_call_seconds') if w2 else None), 'fp32_sha256': w1.get('fp32_sha256'), 'cold_fp32_sha256': w1.get('cold_fp32_sha256'), 'flac_sha256': w1.get('flac_sha256'), 'pcm24_sha256': w1.get('pcm24_sha256')}

per={}; csvrows=[]
for e in man:
    i=e['id']
    c0=canon(e,'V0'); c1=canon(e,'V1')
    if c0 is None or c1 is None:
        print('MISSING canonical', i, c0 is None, c1 is None); continue
    a=np.load(c0['npy']); b=np.load(c1['npy'])
    m=scalar_metrics(a,b); mr=multires(a,b); chk,_=threshold_checks(m,mr,tol)
    # pcm24
    from soundfile import read as sfread
    pa,sra=sfread(str(c0['flac']), dtype='int32', always_2d=True); pb,srb=sfread(str(c1['flac']), dtype='int32', always_2d=True)
    pc=pcm24_compare(pa,pb)
    passall=bool(all(chk.values()))
    per[i]={'kind':e['kind'],'prompt_index':e['prompt_index'],'candidate_index':e['candidate_index'],'group':e.get('group'),'language':e.get('language'),'genre':e.get('genre'),'bucket':e.get('bucket'),'frames':e['frames'],'audio_seconds':e['audio_seconds'],'inherited_v15':bool(e.get('inherited_v15')),
            'v0_source':c0['source'],'v1_source':c1['source'],'metrics':m,'multires':mr,'threshold_checks':chk,'pass':passall,
            'pcm24':pc,'v0_flac_sha256':c0['flac_sha256'],'v1_flac_sha256':c1['flac_sha256'],'v0_pcm24_sha256':c0['pcm24_sha256'],'v1_pcm24_sha256':c1['pcm24_sha256'],
            'v0_fp32_sha256':c0['fp32_sha256'],'v1_fp32_sha256':c1['fp32_sha256'],'v1_cold_fp32_sha256':c1['cold_fp32_sha256'],
            'timing':{'v0_steady':c0['steady'],'v0_median':c0['steady_median'],'v0_first_call':c0['first_call'],'v0_first_call_s2':c0['first_call_s2'],'v1_steady':c1['steady'],'v1_median':c1['steady_median'],'v1_first_call':c1['first_call'],'v1_first_call_s2':c1['first_call_s2']}}
    # timing raw csv
    for v,c in [('V0',c0),('V1',c1)]:
        for j,s_ in enumerate(c['steady']): csvrows.append([v,'v1.6' if c['source']=='v1.6' else 'v1.5_inherited',i,e['kind'],e['frames'],e['audio_seconds'],'steady',j,s_])
        if c['first_call'] is not None: csvrows.append([v,'v1.6' if c['source']=='v1.6' else 'v1.5_inherited',i,e['kind'],e['frames'],e['audio_seconds'],'cold',-1,c['first_call']])

print('latents with numerics', len(per), '/', len(man))
print('all pass', sum(1 for x in per.values() if x['pass']), '/', len(per))
print('any fail', [k for k,x in per.items() if not x['pass']][:20])
# aggregate
def agg(prefix):
    xs=[(i,x) for i,x in per.items() if x['kind']=='real']
    vals={}
    for k in ['max_abs_error','nrmse','snr_db','multires_logmag_nrmse','peak_relative_diff','rms_relative_diff','silence_fraction_abs_diff','clip_fraction_abs_diff']:
        vv=[]
        for i,x in xs:
            v=x['metrics'].get(k) if k!='multires_logmag_nrmse' else x['multires']['max_logmag_nrmse']
            if v is not None: vv.append((v,i))
        if vv:
            worst=max(vv) if k!='snr_db' else min(vv)
            vals[k]={'worst':worst[0],'latent':worst[1]}
    return vals
agg_real=agg('real')
print(json.dumps(agg_real,indent=1)[:2000])
out={'schema':'yue2-v16-vae-numerics/1','generated_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),'tolerance':{'source':str(D/'environment/vae_tolerance.json'),'sha256':sha(D/'environment/vae_tolerance.json'),'thresholds_vs_V0':tol},'n_inputs':len(per),'n_real':sum(1 for x in per.values() if x['kind']=='real'),'n_boundary':sum(1 for x in per.values() if x['kind']=='boundary'),'all_pass':all(x['pass'] for x in per.values()),'n_pass':sum(1 for x in per.values() if x['pass']),'pcm24_bit_identical_all':all(x['pcm24']['pcm24_bit_equal'] for x in per.values()),'aggregate_real':agg_real,'per_latent':per}
(A/'VAE_NUMERICS_V16.json').write_text(json.dumps(out,indent=1))
with open(A/'VAE_TIMING_RAW_V16.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['variant','source','latent_id','kind','frames','audio_seconds','phase','rep','gpu_decode_seconds']); w.writerows(csvrows)
print('WROTE', A/'VAE_NUMERICS_V16.json', A/'VAE_TIMING_RAW_V16.csv')