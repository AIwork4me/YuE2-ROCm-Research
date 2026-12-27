#!/usr/bin/env python3
"""F04 v1.6: V1-output identity vs formal v1.4 audio (flac/pcm24/interleaved fp32) and V1 repeatability."""
import json, hashlib
import numpy as np
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
A=F/'analysis/f04_vae_v16'
man=[json.loads(l) for l in (A/'latents_manifest.jsonl').read_text().splitlines() if l.strip()]
ref=json.loads((A/'reference_v1_arms.json').read_text())
def wr(p): return json.loads(p.read_text())
r1={r['id']:r for r in wr(A/'runs/V1/start1/worker_result.json')['results']}
r2={r['id']:r for r in wr(A/'runs/V1/start2/worker_result.json')['results']} if (A/'runs/V1/start2/worker_result.json').exists() else {}
v15={}
for st in ['start1','start2']:
    for r in wr(E/'analysis/f03/runs/V1'/st/'worker_result.json')['results']: v15.setdefault(r['id'],r)
mism=[]; interok=0; interbad=[]
for e in man:
    i=e['id']; a=r1[i]
    if e['kind']=='real':
        f=ref[i]['formal']
        arr=np.load(A/'runs/V1/start1'/(i+'.npy'))
        ih=hashlib.sha256(np.ascontiguousarray(arr.T).tobytes()).hexdigest()
        if ih==f['float32_samples_sha256']: interok+=1
        else: interbad.append(i)
        if a['flac_sha256']!=f['flac_sha256']: mism.append((i,'flac'))
        if a['pcm24_sha256']!=f['pcm24_samples_sha256']: mism.append((i,'pcm24'))
    if e['kind']=='boundary':
        v=v15.get(i); assert v is not None
        if a['fp32_sha256']!=v['fp32_sha256']: mism.append((i,'boundary_v15_fp32'))
    if e['kind']=='real' and e.get('inherited_v15'):
        v=v15.get(e['inherited_v15_latent_id']); assert v is not None
        if a['fp32_sha256']!=v['fp32_sha256']: mism.append((i,'anchor_v15_fp32'))
rep_bad=[]
for i,a in r1.items():
    if len(set(y['fp32_sha256'] for y in a['reps']))!=1: rep_bad.append((i,'s1_reps_differ'))
    if i in r2:
        b=r2[i]
        if b['fp32_sha256']!=a['fp32_sha256']: rep_bad.append((i,'s1_vs_s2'))
        if len(set(y['fp32_sha256'] for y in b['reps']))!=1: rep_bad.append((i,'s2_reps_differ'))
cold_diff1=[i for i,a in r1.items() if a['cold_fp32_sha256']!=a['fp32_sha256']]
cold_diff2=[i for i,a in r2.items() if a['cold_fp32_sha256']!=a['fp32_sha256']]
out={'n':len(r1),'n_start2':len(r2),'formal_real_n':48,'interleaved_fp32_equal':interok,'interleaved_fp32_mismatch':interbad,'flac_pcm24_mismatch':mism,'repeat_problems':rep_bad,'start1_cold_diff':cold_diff1,'start2_cold_diff':cold_diff2,'pass': (interok==48 and not mism and not rep_bad and len(r2)==51)}
(A/'V1_IDENTITY_CHECK.json').write_text(json.dumps(out,indent=1))
print(json.dumps(out)[:2000])