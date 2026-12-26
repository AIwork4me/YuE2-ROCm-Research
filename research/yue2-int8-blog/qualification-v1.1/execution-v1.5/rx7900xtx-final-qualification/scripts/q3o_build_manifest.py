#!/usr/bin/env python3
"""Build E/Q3O_AUDIO_TRANSFER_MANIFEST.csv from the frozen v1.4 evaluation inputs."""
import csv, hashlib, json, os, sys
import soundfile as sf

Q='/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1'
E=Q+'/execution-v1.5/rx7900xtx-final-qualification'
H=Q+'/execution-v1.3/rocm101-int8-only'
W='/home/rocm/yue2-int8-blog-1.4/state-v14/wsb'
inp=[json.loads(l) for l in open(W+'/evaluation_inputs_B.jsonl') if l.strip()]
amap={}
for l in open(W+'/scores/B/audio_manifest.jsonl'):
    r=json.loads(l); amap[(r['prompt_index'],r['candidate_index'])]=r
hrows=[json.loads(l) for l in open(H+'/metric_results_B.jsonl') if l.strip()]
hq={r['slot_id']:r for r in hrows if r.get('metric')=='Q3O'}
hbyflac={}
# H rows carry mp3 sha only; map via H slot_id -> need flac sha from v1.4 overlap unknown. Build from Q3O sha overlap below.
hby_flac={r['audio_sha256']:r for r in hq.values()}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while True:
            b=f.read(16*1024*1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

rows=[]; mism=0; mp3match=0; fh=0
for e in inp:
    i=e['prompt_index']; j=e['candidate_index']; seed=e['seed']
    slot=f'B_p{i:03d}_c{j}'
    vd=W+'/'+e['path']
    flac=vd+'/audio.flac'
    fsha=sha(flac)
    assert fsha==e['audio_flac_sha256'], (slot,'flac sha mismatch')
    info=sf.info(flac)
    sec=info.frames/info.samplerate
    a=amap[(i,j)]
    mp3=a['audio_path']
    msha=sha(mp3)
    assert msha==a['audio_sha256'], (slot,'mp3 sha mismatch')
    h=hby_flac.get(fsha)
    hq=0
    if h is not None:
        mp3match+=1
        assert h['slot_id']==slot
        hsub=h.get('sub_scores') or {}
        hval=h.get('value')
        hsec=hsub.get('input_audio_seconds')
        hq=1
    else:
        hsub={}; hval=''; hsec=''
    row={'slot_id':slot,'prompt_index':i,'candidate_index':j,'seed':seed,'lang':a.get('lang',''),
         'flac_path':flac,'flac_sha256':fsha,'flac_bytes':os.path.getsize(flac),'flac_seconds':round(sec,3),
         'flac_frames':info.frames,'flac_samplerate':info.samplerate,'flac_channels':info.channels,
         'q3o_audio_path':mp3,'q3o_audio_sha256':msha,'q3o_audio_bytes':os.path.getsize(mp3),
         'q3o_audio_seconds':hsec if hsec!='' else round(sec,3),
         'same_audio_h_ref':hq,'h_ref_slot_id':h['slot_id'] if h else '',
         'h_ref_q3o_value':hval,'h_ref_engine_variant':hsub.get('engine_variant',''),
         'h_ref_seconds':hsub.get('seconds',''),'h_ref_generated_tokens':hsub.get('generated_tokens','')}
    rows.append(row)

out=E+'/Q3O_AUDIO_TRANSFER_MANIFEST.csv'
with open(out,'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('wrote', out, 'rows', len(rows))
print('flac sha matched to H Q3O rows (same source audio):', mp3match)
print('flac seconds min/max:', min(r['flac_seconds'] for r in rows), max(r['flac_seconds'] for r in rows))
print('h q3o value distribution on overlap:', {v: sum(1 for r in rows if r['same_audio_h_ref'] and r['h_ref_q3o_value']==v) for v in sorted({r['h_ref_q3o_value'] for r in rows if r['same_audio_h_ref']})})
print(json.dumps(rows[0], ensure_ascii=False)[:1000])