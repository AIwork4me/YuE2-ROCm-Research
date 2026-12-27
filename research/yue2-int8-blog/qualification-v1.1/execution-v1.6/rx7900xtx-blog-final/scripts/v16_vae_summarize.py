#!/usr/bin/env python3
"""F04 v1.6: repeatability, timing summary, boundary tests from VAE_NUMERICS_V16 + worker results."""
import json, statistics, hashlib
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
E=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification')
A=F/'analysis/f04_vae_v16'
man=[json.loads(l) for l in (A/'latents_manifest.jsonl').read_text().splitlines() if l.strip()]
num=json.loads((A/'VAE_NUMERICS_V16.json').read_text()); per=num['per_latent']
def wr(p): return json.loads(p.read_text())
def byid(p): return {r['id']:r for r in wr(p)['results']}
w16={'V1_s1':byid(A/'runs/V1/start1/worker_result.json'),'V1_s2':(byid(A/'runs/V1/start2/worker_result.json') if (A/'runs/V1/start2/worker_result.json').exists() else {}),
     'V0_s1':byid(A/'runs/V0/start1/worker_result.json'),'V0_s2':byid(A/'runs/V0/start2/worker_result.json')}
w15={('V0','s1'):byid(E/'analysis/f03/runs/V0/start1/worker_result.json'),('V0','s2'):byid(E/'analysis/f03/runs/V0/start2/worker_result.json'),
     ('V1','s1'):byid(E/'analysis/f03/runs/V1/start1/worker_result.json'),('V1','s2'):byid(E/'analysis/f03/runs/V1/start2/worker_result.json')}

def steqs(rec): return len(set(x['fp32_sha256'] for x in rec['reps']))==1
# ---- repeatability
v1_ids=[e['id'] for e in man]
v1_s1eq=sum(1 for i in v1_ids if steqs(w16['V1_s1'][i])); v1_s2eq=sum(1 for i in v1_ids if i in w16['V1_s2'] and steqs(w16['V1_s2'][i]))
v1_cross=sum(1 for i in v1_ids if i in w16['V1_s2'] and w16['V1_s1'][i]['fp32_sha256']==w16['V1_s2'][i]['fp32_sha256'])
v1_5=sum(1 for i in v1_ids if i in w16['V1_s2'] and len(set([x['fp32_sha256'] for x in w16['V1_s1'][i]['reps']]+[x['fp32_sha256'] for x in w16['V1_s2'][i]['reps']]))==1)
v1_cold_eq=sum(1 for i in v1_ids if w16['V1_s1'][i]['cold_fp32_sha256']==w16['V1_s1'][i]['fp32_sha256'])
v1_cold_diff=[i for i in v1_ids if w16['V1_s1'][i]['cold_fp32_sha256']!=w16['V1_s1'][i]['fp32_sha256']]
anchors=[e['id'] for e in man if e['kind']=='real' and e.get('inherited_v15')]
boundary=[e['id'] for e in man if e['kind']=='boundary']
repeat6=['B_p053_c0','B_p012_c0','B_p171_c0','B_p106_c0','B_p114_c0','B_p090_c0']
v0_two=['B_p053_c0','B_p012_c0','B_p171_c0','B_p106_c0','B_p114_c0','B_p090_c0']+boundary
# v0 anchors from v1.5
a_eq=0
for e in man:
    if e['id'] in anchors:
        vid=e['inherited_v15_latent_id']; r1=w15[('V0','s1')][vid]; r2=w15[('V0','s2')][vid]
        if r1['fp32_sha256']==r2['fp32_sha256'] and steqs(r1) and steqs(r2): a_eq+=1
v0_cross=sum(1 for i in v0_two if w16['V0_s1'][i]['fp32_sha256']==w16['V0_s2'][i]['fp32_sha256'])
v0_s1eq=sum(1 for i in w16['V0_s1'] if steqs(w16['V0_s1'][i]))
v0_s1_ids=list(w16['V0_s1']); v0_s2_ids=list(w16['V0_s2'])
v0_new=[e['id'] for e in man if e['kind']=='real' and not e.get('inherited_v15')]
v0_new_ge5=sum(1 for i in v0_new if len(w16['V0_s1'][i]['reps'])>=5)
rep={'schema':'yue2-v16-vae-repeatability/1','n_inputs':len(man),
 'v1':{'n':len(v1_ids),'start1_reps_bit_equal':v1_s1eq,'start2_reps_bit_equal':v1_s2eq,'cross_process_equal':v1_cross,'all_5_steady_equal':v1_5,'cold_equals_steady_start1':v1_cold_eq,'cold_diff_start1':v1_cold_diff,'steady_per_input':5}, 
 'v0':{'n':len(v1_ids),'anchors_v15_2proc_5steady_equal':a_eq,'anchor_n':len(anchors),'boundary_plus_repeat6_v16_cross_process_equal':v0_cross,'subset_n':len(v0_two),'start1_within_reps_equal':v0_s1eq,'start1_n':len(v0_s1_ids),'start2_n':len(v0_s2_ids),'new40_with_ge5_steady':v0_new_ge5,'new40_n':len(v0_new),'two_process_inputs':len(anchors)+len(v0_two),'single_process_inputs':len(v1_ids)-(len(anchors)+len(v0_two))},
 'v0_two_process_ids':anchors+v0_two,
 'v0_single_process_ids':[i for i in v1_ids if i not in anchors+v0_two],
 'passed_5_steady_all_inputs_v0': v0_new_ge5==len(v0_new) and a_eq==len(anchors),
 'passed_two_process_all_inputs_v0': False}
(A/'VAE_REPEATABILITY_V16.json').write_text(json.dumps(rep,indent=1))
print(json.dumps(rep,indent=1)[:2000])

# ---- timing summary
def med(a): return float(statistics.median(a)) if a else None
real=[e['id'] for e in man if e['kind']=='real']
byv={}
for v in ['V0','V1']:
    k=v.lower()
    meds=[per[i]['timing'][k+'_median'] for i in real]
    byv[v]={'sum_median_s_real48':round(sum(meds),3),'n':len(meds),'min_median_s':round(min(meds),3),'max_median_s':round(max(meds),3),
            'steady_counts_min':min(len(per[i]['timing'][k+'_steady']) for i in real),'steady_counts_max':max(len(per[i]['timing'][k+'_steady']) for i in real),
            'sum_first_call_s_real48':round(sum(per[i]['timing'][k+'_first_call'] for i in real),1),
            'min_first_call_s':round(min(per[i]['timing'][k+'_first_call'] for i in real),2),'max_first_call_s':round(max(per[i]['timing'][k+'_first_call'] for i in real),2)}
ratios=[per[i]['timing']['v0_median']/per[i]['timing']['v1_median'] for i in real]
ts={'schema':'yue2-v16-vae-timing-summary/1','by_variant':byv,'sum_audio_seconds_real48':round(sum(per[i]['audio_seconds'] for i in real),3),
    'speedup_sum_medians':round(byv['V0']['sum_median_s_real48']/byv['V1']['sum_median_s_real48'],3),
    'paired_median_speedup':round(float(statistics.median(ratios)),3),'paired_min_speedup':round(min(ratios),3),'paired_max_speedup':round(max(ratios),3),
    'boundary':{i:{'frames':per[i]['frames'],'v0_median':per[i]['timing']['v0_median'],'v1_median':per[i]['timing']['v1_median'],'v0_first_call':per[i]['timing']['v0_first_call'],'v1_first_call':per[i]['timing']['v1_first_call']} for i in boundary}}
(A/'VAE_TIMING_SUMMARY_V16.json').write_text(json.dumps(ts,indent=1))
print(json.dumps(ts,indent=1)[:1500])

# ---- boundary tests
tests=[]
for i in boundary:
    x=per[i]; fr=x['frames']
    tiles=[]
    for start in range(0,fr,1024):
        end=min(fr,start+1024); left=max(0,start-16); right=min(fr,end+16); tiles.append({'start':start,'end':end,'left':left,'right':right,'input_len':right-left})
    tests.append({'latent_id':i,'frames':fr,'expected_output_frames':1920*fr-64,'audio_seconds':x['audio_seconds'],'tiles':tiles,'tile_input_lengths':[t['input_len'] for t in tiles],
                  'shape_ok':x['threshold_checks'].get('shape_match'),'finite':x['threshold_checks'].get('finite'),'v0_vs_v1':x['metrics'],'multires_logmag_nrmse':x['multires']['max_logmag_nrmse'],'threshold_checks':x['threshold_checks'],'pass':x['pass'],
                  'pcm24_bit_equal':x['pcm24']['pcm24_bit_equal'],'pcm24_mismatch_fraction':x['pcm24'].get('pcm24_mismatch_fraction'),'v0_flac_sha256':x['v0_flac_sha256'],'v1_flac_sha256':x['v1_flac_sha256']})
b={'schema':'yue2-v16-vae-boundary-tests/1','source':'prefix crops of frozen real_en_short_1717f (B_p115_c1) latents, same bytes as v1.5 boundary latents','boundary_frames':[1023,1024,1025],'core_frames':1024,'halo_frames':16,'tests':tests,'all_pass':all(t['pass'] for t in tests),'all_finite':all(t['finite'] for t in tests),'all_shape_ok':all(t['shape_ok'] for t in tests),'pcm24_bit_identical_all':all(t['pcm24_bit_equal'] for t in tests)}
(A/'VAE_BOUNDARY_TESTS_V16.json').write_text(json.dumps(b,indent=1))
print('boundary all pass',b['all_pass'],'pcm24 all eq',b['pcm24_bit_identical_all'])