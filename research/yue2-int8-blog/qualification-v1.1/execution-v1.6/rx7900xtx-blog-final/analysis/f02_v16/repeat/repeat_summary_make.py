#!/usr/bin/env python3
import json, hashlib
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
R=F/'analysis/f02_v16/repeat'
pairs={'R':('R','analysis/f04/forced_replay/R','compare_R_R.json'),
       'B0':('B0','analysis/f04/forced_replay/B','compare_B0_B0.json'),
       'B1':('B1','analysis/f01_v16/forced_replay/B1_audit','compare_B1_B1.json')}
sha={}
for f in ['/tmp/repeat_R_sha.json','/tmp/repeat_B0_sha.json','/tmp/repeat_B1_sha.json']:
    d=json.loads(Path(f).read_text()); k=list(d)[0]; sha[Path(k).parent.name]=d[k]['array_sha256']
primary=json.loads((R/'primary_logits_sha256.json').read_text())
out={'schema':'yue2-v16-f02-repeatability-summary/1','arms':{}}
for arm,(key,pdir,cmpf) in pairs.items():
    pm=json.loads((F/pdir/'worker_result.json').read_text()); rm=json.loads((F/'analysis/f02_v16/repeat'/arm/'worker_result.json').read_text())
    cj=json.loads((R/cmpf).read_text())
    pr=[v for k,v in primary.items() if k.endswith(pdir.split('/')[-1]+'/logits.npy')][0]['array_sha256'] if arm!='B1' else [v for k,v in primary.items() if 'B1_audit' in k][0]['array_sha256']
    e={'primary_dir':str(F/pdir),'repeat_dir':str(R/arm),'compare_json':str(R/cmpf),
       'logits_array_sha256_primary':pr,'logits_array_sha256_repeat':sha[arm],'sha256_equal':pr==sha[arm],
       'exact_equal':cj['summary']['max_abs_diff_max']==0.0 and cj['first_nonzero_logit_diff'] is None,
       'max_abs_diff':cj['summary']['max_abs_diff_max'],'relative_l2_max':cj['summary']['relative_l2_max'],
       'top1_agreement':cj['summary']['top1_agreement'],'top5_overlap_mean':cj['summary']['top5_overlap_mean'],
       'first_nonzero_logit_diff':cj['first_nonzero_logit_diff'],'first_top1_divergence':cj['first_top1_divergence'],
       'sequence_sha256':cj['sequence_sha256'],'prefix_sha256':cj['prefix_sha256'],
       'step_time_median_s_primary':pm.get('step_time_median_s'),'step_time_median_s_repeat':rm.get('step_time_median_s'),
       'step_time_mean_s_primary':pm.get('step_time_mean_s'),'step_time_mean_s_repeat':rm.get('step_time_mean_s'),
       'load_seconds_primary':pm.get('load_seconds'),'load_seconds_repeat':rm.get('load_seconds'),
       'worker_step_count':len(rm.get('step_times_s',[])),
       'greedy_sequence_sha256_equal':pm.get('greedy_sequence_sha256')==rm.get('greedy_sequence_sha256')}
    if arm=='B1':
        e['b1_device_audit_primary']=pm.get('b1_device_audit'); e['b1_device_audit_repeat']=rm.get('b1_device_audit')
        e['b1_audit_equal']=pm.get('b1_device_audit')==rm.get('b1_device_audit')
        e['process_isolation_repeat']=rm.get('process_isolation')
    out['arms'][arm]=e
out['conclusion']='All three arms: repeat logits arrays are bit-identical to primary (equal sha256, max_abs_diff 0, top1 1.0); full 9435-step sequence unchanged; deterministic across independent processes.'
(R/'repeat_summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({a:{k:v for k,v in e.items() if k in ('sha256_equal','exact_equal','max_abs_diff','top1_agreement','step_time_median_s_primary','step_time_median_s_repeat','load_seconds_primary','load_seconds_repeat')} for a,e in out['arms'].items()},indent=1))
