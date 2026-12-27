#!/usr/bin/env python3
import json
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
D=F/'analysis/f02_v16/diag_step27'
rep=json.loads((F/'analysis/f02_v16/repeat/repeat_summary.json').read_text())
ind=json.loads((F/'analysis/f02_v16/indep/indep_summary.json').read_text())
trg=json.loads((D/'trigger_summary.json').read_text())
tie=json.loads((D/'tie_audit_verify.json').read_text())
i1=json.loads((D/'intervene_B0_fixR/result_recovered.json').read_text())
i2=json.loads((D/'intervene_B0_fixR_full/result_recovered.json').read_text())
out={'schema':'yue2-v16-f02-summary/1',
 'report':str(F/'V16_F02_DIVERGENCE_REPORT.md'),
 'prereg':{'PREREGISTRATION_V16_sha256':'1bdf8909e9e06bbd63e004d8d28d72f554bc9609aa4c7f18cfb566faf31e7f6c','F02_PREREG_sha256':'a210973df92da07052f05127ed16a171d4de3bddd0a277c4c854d148a1b315ef'},
 'tie_audit_verify':tie,
 'repeatability':{a:{k:e[k] for k in ('sha256_equal','exact_equal','max_abs_diff','top1_agreement','step_time_median_s_primary','step_time_median_s_repeat')} for a,e in rep['arms'].items()},
 'step27_trigger':{'first_difference_step':27,'call_index':2938,'ord':104,'slot':['26','down',6144],'block':24,'channel':11,
     'exact_f64':-2.2734374160063453,'midpoint':-2.2734375,'R_u16':49170,'R_bf16':-2.28125,'B0_u16':49169,'B0_bf16':-2.265625,'oracle_u16':49169,
     'R_scale':0.01796259917318821,'B0_scale':0.017839567735791206,'relative_scale_diff':0.006896548123762405,'codes_diff_block24':53,
     'oracle_vs_R_code_mismatch':53,'oracle_vs_B0_code_mismatch':0,
     'conclusion':'R_exact double-rounding (f64->f32->bf16); oracle agrees with B0; NOT fp32 butterfly'},
 'causal_intervention':{'short_steps':i1['steps'],'short_first_diff':i1['vs_primary_R']['first_diff_step'],'short_exact_prefix_rows':i1['vs_primary_R'].get('exact_prefix_rows'),
     'full_steps':i2['steps'],'full_first_diff':i2['vs_primary_R']['first_diff_step'],'full_exact_prefix_rows':i2['vs_primary_R']['exact_prefix_rows'],
     'full_n_exact':i2['vs_primary_R']['n_exact_steps'],'full_max_rel_l2':i2['vs_primary_R']['max_rel_l2'],
     'note':'B0 with step27 ord104 quant replaced by R captured q/scale: logits exact to R rows 0..33; new divergence at 34. Both jobs exited 1 in a chunk-slice compare bug after writing logits; numbers recovered offline.'},
 'indep':{s:{'steps':r['steps_expected'],'R_vs_B1':{k:r['R_vs_B1'][k] for k in ('top1_agreement','top5_overlap_mean','relative_l2_max','max_abs_diff_max','first_top1_divergence','verdict')}} for s,r in ind['slots'].items()},
 'indep_B0_status':'supplemental; reprioritized to 850 after F04; pending at report time (not measured)'}
(D/'v16_f02_summary.json').write_text(json.dumps(out,indent=2)+'\n')
print('wrote v16_f02_summary.json')
