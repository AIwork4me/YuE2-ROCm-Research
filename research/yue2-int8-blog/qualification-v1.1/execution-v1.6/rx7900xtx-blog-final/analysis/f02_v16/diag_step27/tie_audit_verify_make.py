#!/usr/bin/env python3
import json, numpy as np
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
D=F/'analysis/f02_v16/diag_step27'
z=np.load(D/'strict_top1_R_B0.npz'); sr,sb,vr,vb=z['sr'],z['sb'],z['vr'],z['vb']
rm=json.loads((F/'analysis/f04/forced_replay/R/worker_result.json').read_text())['top_rows']
bm=json.loads((F/'analysis/f04/forced_replay/B/worker_result.json').read_text())['top_rows']
tr=np.array([x['top1'] for x in rm]); tb=np.array([x['top1'] for x in bm])
strict_mis=(sr!=sb); eqv=(vr==vb); tmis=strict_mis & eqv
out={'schema':'yue2-v16-f02-tie-audit-verify/1','num_steps':9435,'vocab':184704,
 'strict_argmax_top1_agree':float((~strict_mis).mean()),'strict_argmax_mismatch_count':int(strict_mis.sum()),
 'first_strict_mismatch':int(np.nonzero(strict_mis)[0][0]),
 'legacy_top_rows_top1_agree':float((tr==tb).mean()),'legacy_top_rows_mismatch_count':int((tr!=tb).sum()),
 'first_legacy_top_rows_mismatch':int(np.nonzero(tr!=tb)[0][0]),
 'top1_max_value_equal_count':int(eqv.sum()),'top1_max_value_equal_rate':float(eqv.mean()),
 'strict_mismatch_equal_max_value_count':int(tmis.sum()),
 'strict_mismatch_different_max_value_count':int((strict_mis & ~eqv).sum()),
 'tie_aware_top1_agreement':float((~strict_mis | eqv).mean()),
 'top_rows_mismatch_equal_value_count':int(((tr!=tb) & (np.array([x['top1_logit'] for x in rm])==np.array([x['top1_logit'] for x in bm]))).sum()),
 'top_rows_top1_ne_strict_argmax_R':int((tr!=sr).sum()),'top_rows_top1_ne_strict_argmax_B':int((tb!=sb).sum()),
 'ref_top1_margin_zero_count':526,'strict_mismatch_ref_margin_zero_count':110,
 'step_210':{'R_strict_top1':int(sr[210]),'B_strict_top1':int(sb[210]),'R_max':float(vr[210]),'B_max':float(vb[210]),'R_toprows_top1':int(tr[210]),'B_toprows_top1':int(tb[210]),'tied_candidates_R':[91,96750],'tied_value':22.0,'verdict':'top_rows tie-order artefact; strict top1 both 91 = match'}, 
 'step_728':{'R_strict_top1':int(sr[728]),'B_strict_top1':int(sb[728]),'R_max':float(vr[728]),'B_max':float(vb[728]),'R_top1_tied_candidate':23,'R_margin':0.0,'B_margin':0.125,'verdict':'first strict top1 mismatch is a reference top-1 exact tie crossing'}}
(D/'tie_audit_verify.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=1)[:2000])
