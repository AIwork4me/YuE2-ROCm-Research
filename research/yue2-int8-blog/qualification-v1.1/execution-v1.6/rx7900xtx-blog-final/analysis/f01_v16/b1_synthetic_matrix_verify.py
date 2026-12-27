#!/usr/bin/env python3
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_v16')
REF=ROOT.parent/'f01_ref_v16'
def load_so(name,path):
 spec=importlib.util.spec_from_file_location(name,str(path)); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
man=json.loads((ROOT/'B1_BUILD_MANIFEST.json').read_text()); builds={b['kind']:b for b in man['builds']}
b1=load_so(builds['clean']['name'],builds['clean']['shared_library']); b1a=load_so(builds['audit']['name'],builds['audit']['shared_library'])
from sglang.srt.models.yue2 import int8_h128 as M
b0=M._module(); h=M.hadamard(128,device='cuda'); hc=M._H128_COEFF
z=np.load(REF/'results/matrix_reference_outputs.npz',allow_pickle=False)
K=z['K'].astype(int); off=z['offsets'].astype(int); xu=z['x_u16']; names=z['names'].tolist(); cats=z['categories'].tolist()
assert len(K)==len(names)==126 and xu.size==int(off[-1])
def run(mod, x):
 q=torch.empty((1,x.shape[1]),dtype=torch.int8,device='cuda'); s=torch.empty((x.shape[1]//128,),dtype=torch.float32,device='cuda'); mod.quantize_act_h128(x,q,s,hc); return q.cpu().numpy().reshape(-1), s.cpu().numpy()
def ref_run(x):
 q,s=M._quantize_activation(x,h); return q.cpu().numpy().reshape(-1), s.cpu().numpy()
def metrics(qr,sr,qt,st):
 cm=int((qr!=qt).sum()); dqr=qr.astype(np.float64)*np.repeat(sr,128); dqt=qt.astype(np.float64)*np.repeat(st,128); sl=((sr.astype(np.float64)-st.astype(np.float64)).__abs__()/np.maximum(np.abs(sr),1e-30)).max() if sr.size else 0.0
 dl=float(np.linalg.norm(dqr-dqt)/max(np.linalg.norm(dqr),1e-30))
 return {'codes':int(qr.size),'code_mismatch':cm,'code_exact_agreement':1-cm/qr.size,'code_max_abs_diff':int(np.abs(qr.astype(np.int16)-qt.astype(np.int16)).max()) if qr.size else 0,'scale_max_rel_diff':float(sl),'dequant_relative_l2_max':dl}
pairs={k:{'code_mismatch':0,'codes':0,'code_max_abs_diff':0,'scale_max_rel_diff':0.0,'dequant_relative_l2_max':0.0,'worst':None} for k in ('R_oracle vs B1','R_oracle vs B0','R_exact vs B1','R_exact vs B0','R_oracle vs R_exact','B0 vs B1')}
percase=[]
boff=(off//128).astype(int)
assert int(boff[-1])==int(z['oracle_scale'].size)
b1a.b1_audit_reset(); expected_blocks=0
for i in range(len(K)):
 k=int(K[i]); x=torch.from_numpy(xu[off[i]:off[i+1]].view(np.int16)).view(torch.bfloat16).reshape(1,k).cuda()
 qb1,sb1=run(b1,x); qa,sa=run(b1a,x); qb0,sb0=run(b0,x); qe,se=ref_run(x); qo,so=z['oracle_codes'][off[i]:off[i+1]],z['oracle_scale'][boff[i]:boff[i+1]]
 expected_blocks += k//128
 assert np.array_equal(qb1,qa) and np.array_equal(sb1,sa)
 vals={'R_oracle vs B1':(qo,so,qb1,sb1),'R_oracle vs B0':(qo,so,qb0,sb0),'R_exact vs B1':(qe,se,qb1,sb1),'R_exact vs B0':(qe,se,qb0,sb0),'R_oracle vs R_exact':(qo,so,qe,se),'B0 vs B1':(qb0,sb0,qb1,sb1)}
 rec={'name':names[i],'category':cats[i],'K':k}
 for kk,v in vals.items():
  mm=metrics(*v); rec[kk]={k2:mm[k2] for k2 in ('code_mismatch','code_max_abs_diff','scale_max_rel_diff','dequant_relative_l2_max')}
  a=pairs[kk]; a['codes']+=mm['codes']; a['code_mismatch']+=mm['code_mismatch']; a['code_max_abs_diff']=max(a['code_max_abs_diff'],mm['code_max_abs_diff']); a['scale_max_rel_diff']=max(a['scale_max_rel_diff'],mm['scale_max_rel_diff']); a['dequant_relative_l2_max']=max(a['dequant_relative_l2_max'],mm['dequant_relative_l2_max']); a['worst']=mm['dequant_relative_l2_max']>=(a['worst']['dequant_relative_l2_max'] if a['worst'] else -1) and {'name':names[i],'category':cats[i],'K':k,'code_mismatch':mm['code_mismatch'],'scale_max_rel_diff':mm['scale_max_rel_diff'],'dequant_relative_l2_max':mm['dequant_relative_l2_max']} or a['worst']
 percase.append(rec)
for a in pairs.values(): a['code_exact_agreement']=1-a['code_mismatch']/a['codes']
audit=b1a.b1_audit_read(); out={'schema':'yue2-v16-f01-b1-synthetic-matrix/1','cases':len(K),'codes':int(xu.size),'blocks':expected_blocks,'pairs':pairs,'audit':{'end':list(audit),'expected_blocks':expected_blocks,'expected_launches':len(K)},'per_case':percase}
(ROOT/'B1_SYNTHETIC_MATRIX_VERIFY.json').write_text(json.dumps(out,indent=1)+'\n')
print(json.dumps({'cases':len(K),'codes':int(xu.size),'audit_end':list(audit),'pairs':{k:{k2:v for k2,v in a.items() if k2!='worst'} for k,a in pairs.items()}},indent=2))
print('worst',json.dumps({k:a['worst'] for k,a in pairs.items()},indent=1))
