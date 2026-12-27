#!/usr/bin/env python3
import importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, torch
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
ROOT=F/'analysis/f01_v16'
os.environ.update({'SGLANG_YUE2_BASE_MODEL':'/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B','SGLANG_YUE2_VAE_DIR':'/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy','SGLANG_YUE2_INT8':'1','SGLANG_YUE2_INT8_SCOPE':'all','SGLANG_YUE2_INT8_LM_HEAD':'0','SGLANG_YUE2_INT8_KEEP_BF16':'*.v,17.down,9.down,16.down','SGLANG_YUE2_INT8_FUSED_QUANT':'1','SGLANG_YUE2_INT8_QUANT_REF':'exact','SGLANG_YUE2_JIT_GEMV':'1'})
def load_so(name,path):
 spec=importlib.util.spec_from_file_location(name,str(path)); mo=importlib.util.module_from_spec(spec); spec.loader.exec_module(mo); return mo
man=json.loads((ROOT/'B1_BUILD_MANIFEST.json').read_text()); builds={b['kind']:b for b in man['builds']}
b1=load_so(builds['clean']['name'],builds['clean']['shared_library'])
from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2 import int8_h128 as M
rt=Yue2Runtime.from_paths(Path('/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b'),Path('/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy'),torch.device('cuda'))
b0=M._module(); h=M.hadamard(128,device='cuda'); hc=M._H128_COEFF
modules={}
for li,layer in enumerate(rt.model.model.layers):
 for alias,modu in (('q',layer.self_attn.q_proj),('k',layer.self_attn.k_proj),('v',layer.self_attn.v_proj),('o',layer.self_attn.o_proj),('gate',layer.mlp.gate_proj),('up',layer.mlp.up_proj),('down',layer.mlp.down_proj)):
  if isinstance(modu,M.Int8H128Linear): modules[f'{li}.{alias}']=modu
print('modules',len(modules),flush=True)
u=np.load(F/'analysis/f04/captured_x_u16.npy'); rows=[json.loads(l) for l in (F/'analysis/f04/per_activation2.jsonl').open()]
first={}
for r in rows:
 if r['key'] not in first: first[r['key']]=r
assert set(first)==set(modules)==set(f'{i}.{a}' for i in range(28) for a in ('q','k','o','gate','up'))|set(f'{i}.down' for i in range(28) if i not in (9,16,17))
def run_quant(mod,x):
 q=torch.empty((1,x.shape[1]),dtype=torch.int8,device='cuda'); s=torch.empty((x.shape[1]//128,),dtype=torch.float32,device='cuda'); mod.quantize_act_h128(x.reshape(1,-1),q,s,hc); return q,s
res=[]; t0=time.time()
for idx,key in enumerate(sorted(modules)):
 r=first[key]; K=int(r['K']); off=int(r['offset']); x=torch.from_numpy(u[off:off+K].view(np.int16)).view(torch.bfloat16).reshape(1,K).cuda(); modu=modules[key]
 q,s=run_quant(b1,x)
 y1=torch.empty((1,modu.out_features),dtype=torch.bfloat16,device='cuda'); b1.linear(y1,q,modu._qw,s,modu._sw)
 y0=torch.empty((1,modu.out_features),dtype=torch.bfloat16,device='cuda'); b0.linear(y0,q,modu._qw,s,modu._sw)
 xq_cpu=q.cpu().numpy().astype(np.int64)[0]; w_cpu=modu._qw[:16].cpu().numpy().astype(np.int64); sw_cpu=modu._sw[:16].cpu().numpy().astype(np.float64); xs_cpu=s.cpu().numpy().astype(np.float64)
 acc=np.zeros(16,dtype=np.float64)
 for blk in range(K//128):
  sl=slice(blk*128,(blk+1)*128); dot=(w_cpu[:,sl]*xq_cpu[sl][None,:]).sum(axis=1); acc+=dot.astype(np.float64)*xs_cpu[blk]*sw_cpu
 ref=torch.from_numpy(acc).to(torch.bfloat16); y1_16=y1[0,:16].cpu(); y0_16=y0[0,:16].cpu()
 def st(y):
  eq=int((y==ref).sum()); return {'bf16_exact_agreement':eq/16.0,'max_abs_diff':float((y.float()-ref.float()).abs().max()),'relative_l2':float((y.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-30))}
 s1=st(y1_16); s0=st(y0_16); both={'bf16_exact_agreement':int((y1_16==y0_16).sum())/16.0,'max_abs_diff':float((y1_16.float()-y0_16.float()).abs().max()),'relative_l2':float((y1_16.float()-y0_16.float()).norm()/y0_16.float().norm().clamp_min(1e-30))}
 res.append({'key':key,'K':K,'rows_checked':16,'b1_vs_blockref':s1,'b0_vs_blockref':s0,'b1_vs_b0':both})
 if (idx+1)%30==0: print('modules',idx+1,'elapsed',round(time.time()-t0,1),flush=True)
def agg(which):
 xs=[r[which]['bf16_exact_agreement'] for r in res]; rel=[r[which]['relative_l2'] for r in res]; mx=[r[which]['max_abs_diff'] for r in res]
 return {'modules_checked':len(res),'exact_agreement_min':min(xs),'exact_agreement_mean':sum(xs)/len(xs),'max_abs_diff_max':max(mx),'relative_l2_max':max(rel),'all_modules':res}
out={'schema':'yue2-v16-f01-b1-gemv-verify/1','n_modules':len(res),'b1_vs_blockref':agg('b1_vs_blockref'),'b0_vs_blockref':agg('b0_vs_blockref'),'b1_vs_b0':agg('b1_vs_b0'),'elapsed_s':round(time.time()-t0,1)}
tol=json.loads(Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/environment/kernel_tolerance.json').read_text())['thresholds']
out['threshold_check_b1']={'gemv_bf16_output_exact_agreement_ok':out['b1_vs_blockref']['exact_agreement_min']>=tol['gemv_bf16_output_exact_agreement_min'],'gemv_relative_l2_ok':out['b1_vs_blockref']['relative_l2_max']<=tol['gemv_relative_l2_max']}
(ROOT/'B1_GEMV_VERIFY.json').write_text(json.dumps(out,indent=1)+'\n')
print(json.dumps({'b1':{k:v for k,v in out['b1_vs_blockref'].items() if k!='all_modules'},'b0':{k:v for k,v in out['b0_vs_blockref'].items() if k!='all_modules'},'b1_vs_b0':{k:v for k,v in out['b1_vs_b0'].items() if k!='all_modules'},'check':out['threshold_check_b1']},indent=2))
