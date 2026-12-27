#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/analysis/f01_v16')
F=ROOT.parents[1]

def sha256_file(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def load_so(name, path):
    import importlib.util
    spec=importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None: raise RuntimeError(f'cannot load {name} from {path}')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def run_quant(mod, x, hc):
    q=torch.empty((1,x.shape[1]),dtype=torch.int8,device=x.device)
    s=torch.empty((x.shape[1]//128,),dtype=torch.float32,device=x.device)
    mod.quantize_act_h128(x.reshape(1,-1),q,s,hc); return q,s

def pair_stats(qr,sr,qt,st, detail_limit=None):
    cm=int((qr!=qt).sum()); n=qr.numel()
    dqr=qr.float()*sr.repeat_interleave(128); dqt=qt.float()*st.repeat_interleave(128)
    dl2=float((dqr-dqt).norm()/dqr.norm().clamp_min(1e-30)) if dqr.norm()>0 else 0.0
    sr_den=sr.clamp_min(1e-30)
    sr_max=float(((sr-st).abs()/sr_den).max()) if sr.numel() else 0.0
    maxdiff=int((qr.to(torch.int16)-qt.to(torch.int16)).abs().max()) if n else 0
    return {'codes':int(n),'mismatch':cm,'code_agreement':1.0-cm/n,'code_max_abs_diff':maxdiff,'scale_max_rel_diff':sr_max,'dequant_relative_l2':dl2}

def merge(acc, m):
    if acc is None: return dict(m); 
    acc['codes']+=m['codes']; acc['mismatch']+=m['mismatch']; acc['code_max_abs_diff']=max(acc['code_max_abs_diff'],m['code_max_abs_diff']); acc['scale_max_rel_diff']=max(acc['scale_max_rel_diff'],m['scale_max_rel_diff']); acc['dequant_relative_l2']=max(acc['dequant_relative_l2'],m['dequant_relative_l2']); acc['code_agreement']=1.0-acc['mismatch']/acc['codes']; return acc

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=ROOT/'B1_QUANT_VERIFY.json'); ap.add_argument('--limit',type=int,default=0); args=ap.parse_args()
    t0=time.time()
    man=json.loads((ROOT/'B1_BUILD_MANIFEST.json').read_text())
    builds={b['kind']:b for b in man['builds']}
    clean=builds['clean']; audit=builds['audit']
    for b in (clean,audit):
        assert sha256_file(Path(b['shared_library'])) == b['shared_library_sha256'], f'sha changed {b["kind"]}'
    b1=load_so(clean['name'], clean['shared_library']); b1a=load_so(audit['name'], audit['shared_library'])
    from sglang.srt.models.yue2 import int8_h128 as m
    b0=m._module(); h=m.hadamard(128,device='cuda'); hc=m._H128_COEFF
    assert 'b1' in b1.__name__ and Path(b1.__file__).resolve()==Path(clean['shared_library']).resolve()
    # structural identity of loaded extensions
    b0f=str(Path(b0.__file__).resolve()) if getattr(b0,'__file__',None) else None
    assert b0f and Path(b0f)!=Path(b1.__file__).resolve()
    # input capture
    u=np.load(F/'analysis/f04/captured_x_u16.npy')
    rows=[json.loads(l) for l in (F/'analysis/f04/per_activation2.jsonl').open()]
    if args.limit: rows=rows[:args.limit]
    xall=torch.from_numpy(u.view(np.int16)).view(torch.bfloat16).reshape(-1).cuda()
    # sanity: offsets contiguous and cover prefix; per_activation2 offset starts 0
    assert rows[0]['offset']==0
    # audit reset, then run B1 quant on every captured activation (device counters prove dispatch)
    audit_reset=b1a.b1_audit_reset(); assert list(audit_reset)==[0,0,0,0]
    pairs=[('R_legacy vs B0',None),('R_exact vs B0',None),('R_exact vs B1',None),('R_legacy vs B1',None),('B0 vs B1',None)]
    A={k:None for k,_ in pairs}; details={k:[] for k,_ in pairs}; by_phase={}; per_call=[]
    expected_blocks=0; audit_vs_clean_max=0; audit_vs_clean_mismatch=0
    for i,r in enumerate(rows):
        off=int(r['offset']); K=int(r['K']); x=xall[off:off+K].reshape(1,K).contiguous()
        qe,se=m._quantize_activation(x,h)
        ql,sl=m._quantize_activation_legacy(x,h)
        q0,s0=run_quant(b0,x,hc)
        q1,s1=run_quant(b1,x,hc)
        qa,sa=run_quant(b1a,x,hc)
        expected_blocks += K//128
        if not torch.equal(qa,q1) or not torch.equal(sa,s1):
            audit_vs_clean_mismatch += int((qa!=q1).sum()); audit_vs_clean_max=max(audit_vs_clean_max,float((sa-s1).abs().max()))
        vals={'R_legacy vs B0':(ql,sl,q0,s0),'R_exact vs B0':(qe,se,q0,s0),'R_exact vs B1':(qe,se,q1,s1),'R_legacy vs B1':(ql,sl,q1,s1),'B0 vs B1':(q0,s0,q1,s1)}
        for k in A:
            mr=merge(A[k],pair_stats(*vals[k])) if A[k] is not None else pair_stats(*vals[k]); A[k]=mr
        # phase aggregated for R_exact vs B1 and R_exact vs B0
        ph=r.get('phase','?'); bph=by_phase.setdefault(ph,{});
        for k in ('R_exact vs B0','R_exact vs B1','B0 vs B1'):
            mr=pair_stats(*vals[k]); bph.setdefault(k,{}); bph[k]=merge(bph[k],mr) if bph[k] else mr
        for k in ('R_exact vs B0','R_exact vs B1','B0 vs B1'):
            mr=pair_stats(*vals[k])
            if mr['mismatch']>0 and len(details[k])<80:
                idx=torch.nonzero(vals[k][0].reshape(-1)!=vals[k][2].reshape(-1)).flatten().cpu().numpy()[:20]
                for ii in idx.tolist():
                    bi=ii//128
                    details[k].append({'seq':i,'key':r.get('key'),'layer':r.get('layer'),'alias':r.get('alias'),'phase':ph,'K':K,'flat_index':ii,'block':bi,'ref_code':int(vals[k][0].reshape(-1)[ii]),'test_code':int(vals[k][2].reshape(-1)[ii]),'ref_scale':float(vals[k][1][bi]),'test_scale':float(vals[k][3][bi])})
        per_call.append({'seq':i,'key':r.get('key'),'K':K,'phase':ph,'R_exact_vs_B1_mismatch':int((qe!=q1).sum()),'R_exact_vs_B0_mismatch':int((qe!=q0).sum()),'B0_vs_B1_mismatch':int((q0!=q1).sum())})
        if i%500==0: print('row',i,flush=True)
    audit_end=list(b1a.b1_audit_read())
    audit_ok=(audit_end[0]==expected_blocks and audit_end[1]==len(rows) and audit_end[2]==0 and audit_end[3]==0)
    out={'schema':'yue2-v16-f01-b1-quant-verify/1','created_utc':datetime.now(timezone.utc).isoformat(),
         'torch':torch.__version__,'device':torch.cuda.get_device_name(0),'arch':torch.cuda.get_device_properties(0).gcnArchName,
         'source_sha256':clean['source_sha256'],'audit_source_sha256':audit['source_sha256'],
         'extension':{'clean_name':clean['name'],'clean_so':clean['shared_library'],'clean_so_sha256':clean['shared_library_sha256'],'audit_name':audit['name'],'audit_so':audit['shared_library'],'audit_so_sha256':audit['shared_library_sha256'],'b0_so':b0f,'b0_so_sha256':sha256_file(Path(b0f))},
         'rows':len(rows),'codes':sum(int(r['K']) for r in rows),'pairs':A,'mismatch_details_sample':details,'by_phase':by_phase,
         'audit':{'reset':audit_reset,'end':audit_end,'expected_quant_blocks':expected_blocks,'expected_quant_launches':len(rows),'exact_dispatch_match':audit_ok,'audit_vs_clean_mismatch':audit_vs_clean_mismatch,'audit_vs_clean_max_abs_scale_diff':audit_vs_clean_max},
         'elapsed_s':round(time.time()-t0,2)}
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('mismatch_details_sample','by_phase')},indent=2)[:20000])
    print('audit_ok',audit_ok,'audit_end',audit_end,'expected_blocks',expected_blocks)
if __name__=='__main__': main()
