#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math, os, time
from pathlib import Path
import numpy as np

def pct(xs,p): return float(np.percentile(np.asarray(xs,dtype=np.float64),p))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ref',type=Path,required=True); ap.add_argument('--cand',type=Path,required=True)
    ap.add_argument('--out-json',type=Path,required=True); ap.add_argument('--out-csv',type=Path,required=True)
    ap.add_argument('--label',default='compare')
    args=ap.parse_args()
    t0=time.time(); rm=json.loads((args.ref/'worker_result.json').read_text()); cm=json.loads((args.cand/'worker_result.json').read_text())
    ref=np.load(args.ref/'logits.npy',mmap_mode='r'); cand=np.load(args.cand/'logits.npy',mmap_mode='r')
    assert ref.shape==cand.shape, (ref.shape,cand.shape)
    n=int(ref.shape[0]); V=int(ref.shape[1])
    assert rm['sequence_sha256']==cm['sequence_sha256'], 'sequence sha differs'
    assert rm['prefix_sha256']==cm['prefix_sha256'], 'prefix sha differs'
    rtop=rm['top_rows']; ctop=cm['top_rows']
    assert len(rtop)==n and len(ctop)==n
    rows=[]; rels=[]; maxabs=[]; top1ok=[]; top5s=[]; margins_r=[]; margins_c=[]; first_nz=None; first_top1=None
    for i in range(n):
        max_abs=0.0; ss=0.0; rs=0.0; ra=-1e300; ca=-1e300; ri=0; ci=0
        for s in range(0,V,32768):
            a=np.asarray(ref[i,s:s+32768],dtype=np.float32); b=np.asarray(cand[i,s:s+32768],dtype=np.float32); d=b-a
            ma=float(np.max(np.abs(d))); max_abs=max(max_abs,ma)
            ss+=float(np.dot(d,d)); rs+=float(np.dot(a,a))
            ja=int(np.argmax(a)); jb=int(np.argmax(b))
            if float(a[ja])>ra: ra=float(a[ja]); ri=s+ja
            if float(b[jb])>ca: ca=float(b[jb]); ci=s+jb
        rel=math.sqrt(ss)/max(math.sqrt(rs),1e-30); rels.append(rel); maxabs.append(max_abs)
        t1=int(ri==ci); top1ok.append(t1)
        if max_abs>0 and first_nz is None: first_nz=i
        if not t1 and first_top1 is None: first_top1=i
        r5=rtop[i].get('top5_ids') or []; c5=ctop[i].get('top5_ids') or []
        top5=len(set(r5)&set(c5))/5.0 if r5 and c5 else 0.0; top5s.append(top5)
        rl=rtop[i].get('top5_logits') or rtop[i].get('top5_ids'); mr=float(rtop[i]['top1_logit']-rtop[i]['top5_logits'][1]) if rtop[i].get('top5_logits') else None; mc=float(ctop[i]['top1_logit']-ctop[i]['top5_logits'][1]) if ctop[i].get('top5_logits') else None
        if mr is None: mr=float('nan')
        if mc is None: mc=float('nan')
        margins_r.append(mr); margins_c.append(mc)
        rows.append({'index':i,'phase':rtop[i].get('phase',''),'top1_match':t1,'top5_overlap':top5,'ref_top1':ri,'cand_top1':ci,'ref_margin':mr,'cand_margin':mc,'max_abs_diff':max_abs,'relative_l2':rel})
        if i and i%2000==0: print('step',i,flush=True)
    # summaries
    def summ(ids):
        ii=list(ids); rr=[rels[i] for i in ii]; aa=[maxabs[i] for i in ii]; t1=[top1ok[i] for i in ii]; t5=[top5s[i] for i in ii]
        return {'n':len(ii),'top1_agreement':(sum(t1)/len(t1) if t1 else None),'top5_overlap_mean':(float(np.mean(t5)) if t5 else None),'relative_l2_mean':(float(np.mean(rr)) if rr else None),'relative_l2_median':(float(np.median(rr)) if rr else None),'relative_l2_p95':(pct(rr,95) if rr else None),'relative_l2_max':(max(rr) if rr else None),'max_abs_diff_max':(max(aa) if aa else None)}
    phases={} 
    for ph in ('abc','transition','semantic'):
        ii=[i for i,r in enumerate(rows) if r['phase']==ph]
        if ii: phases[ph]=summ(ii)
    wins=[];
    for a in range(0,n,1024):
        ii=range(a,min(a+1024,n)); w=summ(ii); w['start']=a; w['end']=min(a+1024,n); wins.append(w)
    # near-tie bins from reference margin
    mb=[m for m in margins_r if not math.isnan(m)]
    near={}
    for th in (0.01,0.1,0.5,1.0):
        ii=[i for i,m in enumerate(margins_r) if (not math.isnan(m) and abs(m)<th)]; near[str(th)]=summ(ii) if ii else {'n':0}
    near['all']=summ(range(n))
    # top1-mismatch details (sample up to 100)
    mism=[i for i in range(n) if not top1ok[i]]; mism_detail=[rows[i] for i in mism[:100]]
    out={'schema':'yue2-v16-forced-replay-compare/1','label':args.label,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
         'ref_dir':str(args.ref),'cand_dir':str(args.cand),'ref_arm':rm.get('arm'),'cand_arm':cm.get('arm'),
         'sequence_sha256':rm['sequence_sha256'],'prefix_sha256':rm['prefix_sha256'],'sequence_sha256_equal':rm['sequence_sha256']==cm['sequence_sha256'],'prefix_sha256_equal':rm['prefix_sha256']==cm['prefix_sha256'],
         'steps':n,'vocab':V,'first_nonzero_logit_diff':first_nz,'first_top1_divergence':first_top1,
         'summary':summ(range(n)),'phases':phases,'context_windows_1024':wins,'near_tie':near,
         'top1_mismatch_count':len(mism),'top1_mismatch_first10':mism[:10],'top1_mismatch_sample':mism_detail,
         'greedy_sequence_equal':rm.get('greedy_sequence_sha256')==cm.get('greedy_sequence_sha256'),
         'ref_worker_median_s':rm.get('step_time_median_s'),'cand_worker_median_s':cm.get('step_time_median_s'),
         'thresholds':{'top1_agreement_min':0.99,'relative_l2_max':0.01},
         'verdict':{'top1_ok':(sum(top1ok)/n)>=0.99,'relative_l2_ok':max(rels)<=0.01,'PASS':bool((sum(top1ok)/n)>=0.99 and max(rels)<=0.01)},
         'elapsed_s':round(time.time()-t0,2)}
    args.out_json.parent.mkdir(parents=True,exist_ok=True); args.out_json.write_text(json.dumps(out,indent=2)+'\n')
    with args.out_csv.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({k:out[k] for k in ('label','steps','first_nonzero_logit_diff','first_top1_divergence','top1_mismatch_count','greedy_sequence_equal','summary','verdict','elapsed_s')},indent=2))
    print('near',json.dumps(near)[:2000])
if __name__=='__main__': main()
