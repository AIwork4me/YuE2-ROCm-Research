#!/usr/bin/env python3
"""Independent CPU recomputation of the v1.4 public generation ledger.

No GPU, no model, no network. Reads only D/public or read-only local evidence.
Does not invent missing metrics: pending quantities remain PENDING.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics, sys, pathlib, datetime

D = pathlib.Path(__file__).resolve().parents[1]
CAMPAIGN = "YUE2-INT8-1.4-RX7900XTX-WSL2-B"
FP = "308577162a9d281d79aed5fd9812a643ef24e61ec0d88d285ba3bfe5d0f9258a"

def load_jsonl(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=pathlib.Path,default=D); ap.add_argument('--out',type=pathlib.Path,default=None)
    a=ap.parse_args(); root=a.root
    roster=list(csv.DictReader((root/'protocol/wsb_slots_B_384.csv').open()))
    rmap={r['slot_id']:r for r in roster}
    gen=load_jsonl(root/'generation_runs_B.jsonl')
    errors=[]; slots=set()
    for r in gen:
        sid=r.get('slot_id')
        if sid in slots: errors.append('duplicate slot '+str(sid))
        slots.add(sid)
        if sid not in rmap: errors.append('slot not in B roster: '+str(sid)); continue
        ro=rmap[sid]; i=int(ro['prompt_index']); j=int(ro['candidate_index'])
        if r.get('campaign_id')!=CAMPAIGN: errors.append(sid+' campaign')
        if r.get('arm')!='B': errors.append(sid+' arm')
        if r.get('status')!='success': errors.append(sid+' status')
        if int(r.get('seed',-1)) != int(ro['seed']): errors.append(sid+' seed')
        if r.get('runtime_fingerprint')!=FP: errors.append(sid+' fingerprint')
        if r.get('stop',{}).get('abc',{}).get('stop_reason') is None: errors.append(sid+' no abc stop')
        # local audio hash cross-check if private candidate is present (private path only; never copied to public)
        cand=PathEnvstate = pathlib.Path('/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B')/sid
        if (cand/'audio.flac').is_file():
            if sha(cand/'audio.flac') != r['audio']['flac_sha256']: errors.append(sid+' FLAC hash mismatch')
    walls=[]; auds=[]; stage={}
    for r in gen:
        w=float(r['client_wall_s']); au=r['audio']['frames']/48000.0
        walls.append(w); auds.append(au)
        s=r.get('yue2_stage_seconds',{})
        for k in ('yue2_nar_seconds','yue2_vae_decode_seconds','yue2_vae_write_seconds'):
            stage[k]=stage.get(k,0.0)+float(s.get(k,0.0))
    out={
      'schema':'yue2-v14-independent-recompute/1',
      'campaign_id':CAMPAIGN,
      'generated_public':len(gen),'generation_target':384,
      'validation_errors':errors,'generation_validation':'PASS' if not errors else 'FAIL',
      'sum_client_wall_s':round(sum(walls),6),'sum_audio_s':round(sum(auds),6),
      'aggregate_offline_rtf':round(sum(walls)/sum(auds),6) if auds else None,
      'mean_client_wall_s':round(statistics.mean(walls),3) if walls else None,
      'stage_sums_s':{k:round(v,3) for k,v in stage.items()},
      'asr_repeats':0,'candidate_metric_values':0,'selected_prompts':0,
      'pending':'scoring/candidate tables not yet complete at this snapshot'
    }
    if (root/'generation_runs_B.jsonl').exists():
        out['generation_slots']=[r['slot_id'] for r in gen]
    if a.out: a.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2)); return 0 if not errors else 2

if __name__=='__main__':
    sys.exit(main())
