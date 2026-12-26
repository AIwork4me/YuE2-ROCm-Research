#!/usr/bin/env python3
"""CPU-only acceptance gate for the v1.4 delivery (never touches GPU)."""
from __future__ import annotations
import argparse, hashlib, json, pathlib, sys
D=pathlib.Path(__file__).resolve().parents[1]
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=pathlib.Path,default=D); ap.add_argument('--out',type=pathlib.Path,default=None)
    a=ap.parse_args(); root=a.root; failures=[]; warnings=[]
    manifest=root/'MANIFEST_SHA256.txt'
    if not manifest.is_file(): failures.append('missing MANIFEST_SHA256.txt')
    else:
        n=0
        for line in manifest.read_text().splitlines():
            if not line.strip(): continue
            want,rel=line.split('  ',1); p=root/rel
            if not p.is_file(): failures.append('manifest missing file '+rel); continue
            got=h(p); n+=1
            if got!=want: failures.append('manifest hash mismatch '+rel)
    genp=root/'generation_runs_B.jsonl'
    gen=[json.loads(x) for x in genp.read_text().splitlines() if x.strip()] if genp.is_file() else []
    if len({r.get('slot_id') for r in gen})!=len(gen): failures.append('duplicate generation slots')
    for r in gen:
        if r.get('campaign_id')!='YUE2-INT8-1.4-RX7900XTX-WSL2-B': failures.append('wrong campaign '+str(r.get('slot_id')))
        if r.get('runtime_fingerprint')!='308577162a9d281d79aed5fd9812a643ef24e61ec0d88d285ba3bfe5d0f9258a': failures.append('wrong runtime fingerprint '+str(r.get('slot_id')))
    required=['PREREGISTRATION_WSL2.json','SCOPE.md','campaign_mode.json','env_v14.sh','RUNTIME_FINGERPRINT.json','VRAM_24GB.md','ACCELERATION_AUDIT.md','NUMERICS.md','BLOG_ZH.md','BLOG_EN.md','BLOG_CLAIMS.md','AUTHOR_REVIEW.md','FINAL_REPORT_ZH.md','TECHNICAL_BRIEF_EN.md','EVIDENCE_INDEX.md','design/PROTOCOL_FREEZE.json','design/CAPACITY_POLICY_24GB.json','evidence/ENVIRONMENT_VERIFICATION.json','evidence/isa/INT8_ISA_VERIFICATION.json','evidence/performance/activation_numerics.json']
    for f in required:
        if not (root/f).is_file(): failures.append('missing required '+f)
    counts={}
    try: counts=json.loads((root/'SCORING_STATUS.json').read_text()).get('counts',{})
    except Exception: pass
    pending=[]
    if len(gen)<384: pending.append('generation to 384')
    if counts.get('asr_repeats',0)<1536: pending.append('ASR 1536')
    if counts.get('candidate_metric_values',0)<1920: pending.append('five-metric 1920')
    if counts.get('selected_prompts',0)<192: pending.append('selected 192')
    if counts.get('selected_metric_values',0)<960: pending.append('selected 192/960')
    if counts.get('q3o_values',0)<384: pending.append('Q3O placement')
    status={'schema':'yue2-v14-cpu-acceptance/1','generation_count':len(gen),'generation_target':384,
            'generation_coverage':'FULL' if len(gen)==384 else f'PARTIAL {len(gen)}/384',
            'manifest_files':n if manifest.is_file() else 0,'manifest_ok':not any('manifest' in x for x in failures),
            'failures':failures,'warnings':warnings,
            'pending':pending,
            'verdict':('PASS' if not failures and not pending else 'PASS_CORE_PARTIAL') if not failures else 'FAIL'}
    if a.out: a.out.write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2)); return 0 if not failures else 2
if __name__=='__main__': sys.exit(main())
