#!/usr/bin/env python3
"""F05 v1.6: after stage E, choose the pre-registered minimal condition and build stage V manifest."""
import json
from pathlib import Path

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
AN = F / 'analysis' / 'f05_v16'
MAN = AN / 'manifests'
summary = json.loads((AN / 'ANALYSIS_SUMMARY.json').read_text())
E = summary.get('stage_E', {})
em = json.loads((MAN / 'E.json').read_text())
emap = {c['id']: c for c in em['conditions']}
pref = ['E_FLASH', 'E_OMP8', 'E_HF', 'E_TRITON', 'E_INDUCTOR', 'E_MIOPEN_FRESH',
        'E_OMP8_FLASH', 'E_CACHEGROUP', 'E_WORKERVARS']

def de(cid):
    try:
        return bool(E[cid]['cmpD']['d_exact'])
    except Exception:
        return False

sufficient = [c for c in pref if de(c)]
if not sufficient:
    print('NO SUFFICIENT SINGLE/COMBO CONDITION found; candidates by d_exact:',
          {c: de(c) for c in pref})
    raise SystemExit(3)
choice = sufficient[0]
src = emap[choice]
cond = {'id': 'V_MIN_holdout8', 'inner': 1,
        'env_profile': src.get('env_profile', 'probe_e1'),
        'groups': [{'name': 'holdout8', 'slots': summary.get('holdout8') or
                    json.loads((AN / 'PREREGISTRATION_V16_F05.json').read_text())['candidate_sets']['holdout8']}],
        'capture_margins': True,
        'notes': 'minimal condition chosen from stage E: %s (sufficient=%s)' % (choice, sufficient)}
if src.get('env_set'):
    cond['env_set'] = src['env_set']
if src.get('env_unset'):
    cond['env_unset'] = src['env_unset']
if src.get('deterministic'):
    cond['deterministic'] = True

man = {'schema': 'yue2-v16-f05-manifest/1', 'stage': 'V', 'conditions': [cond]}
(MAN / 'V.json').write_text(json.dumps(man, indent=1) + '\n')
decision = {'schema': 'yue2-v16-f05-validation-decision/1', 'choice': choice,
            'sufficient_conditions_d_exact': sufficient,
            'stage_E_d_exact': {c: de(c) for c in pref},
            'holdout8': cond['groups'][0]['slots']}
(AN / 'VALIDATION_DECISION.json').write_text(json.dumps(decision, indent=1) + '\n')
print('VALIDATION CHOICE', choice, 'sufficient', sufficient)
print('holdout8', cond['groups'][0]['slots'])
