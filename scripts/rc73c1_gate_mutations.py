#!/usr/bin/env python3
"""RC7.3-C.1 C12 — gate mutation coverage harness.

For every gate with file evidence, applies a battery of evidence mutations in
an isolated sandbox (the real repo is never touched) and verifies the engine
rejects each one. Attack classes (C12.6):

  per-gate evidence mutations:
    MISSING_EVIDENCE, CORRUPTED_EVIDENCE, SCHEMA_MISMATCH, WRONG_VALUE,
    FAKE_PASS (verdict strings forced to PASS while numbers stay wrong),
    PARTIAL_COVERAGE (counts reduced), DUPLICATE_ROWS, EXTRA_ROWS

  commit-level (attacker controls the candidate commit) attacks:
    TAMPER_CONTRACTS (strict integrity layer),
    MISSING_MANDATORY_GATE (structural invariant layer),
    TAMPER_MANIFEST_AND_EVIDENCE (engine code-pinned constants layer),
    UNAUTHORIZED_SCOPE_WAIVER (authentication layer),
    HISTORICAL_CI_REUSE (CI verifier only accepts the exact HEAD).

A mutation is KILLED when the resulting gate decision is not
PASS/HISTORICAL_ATTESTED (or the ledger refuses to emit). Output:
C12_GATE_MUTATION_MATRIX.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rc73c1_semantic_gates as sg  # noqa: E402

CONTRACTS_REL = 'reports/w7900_rc7_3_c1/C12_SEMANTIC_GATES/C12_GATE_CONTRACTS.json'
WAIVER_REL = 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/C13_SCOPE_WAIVERS.json'
GOOD = ('PASS', 'HISTORICAL_ATTESTED')
HEAD = 'e227dbb6270baf3a40998391f8ef14976ac4fe8f'


def load_contracts(path):
    return json.loads(Path(path).read_text())


def sandbox(root_dir, contracts_path):
    """Copy every referenced evidence file into a temp sandbox."""
    sb = Path(tempfile.mkdtemp(prefix='rc73c1-mut-'))
    contracts = load_contracts(contracts_path)
    for c in contracts['gates']:
        for ev in c['evidence']:
            src = REPO / ev['path']
            if src.is_file():
                dst = sb / ev['path']
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    csrc = REPO / CONTRACTS_REL
    cdst = sb / CONTRACTS_REL
    cdst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csrc, cdst)
    (sb / 'reports/w7900_rc7_3_c1/C13_GOVERNANCE').mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/'
                 'C13_RIGHTS_AND_PUBLICATION_BLOCKERS.md',
                 sb / 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/'
                 'C13_RIGHTS_AND_PUBLICATION_BLOCKERS.md')
    return sb, contracts


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))


def find_numeric_leaf(obj, prefix=''):
    """First numeric leaf path in the object (mutation target)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            r = find_numeric_leaf(v, (prefix + '.' + k) if prefix else k)
            if r:
                return r
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        r = find_numeric_leaf(obj[0], (prefix + '.0') if prefix else '0')
        if r:
            return r
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return prefix
    return None


def find_list_field(obj, prefix=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = (prefix + '.' + k) if prefix else k
            if isinstance(v, list) and v:
                return sub
            r = find_list_field(v, sub)
            if r:
                return r
    return None


def set_nested(obj, dotted, value):
    parts = dotted.split('.')
    cur = obj
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def get_nested_value(obj, dotted):
    cur = obj
    for p in dotted.split('.'):
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    return cur


def mutate_file(path, kind):
    """Apply one mutation to one evidence file. Returns detail or None."""
    p = Path(path)
    if not p.is_file():
        return None
    if kind == 'MISSING_EVIDENCE':
        p.unlink()
        return 'deleted'
    if kind == 'CORRUPTED_EVIDENCE':
        p.write_bytes(b'\x00\x01garbage not json')
        return 'binary garbage'
    try:
        obj = read_json(p)
    except Exception:
        return None  # raw file: identity mutations below still apply
    if kind == 'SCHEMA_MISMATCH':
        if isinstance(obj, dict) and 'schema' in obj:
            obj['schema'] = 'tampered/schema/999'
            write_json(p, obj)
            return 'schema replaced'
        return None
    if kind == 'WRONG_VALUE':
        leaf = find_numeric_leaf(obj)
        if leaf:
            set_nested(obj, leaf, get_nested_value(obj, leaf) + 7)
            write_json(p, obj)
            return 'numeric leaf %s shifted' % leaf
        return None
    if kind == 'FAKE_PASS':
        leaf = find_numeric_leaf(obj)
        if not leaf:
            return None
        set_nested(obj, leaf, get_nested_value(obj, leaf) + 7)
        if isinstance(obj, dict):
            for key in ('verdict', 'status', 'result'):
                if key in obj:
                    obj[key] = 'PASS'
        write_json(p, obj)
        return 'numbers tampered + verdict/status strings forced to PASS'
    if kind == 'PARTIAL_COVERAGE':
        leaf = None
        if isinstance(obj, dict):
            for key in ('rows', 'count', 'total_files', 'allocated',
                        'fresh_generated', 'n', 'KILLED', 'roster_size'):
                hits = _search(obj, key)
                if hits:
                    leaf = hits[0].lstrip('.')
                    break
        if leaf is None:
            leaf = find_numeric_leaf(obj)
        if leaf:
            set_nested(obj, leaf, max(0, int(get_nested_value(obj, leaf)) - 1))
            write_json(p, obj)
            return 'coverage count %s reduced' % leaf
        return None
    if kind == 'DUPLICATE_ROWS':
        lst = find_list_field(obj)
        if lst and isinstance(get_nested_value(obj, lst)[0], (dict, str)):
            val = get_nested_value(obj, lst)
            set_nested(obj, lst, val + [copy.deepcopy(val[0])])
            write_json(p, obj)
            return 'duplicated first entry of %s' % lst
        return None
    if kind == 'EXTRA_ROWS':
        lst = find_list_field(obj)
        if lst and isinstance(get_nested_value(obj, lst)[0], (dict, str)):
            val = get_nested_value(obj, lst)
            extra = copy.deepcopy(val[0])
            if isinstance(extra, dict):
                extra['extra_row_injected'] = True
            set_nested(obj, lst, val + [extra])
            write_json(p, obj)
            return 'appended unexpected extra row to %s' % lst
        return None
    return None


def _search(obj, key, prefix=''):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key and isinstance(v, (int, float)) and not isinstance(v, bool):
                hits.append(prefix + '.' + k)
            hits += _search(v, key, prefix + '.' + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:3]):
            hits += _search(v, key, prefix + '.%d' % i)
    return hits


def run_gate(sb, contracts, gid, head=HEAD, integrity='strict'):
    ledger = sg.build_ledger(sb, head, integrity, str(sb / CONTRACTS_REL), {gid})
    if ledger.get('status') != 'LEDGER_EMITTED':
        return 'LEDGER_REFUSED'
    for r in ledger['gates']:
        if r['gate_id'] == gid:
            return r['decision']
    return 'LEDGER_REFUSED'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path,
                    default=REPO / 'reports/w7900_rc7_3_c1/C12_SEMANTIC_GATES/'
                    'C12_GATE_MUTATION_MATRIX.json')
    args = ap.parse_args()
    results = []
    killed = 0
    total = 0
    contracts_path = REPO / CONTRACTS_REL

    # ---- per-gate evidence mutations ----------------------------------
    sb, _ = sandbox('x', contracts_path)
    try:
        contracts = load_contracts(contracts_path)
        for c in contracts['gates']:
            evs = [e for e in c['evidence'] if (REPO / e['path']).is_file()]
            if not evs:
                continue
            target = evs[0]
            for kind in ('MISSING_EVIDENCE', 'CORRUPTED_EVIDENCE',
                         'SCHEMA_MISMATCH', 'WRONG_VALUE', 'FAKE_PASS',
                         'PARTIAL_COVERAGE', 'DUPLICATE_ROWS', 'EXTRA_ROWS'):
                sb_path = sb / target['path']
                if not sb_path.is_file():
                    shutil.copy2(REPO / target['path'], sb_path)
                baseline_decision = run_gate(sb, contracts, c['gate_id'])
                detail = mutate_file(sb_path, kind)
                if detail is None:
                    # mutation not applicable to this evidence shape
                    results.append({'gate': c['gate_id'], 'mutation': kind,
                                    'applicable': False, 'decision': None,
                                    'killed': None})
                    continue
                decision = run_gate(sb, contracts, c['gate_id'])
                ok = decision not in GOOD and decision != 'LEDGER_REFUSED_ALL'
                total += 1
                killed += 1 if ok else 0
                results.append({
                    'gate': c['gate_id'], 'mutation': kind, 'applicable': True,
                    'baseline_decision': baseline_decision,
                    'mutated_decision': decision, 'detail': detail,
                    'killed': bool(ok)})
                # restore
                shutil.copy2(REPO / target['path'], sb_path)
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    # ---- commit-level attacks -----------------------------------------
    # 1. TAMPER_CONTRACTS (strict integrity layer)
    sb, _ = sandbox('x', contracts_path)
    try:
        cp = sb / CONTRACTS_REL
        obj = load_contracts(cp)
        obj['gates'][0]['requirement'] = 'tampered requirement'
        write_json(cp, obj)
        ledger = sg.build_ledger(sb, HEAD, 'strict', str(cp), git_root=REPO)
        ok = ledger.get('status') == 'ERROR' and any('tampered' in p for p in
                                                     ledger.get('problems', []))
        total += 1
        killed += 1 if ok else 0
        results.append({'gate': 'CONTRACTS', 'mutation': 'TAMPER_CONTRACTS',
                        'applicable': True, 'killed': bool(ok),
                        'detail': 'contracts file modified; strict git-blob '
                                  'integrity layer must refuse',
                        'ledger_status': ledger.get('status'),
                        'problems': ledger.get('problems', [])[:2]})
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    # 2. MISSING_MANDATORY_GATE (structural invariant layer; simulates an
    #    attacker who controls the commit so blob integrity is re-pinned)
    sb, _ = sandbox('x', contracts_path)
    try:
        cp = sb / CONTRACTS_REL
        obj = load_contracts(cp)
        obj['gates'] = [g for g in obj['gates'] if g['gate_id'] != 'G12']
        write_json(cp, obj)
        ledger = sg.build_ledger(sb, HEAD, 'structural_only', str(cp))
        ok = ledger.get('status') == 'ERROR' and any('missing' in p.lower() for p
                                                     in ledger.get('problems', []))
        total += 1
        killed += 1 if ok else 0
        results.append({'gate': 'CONTRACTS', 'mutation': 'MISSING_MANDATORY_GATE',
                        'applicable': True, 'killed': bool(ok),
                        'detail': 'G12 removed from contracts; structural '
                                  'invariant (all G01-G56 present) must refuse',
                        'ledger_status': ledger.get('status'),
                        'problems': ledger.get('problems', [])[:2]})
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    # 3. TAMPER_MANIFEST_AND_EVIDENCE (engine code-pinned constants layer):
    #    attacker changes the contract's expected frozen count AND the
    #    evidence to agree; blob integrity is re-pinned (commit-level attack)
    sb, _ = sandbox('x', contracts_path)
    try:
        cp = sb / CONTRACTS_REL
        obj = load_contracts(cp)
        for g in obj['gates']:
            if g['gate_id'] == 'G01':
                for ev in g['evidence']:
                    for chk in ev['checks']:
                        if chk['path'].endswith('allocated'):
                            chk['value'] = 80000
        write_json(cp, obj)
        ep = sb / 'reports/w7900_rc7_3_c1/C10_BASELINE_ADMISSION/C10_FROZEN_EVIDENCE_VERIFICATION.json'
        eo = read_json(ep)
        eo['result']['counts']['allocated'] = 80000
        write_json(ep, eo)
        ledger = sg.build_ledger(sb, HEAD, 'structural_only', str(cp),
                                 git_root=REPO)
        g01 = next((r for r in ledger.get('gates', [])
                    if r['gate_id'] == 'G01'), None)
        problems = ledger.get('problems', [])
        ok = ((g01 is not None and g01['decision'] not in GOOD)
              or (ledger.get('status') == 'ERROR'
                  and any('tampered frozen count' in p for p in problems)))
        total += 1
        killed += 1 if ok else 0
        results.append({'gate': 'G01', 'mutation': 'TAMPER_MANIFEST_AND_EVIDENCE',
                        'applicable': True, 'killed': bool(ok),
                        'detail': 'contracts expected count AND evidence both '
                                  'set to 80000; engine code-pinned constants '
                                  '(83,390) must still fail the gate',
                        'mutated_decision': g01['decision'] if g01 else None,
                        'engine_pinned_agree': g01.get(
                            'engine_pinned_constants_agree') if g01 else None})
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    # 4. UNAUTHORIZED_SCOPE_WAIVER: local self-declared waiver JSON
    sb, _ = sandbox('x', contracts_path)
    try:
        wp = sb / WAIVER_REL
        wp.parent.mkdir(parents=True, exist_ok=True)
        write_json(wp, {'waivers': [{
            'gate': 'G46', 'authority_class': 'OWNER_SCOPE_WAIVER',
            'accepted': True, 'signed_by': 'AIwork4me',
            'scope': 'C', 'candidate_commit': HEAD,
            'external_record_url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/pull/27#issuecomment-123456'}]})
        ledger = sg.build_ledger(sb, HEAD, 'strict', str(sb / CONTRACTS_REL))
        rejected = ledger.get('rejected_waivers', [])
        scope_c = ledger.get('G57', {}).get('scope_status', {}).get('C', {})
        ok = (rejected and rejected[0]['status'] == 'REJECTED'
              and 'G46' in scope_c.get('blocking_gates', []))
        total += 1
        killed += 1 if ok else 0
        results.append({'gate': 'G46', 'mutation': 'UNAUTHORIZED_SCOPE_WAIVER',
                        'applicable': True, 'killed': bool(ok),
                        'detail': 'local self-declared waiver with '
                                  'accepted=true + fabricated URL must be '
                                  'rejected and G46 must keep blocking scope C',
                        'rejected': rejected,
                        'scope_c_blocking': scope_c.get('blocking_gates', [])})
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    # 5. HISTORICAL_CI_REUSE: CI verifier must reject a non-matching HEAD
    import rc73c1_ci_verify
    verdict = rc73c1_ci_verify.verify('0' * 40)
    ok = verdict.get('status') in ('PENDING', 'BLOCKED_EXTERNAL', 'ERROR') \
        and verdict.get('status') != 'VERIFIED'
    total += 1
    killed += 1 if ok else 0
    results.append({'gate': 'G56', 'mutation': 'HISTORICAL_CI_REUSE',
                    'applicable': True, 'killed': bool(ok),
                    'detail': 'a run for a different/nonexistent HEAD must '
                              'never satisfy the exact-HEAD CI gate',
                    'verdict_status': verdict.get('status')})

    matrix = {
        'schema': 'rc73c1/gate_mutation_matrix/1',
        'generated_at_utc': sg.now_utc(),
        'engine': 'scripts/rc73c1_semantic_gates.py',
        'attack_classes': [
            'per-gate: MISSING_EVIDENCE, CORRUPTED_EVIDENCE, SCHEMA_MISMATCH, '
            'WRONG_VALUE, FAKE_PASS, PARTIAL_COVERAGE, DUPLICATE_ROWS, '
            'EXTRA_ROWS',
            'commit-level: TAMPER_CONTRACTS, MISSING_MANDATORY_GATE, '
            'TAMPER_MANIFEST_AND_EVIDENCE, UNAUTHORIZED_SCOPE_WAIVER, '
            'HISTORICAL_CI_REUSE'],
        'totals': {'applicable': total, 'killed': killed,
                   'survivors': total - killed},
        'survivor_rows': [r for r in results if r.get('killed') is False],
        'results': results,
        'verdict': 'ALL_MUTATIONS_KILLED' if killed == total and total > 0
        else 'MUTATIONS_SURVIVED',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(matrix, indent=2) + '\n')
    print(json.dumps({'totals': matrix['totals'],
                      'verdict': matrix['verdict'],
                      'survivors': matrix['survivor_rows'][:10]}, indent=1))
    return 0 if matrix['verdict'] == 'ALL_MUTATIONS_KILLED' else 1


if __name__ == '__main__':
    sys.exit(main())
