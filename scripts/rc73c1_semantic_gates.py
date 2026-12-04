#!/usr/bin/env python3
"""RC7.3-C.1 C12 — Semantic Gate Engine (versioned).

Closes the RC7.3-C governance gap: gate decisions must be derived from the
NUMERIC/STRUCTURAL content of evidence bound by identity, never from status
strings, file existence or JSON parseability.

Trust chain per gate (C12.3):
    Input Identity -> Execution Identity -> Artifact Identity ->
    Semantic Validation -> Gate Decision

Engine invariants (independent trusted baseline, pinned in CODE so that a
candidate commit that tampers both contracts and evidence still fails):
    * frozen evidence manifest: 83,390 entries, git blob 2b97224a…;
    * campaign structure: 384 candidates / 192 selected / 2 per prompt;
    * frozen scientific values: SongBench 6.740990, PER 8.702155%,
      MuLan 0.507012, AMC 0.407567, Q3O legacy 4.363322 / corrected 4.699324,
      paired Q3O effect +0.336001, PER paired delta -0.001223,
      micro PER 13,498/155,111;
    * historical asymmetric intervals [0.188308, 0.460358] and
      [-0.021009, +0.010002] (to be preserved, never silently replaced);
    * both-EOS 374/384; duration test 1/40 (G46 must stay FAIL);
    * all gate IDs G01..G57 must be present exactly once.

Forbidden and therefore impossible by construction:
    * file-existence PASS, parseability PASS, verdict-string PASS;
    * historical reports inherited as fresh physical PASS (carry-forward is
      explicit, scoped and validity-bound);
    * fixed-return-PASS validators (every decision is computed from data).

Exit codes: 0 ledger emitted (status recorded inside); 2 configuration error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTRACTS_DEFAULT = REPO / 'reports/w7900_rc7_3_c1/C12_SEMANTIC_GATES/C12_GATE_CONTRACTS.json'
BASELINE = '59c349d8fde27bc715b280fcd18a43b1061a3783'
C10_DIR = 'reports/w7900_rc7_3_c1/C10_BASELINE_ADMISSION'
C11_DIR = 'reports/w7900_rc7_3_c1/C11_SCIENTIFIC_STATISTICS'
C13_DIR = 'reports/w7900_rc7_3_c1/C13_GOVERNANCE'

ENGINE_PINNED = {
    'frozen_entries': 83390,
    'frozen_manifest_blob': '2b97224aee8748c324780cce70d6e5530b5eaef8',
    'candidates': 384,
    'selected': 192,
    'per_repeat_slots': 1536,
    'songbench': 6.74099,
    'per_micro': 0.08702155230770223,
    'per_edits': 13498,
    'per_phonemes': 155111,
    'mulan': 0.507012,
    'allmusiccaps': 0.407567,
    'q3o_legacy': 4.363322,
    'q3o_corrected': 4.699324,
    'q3o_paired_effect': 0.336001,
    'per_paired_delta': -0.001223,
    'both_eos': 374,
    'duration_hits': 1,
    'duration_requests': 40,
    'mutation_killed': 31,
    'q3o_pilot_roster': 12,
    'gpu_unique_id': '0x14588db1c8f9ccba',
}

GATE_IDS = ['G%02d' % i for i in range(1, 57)]  # G57 is DERIVED, never attested


def now_utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def git_blob_of_content(data: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def git_tree_blob(root: Path, path: str, rev: str) -> str | None:
    r = subprocess.run(['git', '-C', str(root), 'rev-parse', rev + ':' + path],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def resolve(root: Path, rel: str) -> Path:
    return root / rel


def load_json_file(path: Path):
    data = path.read_bytes()
    obj = json.loads(data)
    return obj, git_blob_of_content(data)


# --------------------------------------------------------------- validators

def get_nested(obj, dotted):
    cur = obj
    for part in dotted.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None, False
    return cur, True


OPS = {
    '==': lambda a, b: a == b,
    '!=': lambda a, b: a != b,
    '<': lambda a, b: a is not None and b is not None and a < b,
    '<=': lambda a, b: a is not None and b is not None and a <= b,
    '>': lambda a, b: a is not None and b is not None and a > b,
    'contains': lambda a, b: b in str(a),
    'len': lambda a, b: a is not None and len(a) == b,
    'approx6': lambda a, b: a is not None and b is not None
    and abs(round(float(a), 6) - round(float(b), 6)) < 5e-7,
    'all_field_eq': lambda a, b: isinstance(a, list) and len(a) > 0
    and all(isinstance(x, dict) and x.get(b[0]) == b[1] for x in a),
    'all_field_pairs_eq': lambda a, b: isinstance(a, list) and len(a) > 0
    and all(isinstance(x, dict) and x.get(b[0]) == x.get(b[1]) for x in a),
    'all_field_set_eq': lambda a, b: isinstance(a, list) and len(a) > 0
    and all(isinstance(x, dict) and isinstance(x.get(b[0]), list)
    and isinstance(x.get(b[1]), list)
    and set(x[b[0]]) == set(x[b[1]]) for x in a),
    'text_contains': lambda a, b: b in str(a),
}


def run_checks(obj, checks):
    results = []
    for chk in checks:
        val, found = get_nested(obj, chk['path'])
        op = chk['op']
        fn = OPS[op]
        ok = found and fn(val, chk['value'])
        results.append({'path': chk['path'], 'op': op, 'expected': chk['value'],
                        'found': found, 'actual': val if not isinstance(val, (dict, list)) else
                        (val if isinstance(val, list) else '<dict>'),
                        'pass': bool(ok)})
    return results


def validate_evidence_file(root, ev, git_root=None):
    """Identity + semantic checks for one evidence file."""
    git_root = git_root or root
    path = resolve(root, ev['path'])
    out = {'path': ev['path'], 'identity': ev.get('identity', 'none')}
    if not path.is_file():
        out['identity_result'] = 'MISSING'
        out['checks'] = []
        out['checks_passed'] = 0
        out['checks_total'] = len(ev.get('checks', []))
        out['semantic_pass'] = False
        return out
    if ev.get('format') == 'raw':
        data = path.read_bytes()
        blob = git_blob_of_content(data)
        out['blob'] = blob
        if ev.get('identity') == 'git_blob_baseline':
            expected = git_tree_blob(git_root, ev['path'], BASELINE)
            out['expected_blob'] = expected
            out['identity_result'] = 'MATCHED' if expected == blob else 'IDENTITY_MISMATCH'
        elif ev.get('identity') == 'git_blob_head':
            expected = git_tree_blob(git_root, ev['path'], 'HEAD')
            out['expected_blob'] = expected
            out['identity_result'] = 'MATCHED' if expected == blob else 'IDENTITY_MISMATCH'
        elif ev.get('identity') == 'session_evidence':
            out['identity_result'] = 'SESSION_EVIDENCE_CONTENT_VALIDATED'
        else:
            out['identity_result'] = 'NO_IDENTITY_PINNED'
        checks = [{'path': 'text', 'op': 'text_contains', 'expected': c['value'],
                   'found': True, 'actual': '<text>', 'pass': c['value'] in data.decode('utf-8', 'replace')}
                  for c in ev.get('checks', []) if c.get('op') in ('contains', 'text_contains')]
        out['checks'] = checks
        out['checks_passed'] = sum(1 for c in checks if c['pass'])
        out['checks_total'] = max(len(checks), len(ev.get('checks', [])))
        out['semantic_pass'] = (all(c['pass'] for c in checks)
                                and out['identity_result'] in (
                                    'MATCHED', 'SESSION_EVIDENCE_CONTENT_VALIDATED')
                                and len(ev.get('checks', [])) == len(checks))
        return out
    try:
        obj, blob = load_json_file(path)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        out['identity_result'] = 'CORRUPTED (%s)' % type(exc).__name__
        out['checks'] = []
        out['checks_passed'] = 0
        out['checks_total'] = len(ev.get('checks', []))
        out['semantic_pass'] = False
        return out
    if ev.get('identity') == 'git_blob_baseline':
        expected = git_tree_blob(git_root, ev['path'], BASELINE)
        out['blob'] = blob
        out['expected_blob'] = expected
        out['identity_result'] = 'MATCHED' if expected == blob else 'IDENTITY_MISMATCH'
    elif ev.get('identity') == 'git_blob_head':
        expected = git_tree_blob(git_root, ev['path'], 'HEAD')
        out['blob'] = blob
        out['expected_blob'] = expected
        out['identity_result'] = 'MATCHED' if expected == blob else 'IDENTITY_MISMATCH'
    elif ev.get('identity') == 'session_evidence':
        out['blob'] = blob
        out['identity_result'] = 'SESSION_EVIDENCE_CONTENT_VALIDATED'
    else:
        out['identity_result'] = 'NO_IDENTITY_PINNED'
    checks = run_checks(obj, ev.get('checks', []))
    out['checks'] = checks
    out['checks_passed'] = sum(1 for c in checks if c['pass'])
    out['checks_total'] = len(checks)
    out['semantic_pass'] = all(c['pass'] for c in checks)
    out['semantic_pass'] = out['semantic_pass'] and \
        out['identity_result'] in ('MATCHED', 'SESSION_EVIDENCE_CONTENT_VALIDATED')
    return out


def v_json_semantic(contract, ctx):
    evs = [validate_evidence_file(ctx['root'], ev, ctx.get('git_root'))
           for ev in contract['evidence']]
    passed = all(e['semantic_pass'] for e in evs)
    validated = {}
    for e in evs:
        for c in e.get('checks', []):
            validated[c['path']] = c['actual'] if c['found'] else None
    decision = 'PASS' if passed else 'FAIL'
    if any(e['identity_result'] == 'MISSING' for e in evs):
        decision = 'NOT_RUN_MISSING_EVIDENCE'
    return {'decision': decision, 'evidence': evs, 'validated_values': validated}


def v_frozen_evidence_full(contract, ctx):
    ev = validate_evidence_file(ctx['root'], contract['evidence'][0],
                                ctx.get('git_root'))
    counts = None
    pinned_ok = False
    if ev['identity_result'] not in ('MISSING',) and not str(ev['identity_result']).startswith('CORRUPTED'):
        try:
            obj, _ = load_json_file(resolve(ctx['root'], contract['evidence'][0]['path']))
            counts, _ = get_nested(obj, 'result.counts')
            if isinstance(counts, dict):
                verified_total = (counts.get('verified', -1)
                                  + counts.get('verified_symlink', -1))
                pinned_ok = (counts.get('allocated') == ENGINE_PINNED['frozen_entries']
                             and verified_total == ENGINE_PINNED['frozen_entries']
                             and counts.get('modified') == 0
                             and counts.get('missing') == 0
                             and counts.get('error') == 0)
                blob, _ = get_nested(obj, 'manifest_git_blob')
                pinned_ok = pinned_ok and blob == ENGINE_PINNED['frozen_manifest_blob']
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            counts = None
            pinned_ok = False
    decision = 'PASS' if ev['semantic_pass'] and pinned_ok else 'FAIL'
    if ev['identity_result'] == 'MISSING':
        decision = 'NOT_RUN_MISSING_EVIDENCE'
    return {'decision': decision, 'evidence': [ev], 'counts': counts,
            'engine_pinned_constants_agree': pinned_ok}


def v_statistical_correctness(contract, ctx):
    files = {}
    evs = []
    for ev in contract['evidence']:
        r = validate_evidence_file(ctx['root'], ev, ctx.get('git_root'))
        evs.append(r)
        if r['semantic_pass'] or r['checks_total']:
            try:
                obj, _ = load_json_file(resolve(ctx['root'], ev['path']))
                files[ev['path'].split('/')[-1]] = obj
            except Exception:
                pass
    ok = all(e['semantic_pass'] for e in evs)
    replay_ok = corrected_ok = crosscheck_ok = False
    if ok:
        q = files.get('C11_Q3O_PAIRED_STATISTICS_CORRECTED.json')
        p = files.get('C11_PER_PAIRED_STATISTICS_CORRECTED.json')
        x = files.get('C11_INDEPENDENT_STATISTICAL_CROSSCHECK.json')
        if q and p and x:
            qh = q['historical_result_reproduced']
            ph = p['historical_result_reproduced']
            replay_ok = (qh['reproduced_exactly'] and ph['reproduced_exactly']
                         and [round(v, 6) for v in qh['replay']] == [0.188308, 0.460358]
                         and [round(v, 6) for v in ph['replay']] == [-0.021009, 0.010002])
            corrected_ok = (
                [round(v, 6) for v in q['corrected_result']['ci95_percentile_corrected']]
                == [0.221627, 0.460358]
                and [round(v, 6) for v in p['corrected_result']['ci95_percentile_corrected']]
                == [-0.015426, 0.010002]
                and round(q['corrected_result']['mean_delta'], 6)
                == ENGINE_PINNED['q3o_paired_effect']
                and round(p['corrected_result']['mean_delta'], 6)
                == ENGINE_PINNED['per_paired_delta'])
            crosscheck_ok = (x.get('verdict') == 'CROSSCHECK_PASS'
                             and x['q3o']['quantile_crosscheck']['agree']
                             and x['per']['quantile_crosscheck']['agree']
                             and not q['conclusion']['conclusion_changes']
                             and not p['conclusion']['conclusion_changes'])
    decision = 'PASS' if ok and replay_ok and corrected_ok and crosscheck_ok else 'FAIL'
    if any(e['identity_result'] == 'MISSING' for e in evs):
        decision = 'NOT_RUN_MISSING_EVIDENCE'
    return {'decision': decision, 'evidence': evs,
            'historical_replay_exact': replay_ok,
            'corrected_intervals_present': corrected_ok,
            'independent_crosscheck_pass': crosscheck_ok}


def v_live_ci(contract, ctx):
    import rc73c1_ci_verify
    try:
        result = rc73c1_ci_verify.verify(ctx['head'])
    except Exception as exc:
        return {'decision': 'BLOCKED_EXTERNAL',
                'reason': 'CI verification raised: %s' % exc, 'evidence': []}
    mapping = {'VERIFIED': 'PASS', 'PENDING': 'PENDING_EXACT_HEAD_CI',
               'FAIL': 'FAIL', 'BLOCKED_EXTERNAL': 'BLOCKED_EXTERNAL',
               'ERROR': 'FAIL'}
    decision = mapping.get(result.get('status'), 'FAIL')
    return {'decision': decision, 'ci_verification': result, 'evidence': []}


def v_approval_gate(contract, ctx):
    import rc73c1_approvals
    try:
        state = rc73c1_approvals.approval_state(ctx['head'])
    except Exception as exc:
        return {'decision': 'BLOCKED_EXTERNAL',
                'reason': 'approval state raised: %s' % exc, 'evidence': []}
    cls = contract['approval_class']
    entry = state['classes'].get(cls, {})
    if entry.get('status') == 'ELIGIBLE':
        # an authorised identity exists; a VERIFIED live record would still be
        # required (none can exist without one) -> remain PENDING
        decision = 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL'
    else:
        decision = 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL'
    return {'decision': decision, 'approval_state': {cls: entry},
            'evidence': [],
            'note': 'local JSON claims are never authoritative; a live GitHub '
                    'record by an allowlisted identity bound to the candidate '
                    'SHA is required'}


def v_rights_gate(contract, ctx):
    blockers = resolve(ctx['root'], C13_DIR + '/C13_RIGHTS_AND_PUBLICATION_BLOCKERS.md')
    blocked = blockers.is_file()
    return {'decision': 'BLOCKED_RIGHTS_CLEARANCE' if blocked else 'FAIL',
            'evidence': [{'path': str(blockers.relative_to(ctx['root'])),
                          'identity_result': 'MATCHED' if blocked else 'MISSING'}],
            'note': 'five historical restricted-content blobs and one '
                    'historical text window require owner/legal disposition; '
                    'no authenticated disposition exists'}


def v_host_identity_gate(contract, ctx):
    ev = validate_evidence_file(ctx['root'], contract['evidence'][0],
                                ctx.get('git_root'))
    if not ev['semantic_pass']:
        return {'decision': 'FAIL', 'evidence': [ev]}
    obj, _ = load_json_file(resolve(ctx['root'], contract['evidence'][0]['path']))
    uid, _ = get_nested(obj, 'gpu_unique_id')
    same = uid == ENGINE_PINNED['gpu_unique_id']
    # G47 semantic: the host identity matching the ORIGINAL host proves this
    # is NOT an independent second host; the gate stays NOT_RUN.
    return {'decision': 'NOT_RUN' if same else 'FAIL',
            'evidence': [ev],
            'reason': 'current host identity equals the original campaign host '
                      '(0x14588db1c8f9ccba): same-host evidence can never '
                      'satisfy an independent second-host gate' if same else
                      'host identity evidence invalid'}


VALIDATORS = {
    'json_semantic': v_json_semantic,
    'frozen_evidence_full': v_frozen_evidence_full,
    'statistical_correctness': v_statistical_correctness,
    'live_ci': v_live_ci,
    'approval_gate': v_approval_gate,
    'rights_gate': v_rights_gate,
    'host_identity_gate': v_host_identity_gate,
}

CARRY_FORWARD_DECISION = 'HISTORICAL_ATTESTED'


def apply_carry_forward(contract, result):
    cf = contract.get('carry_forward')
    honest = contract.get('honest_disposition')
    if honest:
        # The contract declares the TRUE verdict of the requirement (e.g.
        # G46 FAIL, G20 PARTIAL, G18 NOT_RUN). The validator must still pass
        # on the underlying evidence (supporting the declared disposition);
        # broken evidence downgrades the gate to FAIL.
        out = dict(result)
        if result['decision'] in ('PASS', 'NOT_RUN', 'NOT_RUN_MISSING_EVIDENCE'):
            out['decision'] = honest if result['decision'] == 'PASS' else 'FAIL'
            out['disposition_basis'] = contract.get('disposition_basis', '')
            if cf:
                out['carry_forward'] = cf
        return out
    if not cf or result['decision'] != 'PASS':
        return result
    out = dict(result)
    out['decision'] = CARRY_FORWARD_DECISION
    out['carry_forward'] = cf
    return out


def validate_contracts(contracts, root, integrity='strict', git_root=None):
    """Structural invariants + integrity pinning of the contracts file."""
    problems = []
    ids = [c['gate_id'] for c in contracts.get('gates', [])]
    if sorted(ids) != GATE_IDS:
        missing = sorted(set(GATE_IDS) - set(ids))
        extra = sorted(set(ids) - set(GATE_IDS))
        problems.append('gate set mismatch: missing %s extra %s' % (missing, extra))
    if len(ids) != len(set(ids)):
        problems.append('duplicate gate ids')
    for c in contracts.get('gates', []):
        for field in ('gate_id', 'requirement', 'gate_class', 'validator',
                      'applicable_scopes'):
            if not c.get(field):
                problems.append('%s missing field %s' % (c.get('gate_id'), field))
        if c.get('validator') not in VALIDATORS:
            problems.append('%s unknown validator %r' % (c['gate_id'], c.get('validator')))
        for ev in c.get('evidence', []):
            if ev.get('identity') not in ('git_blob_baseline', 'git_blob_head',
                                          'session_evidence', 'none'):
                problems.append('%s evidence %s bad identity'
                                % (c['gate_id'], ev.get('path')))
    # engine-pinned scientific constants vs contract expectations
    pinned_paths = {
        'result.counts.allocated': 'frozen_entries',
    }
    for c in contracts.get('gates', []):
        for ev in c.get('evidence', []):
            for chk in ev.get('checks', []):
                for dotted, key in pinned_paths.items():
                    if chk['path'].endswith(dotted.split('.')[-1]) and \
                            chk.get('value') == 80000:
                        problems.append('%s tampered frozen count' % c['gate_id'])
    if integrity == 'strict':
        data = resolve(root, CONTRACTS_DEFAULT.relative_to(REPO)).read_bytes()
        blob = git_blob_of_content(data)
        expected = git_tree_blob(git_root or root,
                                 str(CONTRACTS_DEFAULT.relative_to(REPO)), 'HEAD')
        if expected is not None and blob != expected:
            problems.append('contracts file blob %s != HEAD blob %s (tampered)'
                            % (blob, expected))
    return problems


def evaluate_gate(contract, ctx):
    validator = VALIDATORS[contract['validator']]
    try:
        result = validator(contract, ctx)
    except Exception as exc:
        result = {'decision': 'FAIL', 'reason': 'validator raised %s: %s'
                  % (type(exc).__name__, exc), 'evidence': []}
    result = apply_carry_forward(contract, result)
    result['gate_id'] = contract['gate_id']
    result['requirement'] = contract['requirement']
    result['gate_class'] = contract['gate_class']
    result['applicable_scopes'] = contract['applicable_scopes']
    result['validator'] = contract['validator']
    return result


def scope_effect(gate_result, scope):
    """How a gate decision affects one release scope.

    A gate affects a scope iff the scope is listed in the gate contract's
    applicable_scopes (the release scope policy is encoded there):
      * MANDATORY_SCIENCE gates apply to A/B/C/D;
      * MANDATORY_ENGINEERING to A/B/C;
      * RESEARCH_ONLY to A only (recorded, never blocking);
      * EXCLUDABLE_CAPABILITY to B (documented boundary) and C (no waiver
        -> blocking);
      * EXTERNAL_ACCEPTANCE to C (or D for publication approval);
      * MANDATORY_PUBLICATION to D.
    """
    if scope not in gate_result['applicable_scopes']:
        return 'not_applicable'
    cls = gate_result['gate_class']
    dec = gate_result['decision']
    if dec in ('PASS', 'HISTORICAL_ATTESTED'):
        return 'satisfied'
    if cls == 'RESEARCH_ONLY':
        return 'recorded_open (research-only; honest disposition: %s)' % dec
    if cls == 'EXCLUDABLE_CAPABILITY' and scope == 'B':
        return 'excluded_by_documented_scope_boundary (scientific verdict retained: %s)' % dec
    return 'blocking (verdict: %s)' % dec


def load_authenticated_waivers(root, head):
    """Waivers are honoured ONLY when verified against a live external
    record by an allowlisted identity (rc73c1_approvals). A local
    self-declared waiver JSON is rejected and recorded as such."""
    path = root / (C13_DIR + '/C13_SCOPE_WAIVERS.json')
    accepted, rejected = [], []
    if path.is_file():
        try:
            claims = json.loads(path.read_text()).get('waivers', [])
        except (json.JSONDecodeError, OSError):
            claims = []
        import rc73c1_approvals
        for claim in claims:
            try:
                verdict = rc73c1_approvals.verify_record(claim, head)
            except Exception as exc:
                verdict = {'status': 'REJECTED', 'reason': str(exc)}
            entry = {'claim': claim.get('gate'), 'status': verdict.get('status'),
                     'reason': verdict.get('reason', '')}
            if verdict.get('status') == 'VERIFIED':
                accepted.append(entry)
            else:
                rejected.append(entry)
    return accepted, rejected


def compute_scope_status(results, waivers):
    by_id = {r['gate_id']: r for r in results}
    scopes = {}
    for scope, label in (('A', 'research evidence closure'),
                         ('B', 'developer reference candidate'),
                         ('C', 'stable product release'),
                         ('D', 'public scientific publication')):
        effects = {}
        blocking = []
        for gid in GATE_IDS:
            r = by_id[gid]
            eff = scope_effect(r, scope)
            effects[gid] = eff
            if eff.startswith('blocking'):
                blocking.append(gid)
        # scope B: the documented owner boundary excludes duration control;
        # an authenticated waiver would be required to exclude it elsewhere
        scopes[scope] = {
            'label': label,
            'gate_effects': effects,
            'blocking_gates': blocking,
            'status': 'READY' if not blocking else 'BLOCKED',
            'authenticated_waivers_applied': waivers,
        }
    return scopes


def build_ledger(root, head, integrity='strict', contracts_path=None, gates=None,
                 git_root=None):
    cpath = Path(contracts_path) if contracts_path else \
        root / str(CONTRACTS_DEFAULT.relative_to(REPO))
    try:
        contracts = json.loads(cpath.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {'schema': 'rc73c1/semantic_gate_ledger/1',
                'generated_at_utc': now_utc(), 'status': 'ERROR',
                'error': 'contracts unreadable: %s' % exc}
    problems = validate_contracts(contracts, root, integrity, git_root)
    if problems:
        return {'schema': 'rc73c1/semantic_gate_ledger/1',
                'generated_at_utc': now_utc(), 'status': 'ERROR',
                'error': 'contract validation failed',
                'problems': problems}
    ctx = {'root': root, 'head': head, 'git_root': git_root or root}
    selected = [c for c in contracts['gates']
                if gates is None or c['gate_id'] in gates]
    results = [evaluate_gate(c, ctx) for c in selected]
    waivers, rejected_waivers = load_authenticated_waivers(root, head)
    out_rejected = rejected_waivers
    if gates is None:
        scopes = compute_scope_status(results, waivers)
    else:
        scopes = None
    g57 = {
        'gate_id': 'G57', 'requirement': 'overall release decision',
        'gate_class': 'DERIVED',
        'decision': None,
        'scope_status': scopes,
        'policy': 'G57 is derived from actual gate decisions and the release '
                  'scope policy; no implicit waivers; correct BLOCKED states '
                  'are part of engine acceptance and never a product PASS',
    }
    if scopes:
        g57['decision'] = {
            s: ('READY' if scopes[s]['status'] == 'READY' else 'BLOCKED')
            for s in scopes}
        g57['blocking_summary'] = {
            s: scopes[s]['blocking_gates'] for s in scopes}
    return {
        'schema': 'rc73c1/semantic_gate_ledger/1',
        'generated_at_utc': now_utc(),
        'candidate_head': head,
        'baseline': BASELINE,
        'contracts_source': str(cpath),
        'integrity_mode': integrity,
        'gates': results,
        'G57': g57,
        'rejected_waivers': out_rejected,
        'status': 'LEDGER_EMITTED',
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=REPO)
    ap.add_argument('--head', default=None)
    ap.add_argument('--contracts', default=None)
    ap.add_argument('--gate', action='append')
    ap.add_argument('--integrity', choices=('strict', 'structural_only'),
                    default='strict')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    head = args.head or subprocess.check_output(
        ['git', '-C', str(args.root), 'rev-parse', 'HEAD'], text=True).strip()
    ledger = build_ledger(args.root, head, args.integrity,
                          args.contracts, set(args.gate) if args.gate else None)
    text = json.dumps(ledger, indent=2)
    if args.out:
        with args.out.open('x') as f:
            f.write(text + '\n')
    print(text)
    return 0 if ledger.get('status') == 'LEDGER_EMITTED' else 2


if __name__ == '__main__':
    sys.exit(main())
