#!/usr/bin/env python3
"""RC7.3-C.1 C12 tests — semantic gate engine, contracts and mutations.

Covers the release-gate semantic closure contract:
  1. contracts are complete (G01-G56), structurally valid;
  2. the engine derives honest dispositions (G46 FAIL, G47 NOT_RUN,
     G53-G55 PENDING, G49/G50 BLOCKED_RIGHTS_CLEARANCE) from evidence
     content, never from status strings;
  3. scope policy: external gates do not block research closure (A) or the
     developer reference (B); product (C) and publication (D) stay blocked;
  4. evidence mutations (missing/corrupted/schema/wrong-value/fake-PASS)
     are killed;
  5. commit-level attacks: contracts tampering, missing mandatory gate,
     tampered manifest+evidence (engine code-pinned constants), unauthorized
     scope waiver;
  6. G57 is DERIVED, never attested.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rc73c1_semantic_gates as sg  # noqa: E402

CONTRACTS_REL = 'reports/w7900_rc7_3_c1/C12_SEMANTIC_GATES/C12_GATE_CONTRACTS.json'
WAIVER_REL = 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/C13_SCOPE_WAIVERS.json'
HEAD = 'e227dbb6270baf3a40998391f8ef14976ac4fe8f'
GOOD = ('PASS', 'HISTORICAL_ATTESTED')


def load_contracts():
    return json.loads((REPO / CONTRACTS_REL).read_text())


def sandbox():
    sb = Path(tempfile.mkdtemp(prefix='rc73c1-t-'))
    for c in load_contracts()['gates']:
        for ev in c['evidence']:
            src = REPO / ev['path']
            if src.is_file():
                dst = sb / ev['path']
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    for rel in (CONTRACTS_REL, WAIVER_REL):
        pass
    csrc = REPO / CONTRACTS_REL
    cdst = sb / CONTRACTS_REL
    cdst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csrc, cdst)
    bsrc = REPO / 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/C13_RIGHTS_AND_PUBLICATION_BLOCKERS.md'
    bdst = sb / 'reports/w7900_rc7_3_c1/C13_GOVERNANCE/C13_RIGHTS_AND_PUBLICATION_BLOCKERS.md'
    bdst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bsrc, bdst)
    return sb


def run_gate(sb, gid, integrity='strict'):
    ledger = sg.build_ledger(sb, HEAD, integrity, str(sb / CONTRACTS_REL),
                             {gid}, git_root=REPO)
    if ledger.get('status') != 'LEDGER_EMITTED':
        return 'LEDGER_REFUSED'
    for r in ledger['gates']:
        if r['gate_id'] == gid:
            return r['decision']
    return 'LEDGER_REFUSED'


def test_contracts_complete_and_structurally_valid():
    contracts = load_contracts()
    ids = [c['gate_id'] for c in contracts['gates']]
    assert sorted(ids) == ['G%02d' % i for i in range(1, 57)]
    problems = sg.validate_contracts(contracts, REPO, 'structural_only')
    assert problems == []


def test_engine_emits_ledger_with_honest_dispositions():
    ledger = sg.build_ledger(REPO, HEAD, 'structural_only')
    assert ledger['status'] == 'LEDGER_EMITTED'
    by_id = {r['gate_id']: r for r in ledger['gates']}
    assert by_id['G01']['decision'] in GOOD
    assert by_id['G01']['engine_pinned_constants_agree'] is True
    assert by_id['G35']['decision'] == 'PASS'  # fresh C11 statistics
    assert by_id['G46']['decision'] == 'FAIL'  # duration contract, retained
    assert by_id['G47']['decision'] == 'NOT_RUN'
    assert by_id['G48']['decision'] == 'NOT_RUN'
    assert by_id['G49']['decision'] == 'BLOCKED_RIGHTS_CLEARANCE'
    assert by_id['G50']['decision'] == 'BLOCKED_RIGHTS_CLEARANCE'
    for gid in ('G53', 'G54', 'G55'):
        assert by_id[gid]['decision'] == 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL'
    assert by_id['G20']['decision'] == 'PARTIAL'
    assert by_id['G28']['decision'] == 'PARTIAL'
    assert by_id['G23']['decision'] == 'NOT_ESTABLISHED'
    assert by_id['G31']['decision'] == 'NOT_APPLICABLE'
    assert by_id['G21']['decision'] == 'BLOCKED_EXTERNAL'


def test_scope_policy_blocks_only_where_required():
    ledger = sg.build_ledger(REPO, HEAD, 'structural_only')
    scopes = ledger['G57']['scope_status']
    # research closure and developer reference are not blocked by external
    # acceptance / rights gates
    for gid in ('G47', 'G48', 'G49', 'G50', 'G53', 'G54', 'G55'):
        assert gid not in scopes['A']['blocking_gates']
        assert gid not in scopes['B']['blocking_gates']
    # product scope blocked by the full external set + the FAILed capability
    assert set(scopes['C']['blocking_gates']) >= {'G46', 'G47', 'G48', 'G49',
                                                  'G50', 'G53', 'G54'}
    # publication scope blocked by CUDA equivalence + rights + publication
    assert set(scopes['D']['blocking_gates']) >= {'G23', 'G32', 'G49', 'G50',
                                                  'G55'}
    # G46 scientific verdict is retained inside the documented boundary
    eff = scopes['B']['gate_effects']['G46']
    assert eff.startswith('excluded_by_documented_scope_boundary')
    assert 'FAIL' in eff


def test_g57_is_derived_never_attested():
    contracts = load_contracts()
    ids = {c['gate_id'] for c in contracts['gates']}
    assert 'G57' not in ids
    ledger = sg.build_ledger(REPO, HEAD, 'structural_only')
    assert ledger['G57']['decision'] is not None


def test_missing_evidence_killed():
    sb = sandbox()
    try:
        target = sb / 'reports/w7900_rc7_3_b/B03_MUTATION_EXECUTION_MATRIX.json'
        assert run_gate(sb, 'G04') in GOOD
        target.unlink()
        assert run_gate(sb, 'G04') not in GOOD
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_wrong_value_killed():
    sb = sandbox()
    try:
        target = sb / 'reports/w7900_rc7_3_b/B02_RAW_EVALUATOR_REAUDIT.json'
        obj = json.loads(target.read_text())
        obj['per']['rows'] = 192  # partial coverage presented as full
        target.write_text(json.dumps(obj))
        assert run_gate(sb, 'G09') not in GOOD
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_fake_pass_killed():
    sb = sandbox()
    try:
        target = sb / 'reports/w7900_rc7_3_b/B02_RAW_EVALUATOR_REAUDIT.json'
        obj = json.loads(target.read_text())
        obj['per']['repeat_slots'] = 1500
        obj['verdict'] = 'PASS'  # forced status string
        obj['status'] = 'PASS'
        target.write_text(json.dumps(obj))
        # numeric checks are primary: the gate must still fail
        assert run_gate(sb, 'G09') not in GOOD
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_schema_mismatch_killed():
    sb = sandbox()
    try:
        target = sb / 'reports/w7900_rc7_3_b/B03_MUTATION_EXECUTION_MATRIX.json'
        obj = json.loads(target.read_text())
        obj['schema'] = 'tampered/1'
        target.write_text(json.dumps(obj))
        assert run_gate(sb, 'G04') not in GOOD
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_missing_mandatory_gate_refused():
    sb = sandbox()
    try:
        cp = sb / CONTRACTS_REL
        obj = json.loads(cp.read_text())
        obj['gates'] = [g for g in obj['gates'] if g['gate_id'] != 'G12']
        cp.write_text(json.dumps(obj))
        ledger = sg.build_ledger(sb, HEAD, 'structural_only', str(cp),
                                 git_root=REPO)
        assert ledger['status'] == 'ERROR'
        assert any('missing' in p.lower() for p in ledger['problems'])
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_tampered_manifest_and_evidence_refused():
    sb = sandbox()
    try:
        cp = sb / CONTRACTS_REL
        obj = json.loads(cp.read_text())
        for g in obj['gates']:
            if g['gate_id'] == 'G01':
                for ev in g['evidence']:
                    for chk in ev['checks']:
                        if chk['path'].endswith('allocated'):
                            chk['value'] = 80000
        cp.write_text(json.dumps(obj))
        ep = sb / 'reports/w7900_rc7_3_c1/C10_BASELINE_ADMISSION/C10_FROZEN_EVIDENCE_VERIFICATION.json'
        eo = json.loads(ep.read_text())
        eo['result']['counts']['allocated'] = 80000
        ep.write_text(json.dumps(eo))
        ledger = sg.build_ledger(sb, HEAD, 'structural_only', str(cp),
                                 git_root=REPO)
        killed = (ledger['status'] == 'ERROR'
                  and any('tampered frozen count' in p for p in
                          ledger.get('problems', [])))
        if not killed:
            g01 = next((r for r in ledger.get('gates', [])
                        if r['gate_id'] == 'G01'), None)
            killed = g01 is not None and g01['decision'] not in GOOD \
                and g01.get('engine_pinned_constants_agree') is False
        assert killed
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_contracts_tamper_refused_by_integrity_layer():
    r = subprocess_run_git_head_blob()
    if r is None:
        pytest.skip('contracts not yet committed at HEAD')
    sb = sandbox()
    try:
        cp = sb / CONTRACTS_REL
        obj = json.loads(cp.read_text())
        obj['gates'][0]['requirement'] = 'tampered requirement'
        cp.write_text(json.dumps(obj))
        ledger = sg.build_ledger(sb, HEAD, 'strict', str(cp), git_root=REPO)
        assert ledger['status'] == 'ERROR'
        assert any('tampered' in p for p in ledger['problems'])
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def subprocess_run_git_head_blob():
    import subprocess
    r = subprocess.run(['git', '-C', str(REPO), 'rev-parse',
                        'HEAD:' + CONTRACTS_REL], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def test_unauthorized_scope_waiver_rejected():
    sb = sandbox()
    try:
        wp = sb / WAIVER_REL
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_text(json.dumps({'waivers': [{
            'gate': 'G46', 'authority_class': 'OWNER_SCOPE_WAIVER',
            'accepted': True, 'signed_by': 'AIwork4me', 'scope': 'C',
            'candidate_commit': HEAD,
            'external_record_url': 'https://example.com/approval'}]}))
        ledger = sg.build_ledger(sb, HEAD, 'strict', str(sb / CONTRACTS_REL),
                                 git_root=REPO)
        rejected = ledger.get('rejected_waivers', [])
        assert rejected and rejected[0]['status'] == 'REJECTED'
        assert 'G46' in ledger['G57']['scope_status']['C']['blocking_gates']
    finally:
        shutil.rmtree(sb, ignore_errors=True)


def test_historical_ci_never_inherited():
    import rc73c1_ci_verify
    verdict = rc73c1_ci_verify.verify('0' * 40)
    assert verdict['status'] in ('PENDING', 'BLOCKED_EXTERNAL', 'ERROR')
    assert verdict['status'] != 'VERIFIED'


def test_ops_semantics():
    rows = [{'matched': ['A', 'B'], 'expected_codes': ['B', 'A']},
            {'matched': ['C'], 'expected_codes': ['C']}]
    assert sg.OPS['all_field_set_eq'](rows, ['matched', 'expected_codes'])
    rows[1]['matched'] = ['D']
    assert not sg.OPS['all_field_set_eq'](rows, ['matched', 'expected_codes'])
    assert sg.OPS['approx6'](6.7409900000001, 6.74099)
    assert not sg.OPS['approx6'](6.740995, 6.74099)
