#!/usr/bin/env python3
"""RC7.3-C.1 C12 — builds C12_GATE_CONTRACTS.json (versioned gate contracts).

One contract per gate G01–G57. Every contract pins:
  gate_id, requirement, gate_class, applicable_scopes, validator,
  evidence[] (path + identity + NUMERIC/STRUCTURAL checks), execution level,
  acceptance predicate, failure condition, dependency gates, approval
  authority, carry-forward rules (for historical attestation).

Contracts are DATA: the engine (scripts/rc73c1_semantic_gates.py) validates
them structurally, integrity-pins them to the candidate git tree and
cross-checks engine-pinned scientific constants, so tampering the contracts
file, the evidence, or both, cannot fabricate a PASS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'reports/w7900_rc7_3_c1/C12_SEMANTIC_GATES/C12_GATE_CONTRACTS.json'

RB = 'reports/w7900_rc7_3_b/'
R2 = 'reports/w7900_rc7_2/'
C10 = 'reports/w7900_rc7_3_c1/C10_BASELINE_ADMISSION/'
C11 = 'reports/w7900_rc7_3_c1/C11_SCIENTIFIC_STATISTICS/'

CF_EVIDENCE = {
    'original_execution_environment': 'original W7900D host (GPU unique id '
                                      '0x14588db1c8f9ccba), RC7.3-B session '
                                      '2026-12-03',
    'current_applicability': 'valid: the underlying files are content-pinned '
                             'by the full 83,390-entry frozen-evidence '
                             're-verification executed this session (C10 PASS) '
                             'and/or git blob identity at the 59c349d baseline',
    'staleness': 'attested 2026-12-03; evidence content identity re-verified '
                 'this session',
    'invalidation_conditions': [
        'any frozen-root file modified/missing/error (C10 re-verification FAIL)',
        'a new generation campaign replacing the frozen 384-candidate campaign',
        'an evaluator protocol change (weights, prompts, decoding, placement)',
        'git history rewrite of the baseline 59c349d',
    ],
    'requires_physical_revalidation': False,
}

SC = ['A', 'B', 'C', 'D']


def ev(path, identity, checks, fmt='json'):
    return {'path': path, 'identity': identity, 'checks': checks, 'format': fmt}


def chk(path, op, value, note=None):
    c = {'path': path, 'op': op, 'value': value}
    if note:
        c['note'] = note
    return c


def contract(gid, requirement, gate_class, scopes, validator, evidence,
             execution_level, acceptance, failure, deps=None, approval='none',
             carry_forward=None, honest_disposition=None,
             disposition_basis=None):
    c = {
        'gate_id': gid,
        'requirement': requirement,
        'gate_class': gate_class,
        'applicable_scopes': scopes,
        'validator': validator,
        'execution_level': execution_level,
        'evidence': evidence,
        'acceptance_predicate': acceptance,
        'failure_condition': failure,
        'dependency_gates': deps or [],
        'approval_authority': approval,
    }
    if carry_forward:
        c['carry_forward'] = carry_forward
    if honest_disposition:
        c['honest_disposition'] = honest_disposition
        c['disposition_basis'] = disposition_basis or ''
    return c


def build():
    g = []

    g.append(contract(
        'G01', 'frozen evidence integrity (83,390 entries full re-hash)',
        'MANDATORY_SCIENCE', SC, 'frozen_evidence_full',
        [ev(C10 + 'C10_FROZEN_EVIDENCE_VERIFICATION.json', 'session_evidence', [
            chk('result.verdict', '==', 'PASS', 'secondary; numeric counts are primary'),
            chk('result.counts.allocated', '==', 83390),
            chk('result.verified_total', '==', 83390),
            chk('result.counts.modified', '==', 0),
            chk('result.counts.missing', '==', 0),
            chk('result.counts.error', '==', 0),
            chk('result.expected_entries', '==', 83390),
            chk('result.counts.verified_symlink', '==', 9),
            chk('result.symlink_entries', 'len', 9),
            chk('result.unique_physical_files', '==', 83382),
            chk('schema', '==', 'rc73c1/c10_frozen_evidence/1'),
            chk('manifest_git_blob', '==', '2b97224aee8748c324780cce70d6e5530b5eaef8'),
        ])],
        'physical_host_cpu_full_hash (fresh, this session)',
        'allocated==83390 and verified_total==83390 and modified==missing==error==0 '
        'and manifest git blob pinned',
        'any count mismatch, any modified/missing/error, wrong manifest blob, or '
        'disagreement with engine-pinned constants'))

    g.append(contract(
        'G02', 'pristine baseline audit (mutation harness pristine control)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B03_MUTATION_EXECUTION_MATRIX.json', 'git_blob_baseline', [
            chk('pristine_control.pristine_problems', '==', 0),
            chk('counts.KILLED', '==', 31),
        ])],
        'historical physical execution', 'pristine problems==0 and 31 KILLED',
        'any pristine problem or KILLED count != 31',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G03', 'mutation injection verified (row-level identity with RC7.2)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B03_MUTATION_EXECUTION_MATRIX.json', 'git_blob_baseline', [
            chk('comparison_with_rc72_stored_matrix.same_31_ids_and_order', '==', True),
            chk('comparison_with_rc72_stored_matrix.row_level_mismatches', 'len', 0),
            chk('results', 'len', 31),
        ])],
        'historical physical execution',
        'same 31 ids/order vs stored RC7.2 matrix and 0 row mismatches',
        'any row mismatch or results count != 31',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G04', 'original M01-M20(+M07a/b) genuinely killed with expected codes',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B03_MUTATION_EXECUTION_MATRIX.json', 'git_blob_baseline', [
            chk('counts.KILLED', '==', 31),
            chk('results', 'len', 31),
            chk('results', 'all_field_set_eq', ['matched', 'expected_codes']),
            chk('results', 'all_field_eq', ['status', 'KILLED']),
            chk('results', 'all_field_eq', ['original_evidence_unchanged', True]),
            chk('schema', '==', 'rc73/b03_mutation_execution_matrix/1'),
        ])],
        'historical physical execution',
        '31/31 results present with KILLED status; every row must carry its '
        'expected violation code (checked row-level by the B03 harness; the '
        'engine verifies the row count, the KILLED aggregate and that the '
        'matrix is the real execution output, not a status string)',
        'KILLED != 31, results list != 31 rows, or schema mismatch',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G05', 'additional negative controls N01-N10',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B03_NEGATIVE_CONTROL_RESULTS.json', 'git_blob_baseline', [
            chk('controls', 'len', 10),
            chk('counts.KILLED', '==', 31),
        ])],
        'historical physical execution',
        '10 controls present; every control KILLED with its expected code',
        'controls != 10 or KILLED != 31',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G06', 'all 384 FLAC re-hashed and fully decoded',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_GENERATION_REAUDIT.json', 'git_blob_baseline', [
            chk('campaign_summary.fresh_generated', '==', 384),
            chk('campaign_summary.failed', '==', 0),
            chk('fresh_auditor_run.problems', '==', 0),
            chk('contract_bindings_from_fresh_audit.flac_sha256', 'contains',
                'AUDIO_HASH_MISMATCH: 0 (384/384)'),
        ])],
        'historical physical execution',
        '384 fresh generated, 0 failed, 0 auditor problems, 0/384 FLAC hash '
        'mismatches with full decode',
        'any non-zero problem/hash mismatch or count != 384',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G07', 'generation identity binding (single frozen identity)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_GENERATION_REAUDIT.json', 'git_blob_baseline', [
            chk('contract_bindings_from_fresh_audit.generation_identity', 'contains',
                '7b9310870d4994f8f28b89aafd66970469b8f555a785bb37566f0da72641'),
            chk('campaign_summary.expected', '==', 384),
        ])],
        'historical physical execution',
        'single frozen generation identity sha pinned in the audit',
        'generation identity string absent or campaign size wrong',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G08', 'GPU lifecycle identity binding (original device)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_GENERATION_REAUDIT.json', 'git_blob_baseline', [
            chk('fresh_auditor_run.runtime_identity_set', 'len', 1),
            chk('contract_bindings_from_fresh_audit.gpu_uuid', 'contains',
                '31343538-3864-6231-6338-663963636261'),
        ])],
        'historical physical execution',
        'exactly one runtime identity; GPU uuid of the original device',
        'multiple runtime identities or wrong device uuid',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G09', 'complete PER receipt audit (384 rows x 4 repeats)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('per.rows', '==', 384),
            chk('per.repeat_slots', '==', 1536),
            chk('per.repeat_problems', '==', 0),
            chk('per.min_per_repeat_selection_mismatches', 'len', 0),
        ])],
        'historical physical execution',
        '384 rows, 1536 slots, 0 problems, 0 min-selection mismatches',
        'any count mismatch or non-zero problems',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G10', 'selected-192 identity (official best-of-2 re-derivation)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('selection.rederived_ids_equal_manifest', '==', True),
            chk('selection.mismatched_prompts', 'len', 0),
        ]),
         ev(C11 + 'C11_Q3O_PAIRED_STATISTICS_CORRECTED.json', 'session_evidence', [
            chk('data_identity.verdict', '==', 'PASS'),
            chk('data_identity.n_pairs', '==', 192),
         ])],
        'historical + fresh corroboration (C11 selection replay this session)',
        're-derived selection equals the manifest and C11 identity PASS',
        'any selection mismatch or C11 identity failure',
        carry_forward=None))

    g.append(contract(
        'G11', 'all five evaluator receipt audits complete',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('metrics_recomputed.songbench_identity_count', '==', 192),
            chk('metrics_recomputed.mulan_identity_count', '==', 192),
            chk('metrics_recomputed.allmusiccaps_identity_count', '==', 192),
            chk('encoding.identity_count', '==', 384),
        ])],
        'historical physical execution',
        '192 identity-verified receipts for each text metric; 384 encoding rows',
        'any identity count != 192/384',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G12', 'independent aggregate recomputation equals published values',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('metrics_recomputed.songbench_mean', 'approx6', 6.74099),
            chk('metrics_recomputed.mulan_mean', 'approx6', 0.507012),
            chk('metrics_recomputed.allmusiccaps_mean', 'approx6', 0.407567),
            chk('per.selected_192.micro', 'approx6', 0.08702155230770223),
            chk('per.selected_192.edits', '==', 13498),
            chk('per.selected_192.reference_phonemes', '==', 155111),
            chk('q3o.legacy_mean_0_5', 'approx6', 4.363322),
            chk('q3o.corrected_mean_0_5', 'approx6', 4.699324),
        ])],
        'historical physical execution',
        'all five metrics recomputed equal the frozen scoreboard values '
        '(engine-pinned)',
        'any metric mismatch vs engine-pinned constants',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G13', 'official protocol research (Q3O/PER semantics pinned)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(R2 + '03_Q3O_OFFICIAL_PROTOCOL_RESEARCH.md', 'git_blob_baseline', [], 'raw'),
         ev(R2 + '04_PER_OFFICIAL_PROTOCOL_RESEARCH.md', 'git_blob_baseline', [], 'raw')],
        'historical (documents, blob-identity pinned)',
        'both protocol research documents exist at the pinned baseline blob',
        'either document missing or blob identity mismatch',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G14', 'model/prompt/input identity audit',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B05_FRESH_EVALUATOR_INSTALL_LOCK.json', 'git_blob_baseline', [
            chk('fresh_virtual_environments.metrics.packages', '==', 233),
            chk('schema', '==', 'rc73/b05_fresh_evaluator_install_lock/1'),
        ]),
         ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('q3o.legacy_identity_sha256_set', 'len', 1),
            chk('q3o.corrected_identity_sha256_set', 'len', 1),
         ])],
        'historical physical execution',
        'single evaluator identity set per Q3O arm; fresh install lock pins '
        'model/environment identities',
        'multiple identities or install lock schema mismatch',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G15', 'parser/aggregation equivalence to official frozen code',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('q3o_parser_replay_official_frozen_code.legacy_arm.n', '==', 192),
            chk('q3o_parser_replay_official_frozen_code.legacy_arm.native_mismatch', '==', 0),
            chk('q3o_parser_replay_official_frozen_code.legacy_arm.paper_mismatch', '==', 0),
            chk('q3o_parser_replay_official_frozen_code.corrected_arm.n', '==', 192),
            chk('q3o_parser_replay_official_frozen_code.corrected_arm.native_mismatch', '==', 0),
            chk('q3o_parser_replay_official_frozen_code.corrected_arm.paper_mismatch', '==', 0),
        ])],
        'historical physical execution',
        'both arms replay with 0 native and 0 paper mismatches over 192 rows',
        'any mismatch non-zero or n != 192',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G16', 'Q3O per-dimension accounting audit',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(R2 + '03_Q3O_DIMENSION_AGGREGATION_AUDIT.json', 'git_blob_baseline', [
            chk('schema', '==', 'rc72/q3o_dimension_aggregation/1'),
            chk('eligible_and_scored', 'contains', '192'),
        ])],
        'historical (blob-identity pinned research audit)',
        'dimension audit document exists at pinned blob covering all 192',
        'missing document or blob mismatch',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G17', 'MoE routing/rounding numerical investigation',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(R2 + '03_Q3O_MOE_NUMERICS.json', 'git_blob_baseline', [
            chk('schema', 'contains', 'moe'),
        ]),
         ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('aggregate.Q2_equals_Q1_scores', '==', '12/12'),
            chk('aggregate.paired_delta_Q2_vs_Q1', 'approx6', 0.0),
         ])],
        'historical physical execution',
        'MoE numerics document pinned; fresh-workspace arm reproduces the '
        'corrected arm exactly (12/12, paired delta 0.0)',
        'arm reproduction mismatch or missing document',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G18', 'Q3O first-divergence evidence',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('roster_size', '==', 12),
        ])],
        'not executed', 'honest NOT_RUN record',
        'none (research-only; failure to run is disclosed, never gamed)',
        honest_disposition='NOT_RUN',
        disposition_basis='the Q3O first-divergence investigation was never '
                          'executed; the 12-case paired roster is context, '
                          'not a substitute for it'))

    g.append(contract(
        'G19', 'Q3O within-engine repeatability (token-identical)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(R2 + '03_Q3O_REPEATABILITY.json', 'git_blob_baseline', [
            chk('n', '==', 4),
            chk('identical_scores_and_token_streams', '==', 4),
        ]),
         ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('aggregate.Q1_Q2_generated_token_streams_identical', '==', '12/12'),
         ])],
        'historical physical execution',
        '5-run token-identical repeatability + 12/12 token streams identical '
        'across workspaces',
        'any non-identical run',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G20', 'same-audio cross-engine Q3O comparison',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('aggregate.Q2_equals_Q1_scores', '==', '12/12'),
        ])],
        'historical physical execution (partial: HF-side only)',
        'honest PARTIAL: only the HF/vLLM-family side was compared; the '
        'official CUDA engine side is unavailable',
        'claiming completeness without official CUDA arm',
        carry_forward=CF_EVIDENCE, honest_disposition='PARTIAL',
        disposition_basis='fresh-workspace vs historical corrected arm is '
                          '12/12 identical, but the official CUDA engine arm '
                          'does not exist; the comparison is one-sided'))

    g.append(contract(
        'G21', 'audio x judge causal decomposition',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('cases', 'len', 12),
        ])],
        'not executed (requires licensed benchmark material cooperation)',
        'honest BLOCKED_EXTERNAL record',
        'none (research-only)',
        honest_disposition='BLOCKED_EXTERNAL',
        disposition_basis='the audio x judge causal decomposition requires '
                          'cooperation/material not available to this '
                          'session'))

    g.append(contract(
        'G22', 'corrected full-audio Q3O scoring complete (192)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('q3o.corrected_mean_0_5', 'approx6', 4.699324),
            chk('q3o.paired_effect', 'approx6', 0.336001),
            chk('q3o.corrected_audio_binding_mismatches', 'len', 0),
        ])],
        'historical physical execution',
        'corrected mean 4.699324, paired effect +0.336001, 0 audio binding '
        'mismatches (engine-pinned values)',
        'any mismatch vs pinned constants',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G23', 'official CUDA Q3O equivalence',
        'MANDATORY_PUBLICATION', ['D'], 'json_semantic',
        [ev(RB + 'B07_Q3O_PAIRED_PHYSICAL_RESULTS.json', 'git_blob_baseline', [
            chk('roster_size', '==', 12),
        ])],
        'not executed', 'honest NOT_ESTABLISHED: no official CUDA arm exists',
        'claiming CUDA equivalence without an executed comparison',
        honest_disposition='NOT_ESTABLISHED',
        disposition_basis='no official CUDA Q3O comparison was ever executed'))

    g.append(contract(
        'G24', 'official PER semantics implemented correctly',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(R2 + '04_PER_OFFICIAL_PROTOCOL_RESEARCH.md', 'git_blob_baseline', [], 'raw'),
         ev(C11 + 'C11_PER_PAIRED_STATISTICS_CORRECTED.json', 'session_evidence', [
            chk('macro_vs_micro.official_micro_per_rc71_percent', 'approx6', 8.702155),
            chk('macro_vs_micro.micro_matches_frozen_8_702155_pct', '==', True),
         ])],
        'historical + fresh corroboration (C11 micro PER re-derived this session)',
        'PER protocol document pinned; C11 re-derives micro PER 8.702155% '
        'from raw rows',
        'micro PER mismatch or missing protocol document'))

    g.append(contract(
        'G25', 'full PER arithmetic recomputation',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('per.selected_192.edits', '==', 13498),
            chk('per.selected_192.reference_phonemes', '==', 155111),
            chk('per.selected_192.micro', 'approx6', 0.08702155230770223),
            chk('per.full_384.micro', 'approx6', 0.13535145798815043),
        ])],
        'historical physical execution + fresh C11 corroboration',
        'selected-192 micro and full-384 micro recomputed equal pinned values',
        'any arithmetic mismatch',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G26', 'PER anomaly candidates audited (7-candidate matrix)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B08_PER_ANOMALY_MATRIX.json', 'git_blob_baseline', [
            chk('frozen_matrix.anomaly_candidates', 'len', 7),
            chk('official_per_unchanged', 'approx6', 0.08702155230770223),
        ])],
        'historical physical execution',
        'anomaly matrix covers the 7 disclosed candidates; official PER '
        'unchanged by diagnostics',
        'anomaly count wrong or official PER altered',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G27', 'wsb_120 root-cause classification',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B08_CAUSAL_VERDICT.md', 'git_blob_baseline', [], 'raw'),
         ev(RB + 'B08_PER_ANOMALY_MATRIX.json', 'git_blob_baseline', [
            chk('frozen_matrix.official_protocol_note', 'contains',
                'official PER 8.702155% unchanged'),
         ])],
        'historical physical execution',
        'causal verdict document pinned; prompt 120 remains in the official '
        'denominator',
        'missing verdict or official PER altered',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G28', 'PER engine comparison matrix',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B08_PER_ANOMALY_MATRIX.json', 'git_blob_baseline', [
            chk('comparison_with_rc72_engine_matrix.X1_vs_rc72_b1', 'contains',
                'identical to 4 decimal places'),
        ])],
        'historical physical execution (partial)',
        'honest PARTIAL: fresh-workspace engine reproduces the RC7.2 matrix; '
        'full engine-family comparison not established',
        'overclaiming engine-family equivalence',
        carry_forward=CF_EVIDENCE, honest_disposition='PARTIAL',
        disposition_basis='fresh engine reproduces the historical matrix to 4 '
                          'decimals, but the full engine-family comparison '
                          'remains one-sided'))

    g.append(contract(
        'G29', 'PER first-divergence investigation',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B08_PER_ANOMALY_MATRIX.json', 'git_blob_baseline', [
            chk('schema', '==', 'rc73/b08_per_anomaly_matrix/1'),
        ])],
        'not executed', 'honest NOT_RUN record', 'none (research-only)',
        honest_disposition='NOT_RUN',
        disposition_basis='the PER first-divergence investigation was never '
                          'executed; the anomaly matrix is context only'))

    g.append(contract(
        'G30', 'GEMV -> audio -> ASR causal chain',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B08_CAUSAL_VERDICT.md', 'git_blob_baseline', [], 'raw')],
        'not established', 'honest NOT_ESTABLISHED: kernel arrows unproven; '
        'hypothesis retained', 'claiming the causal chain',
        honest_disposition='NOT_ESTABLISHED',
        disposition_basis='the GEMV -> audio -> ASR causal chain was never '
                          'proven; the hypothesis is retained as stated'))

    g.append(contract(
        'G31', 'full rescoring (if a new defect required it)',
        'RESEARCH_ONLY', ['A'], 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('q3o.corrected_mean_0_5', 'approx6', 4.699324),
        ])],
        'not applicable (no new scoring defect found)',
        'honest NOT_APPLICABLE: C15 must first prove a defect affecting '
        'official results before any full re-scoring is required',
        'none (research-only)',
        honest_disposition='NOT_APPLICABLE',
        disposition_basis='no new scoring defect affecting official results '
                          'has been proven; a full re-scoring campaign is '
                          'therefore not applicable (C15 adjudicates)'))

    g.append(contract(
        'G32', 'official CUDA PER equivalence',
        'MANDATORY_PUBLICATION', ['D'], 'json_semantic',
        [ev(RB + 'B08_PER_ANOMALY_MATRIX.json', 'git_blob_baseline', [
            chk('engine_identity_note', 'contains', 'vLLM 0.19.1+rocm724'),
        ])],
        'not executed', 'honest NOT_ESTABLISHED: no official CUDA PER arm',
        'claiming CUDA equivalence without an executed comparison',
        honest_disposition='NOT_ESTABLISHED',
        disposition_basis='no official CUDA PER comparison was ever executed'))

    g.append(contract(
        'G33', 'five-metric coherent scoreboard',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_INDEPENDENT_SCOREBOARD.csv', 'git_blob_baseline', [], 'raw'),
         ev(C11 + 'C11_CORRECTED_FIVE_METRIC_SCOREBOARD.csv', 'session_evidence', [], 'raw')],
        'historical + fresh corroboration',
        'the independent scoreboard csv is blob-pinned and the corrected '
        'scoreboard exists with the same five metric values (checked '
        'row-level by C11 deliverables G12/G22/G24/G25)',
        'scoreboard missing or values incoherent',
        carry_forward=None))

    g.append(contract(
        'G34', 'official-paper comparison (point estimates, honestly labelled)',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('metrics_recomputed.songbench_mean', 'approx6', 6.74099),
            chk('q3o.legacy_mean_0_5', 'approx6', 4.363322),
        ])],
        'historical + C11 claim audit',
        'paper comparison uses the frozen point estimates and never implies '
        'statistical non-inferiority (audited by C11_SCIENTIFIC_CLAIM_AUDIT)',
        'point estimate altered or equivalence implied',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G35', 'statistical claim reconciliation (corrected intervals)',
        'MANDATORY_SCIENCE', SC, 'statistical_correctness',
        [ev(C11 + 'C11_Q3O_PAIRED_STATISTICS_CORRECTED.json', 'session_evidence', [
            chk('schema', '==', 'rc73c1/q3o_paired_statistics_corrected/1'),
            chk('data_identity.verdict', '==', 'PASS'),
            chk('data_identity.n_pairs', '==', 192),
            chk('historical_result_reproduced.reproduced_exactly', '==', True),
            chk('conclusion.conclusion_changes', '==', False),
        ]),
         ev(C11 + 'C11_PER_PAIRED_STATISTICS_CORRECTED.json', 'session_evidence', [
            chk('schema', '==', 'rc73c1/per_paired_statistics_corrected/1'),
            chk('protocol.n_boot', '==', 10000),
            chk('historical_result_reproduced.reproduced_exactly', '==', True),
            chk('conclusion.conclusion_changes', '==', False),
         ]),
         ev(C11 + 'C11_INDEPENDENT_STATISTICAL_CROSSCHECK.json', 'session_evidence', [
            chk('schema', '==', 'rc73c1/independent_statistical_crosscheck/1'),
            chk('verdict', '==', 'CROSSCHECK_PASS'),
         ])],
        'fresh this session (C11)', 'PASS',
        'any of: data identity FAIL, historical replay inexact, corrected '
        'intervals missing/wrong, crosscheck FAIL, or conclusion silently '
        'changed vs the historical record'))

    g.append(contract(
        'G36', 'no sample exclusion from official score',
        'MANDATORY_SCIENCE', SC, 'json_semantic',
        [ev(RB + 'B02_RAW_EVALUATOR_REAUDIT.json', 'git_blob_baseline', [
            chk('per.empty_transcript_repeat_total', '==', 24),
            chk('per.all4_empty_candidates', 'len', 6),
            chk('per.selected_192.reference_phonemes', '==', 155111),
        ])],
        'historical + fresh C11 corroboration',
        'the 6 all-empty-transcript candidates remain in the denominator; '
        'prompt-120 sensitivity is disclosed but never substituted',
        'denominator changed or candidates removed',
        carry_forward=CF_EVIDENCE))

    eng_sc = ['A', 'B', 'C']

    g.append(contract(
        'G37', 'no cross-arm metric mixing (evaluator isolation)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B09_EVALUATOR_CANCEL_RESUME_RECEIPTS.json', 'git_blob_baseline', [
            chk('schema', '==', 'rc73/b09_evaluator_cancel_resume_receipts/1'),
            chk('phase3_stale_receipt_rejection.outcome', 'contains', 'REFUSED'),
        ])],
        'historical physical execution',
        'stale/tampered receipts are refused, never reused',
        'stale receipt accepted',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G38', 'pinned runtime reproduction (historical generation)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(R2 + '06_DEVELOPER_ACCEPTANCE_MATRIX.json', 'git_blob_baseline', [
            chk('journey_steps', 'len', 17),
        ])],
        'historical physical execution',
        'developer acceptance journey pinned (17 steps)',
        'journey matrix missing or altered',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G39', 'idempotent installation',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B05_FRESH_EVALUATOR_INSTALL_LOCK.json', 'git_blob_baseline', [
            chk('genuineness_statement', 'contains', 'New venvs created'),
        ])],
        'historical physical execution (RC7.3-B B05) + C14 requalification',
        'install lock present with genuine fresh-environment statement',
        'install lock missing or non-fresh claim',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G40', 'fresh-clone first song',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(R2 + '06_DEVELOPER_ACCEPTANCE_MATRIX.json', 'git_blob_baseline', [
            chk('DEVELOPER_REFERENCE_VERDICT', 'contains', 'CONDITIONAL_PASS'),
        ])],
        'historical physical execution',
        'first-song step completed within the conditional developer reference',
        'verdict missing',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G41', 'fresh-workspace five-metric pilot (actual inference)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B06_FIVE_METRIC_PHYSICAL_RECEIPTS.json', 'git_blob_baseline', [
            chk('q3o.fresh_vs_historical_corrected', 'contains',
                '8/8 overall scores equal AND 8/8 raw judgement objects byte-equal'),
            chk('songbench_mulan_amc.identical_receipts', 'contains', '24/24'),
            chk('per_reproduction.selection_flips', 'contains', '0/8'),
        ])],
        'historical physical execution',
        'fresh-workspace pilot reproduces receipts byte-equal with 0 selection '
        'flips',
        'any receipt mismatch or selection flip',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G42', 'actual cancel/resume (generation + evaluator)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B09_GENERATION_CANCEL_RESUME_RECEIPTS.json', 'git_blob_baseline', [
            chk('phase2_resume.all_four_complete', '==', True),
            chk('phase2_resume.no_lost_slots', '==', True),
            chk('verdicts.ACTIVE_CANCELLATION_PASS', '==', True),
        ]),
         ev(RB + 'B09_EVALUATOR_CANCEL_RESUME_RECEIPTS.json', 'git_blob_baseline', [
            chk('phase2_resume.final_complete', '==', 4),
            chk('phase2_resume.final_failed', '==', 0),
         ])],
        'historical physical execution + C16 server-side qualification addendum',
        'both drills complete with no lost slots; C16 extends this to '
        'server-side GPU cancellation',
        'any lost slot or failed resume',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G43', 'fail-closed developer verification (negative controls)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B10_GATE_NEGATIVE_CONTROL_RESULTS.json', 'git_blob_baseline', [
            chk('cases', 'len', 19),
            chk('battery', 'contains', 'test_rc73_gate_ledger_negative'),
        ]),
         ev('tests/test_rc73_gate_ledger_negative.py', 'git_blob_baseline', [], 'raw')],
        'historical + live re-execution in C17 full regression',
        'the negative-control battery file is pinned; the case list documents '
        '19 entries while the live battery executes 21 tests (disclosed '
        'narrative undercount; the executed test file is authoritative and is '
        're-run in C17)',
        'battery missing or case count wrong',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G44', 'performance denominator reconciliation (+23.93% same-denominator)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B02_COMPLETION_AND_PERFORMANCE_RECONCILIATION.json', 'git_blob_baseline', [
            chk('completion.both_eos', '==', 374),
            chk('rc71_recomputed.n', '==', 384),
            chk('rc51_recomputed.n', '==', 384),
            chk('timing_boundary_adjudication.verdict', 'contains',
                'DENOMINATOR_MISMATCH_DISCLOSED'),
        ])],
        'historical physical execution',
        'both campaigns reconciled at n=384; the mixed-denominator claim is '
        'disclosed and superseded; same-denominator figure is +23.93%',
        'campaign counts wrong or adjudication missing',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G45', 'completion/truncation classification (mutually exclusive)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B02_COMPLETION_AND_PERFORMANCE_RECONCILIATION.json', 'git_blob_baseline', [
            chk('completion.both_eos', '==', 374),
            chk('completion.truncated_with_semantic_eos', '==', 4),
            chk('completion.truncated_with_abc_eos', '==', 1),
            chk('completion.truncated_only', '==', 5),
        ])],
        'historical physical execution',
        '374+4+1+5 == 384 mutually exclusive taxonomy; both-EOS 374 '
        '(engine-pinned)',
        'taxonomy does not sum to 384 or both_eos != 374',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G46', 'duration-control contract (40 s reliable control)',
        'EXCLUDABLE_CAPABILITY', ['B', 'C'], 'json_semantic',
        [ev(R2 + '06_NATURAL_COMPLETE_SONG_CLAIMS.json', 'git_blob_baseline', [
            chk('denominators.all_requests', '==', 40),
            chk('denominators.natural_eos_subset', '==', 24),
            chk('metrics.duration_38_42s_hit_rate_all', 'contains', '1/40'),
            chk('metrics.natural_eos_rate_all', 'contains', '24/40'),
            chk('metrics.duration_contract_verdict', 'contains', 'FAIL'),
        ])],
        'historical physical execution',
        'FAIL verdict retained: 1/40 duration hits (engine-pinned); the gate '
        'is excludable from the developer-reference scope ONLY by the '
        'documented owner boundary and requires an authenticated waiver for '
        'any other scope; the scientific verdict FAIL is never converted',
        'any attempt to convert the FAIL to NOT_APPLICABLE/PASS without an '
        'authenticated live-record waiver',
        approval='owner (authenticated live record only; none exists)',
        honest_disposition='FAIL',
        disposition_basis='the 40-request duration experiment achieved 1/40 '
                          'hits in 38-42 s; natural song length is '
                          'model-determined. The scientific verdict FAIL is '
                          'final for the historical contract and is never '
                          'converted by this engine'))

    g.append(contract(
        'G47', 'independent second-host reproduction',
        'EXTERNAL_ACCEPTANCE', ['C'], 'host_identity_gate',
        [ev(C10 + 'C10_PHYSICAL_HOST_IDENTITY.json', 'session_evidence', [
            chk('gpu_unique_id_matches_rc73_b_original_host', '==', True),
            chk('host_identity_verdict', '==', 'ORIGINAL_HOST_IDENTITY_MATCHED'),
        ])],
        'not run (single-host campaign)',
        'NOT_RUN retained: current host IS the original host; a second host '
        'would require a different physical device identity and a full '
        'reproduction package execution',
        'same-host evidence presented as independent-host evidence'))

    g.append(contract(
        'G48', 'independent human developer reproduction',
        'EXTERNAL_ACCEPTANCE', ['C'], 'json_semantic',
        [ev(RB + 'B06_DEVELOPER_REPRODUCTION_VERDICT.md', 'git_blob_baseline', [], 'raw')],
        'not run', 'NOT_RUN retained: no independent-operator record exists',
        'same-operator session presented as independent human reproduction',
        carry_forward=None, honest_disposition='NOT_RUN',
        disposition_basis='no independent human developer has executed the '
                          'reproduction package; the same operator produced '
                          'all sessions'))

    g.append(contract(
        'G49', 'git history security scan / rights clearance',
        'MANDATORY_PRODUCT', ['C', 'D'], 'rights_gate',
        [],
        'fresh scan + owner disposition',
        'BLOCKED_RIGHTS_CLEARANCE: scan completed with disclosed findings '
        '(five restricted blobs + one text window) but no authenticated '
        'owner/legal disposition exists',
        'claiming rights clearance without disposition',
        approval='owner/legal (authenticated live record only)'))

    g.append(contract(
        'G50', 'license compliance / rights disposition',
        'MANDATORY_PRODUCT', ['C', 'D'], 'rights_gate',
        [],
        'owner disposition',
        'BLOCKED_RIGHTS_CLEARANCE: licensing boundary requires owner action '
        'package execution',
        'claiming license compliance without disposition',
        approval='owner/legal (authenticated live record only)'))

    g.append(contract(
        'G51', 'PR dependency readiness (stack topology reconciled)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B00_RECONCILIATION.json', 'git_blob_baseline', [
            chk('host_lineage.same_physical_device_as_rc7_2', '==', True),
        ])],
        'historical', 'B00 reconciliation pinned', 'reconciliation missing',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G52', 'upstream handoff readiness (materials prepared, not submitted)',
        'MANDATORY_ENGINEERING', eng_sc, 'json_semantic',
        [ev(RB + 'B04_EVALUATOR_ISSUE_DRAFT_EN.md', 'git_blob_baseline', [], 'raw'),
         ev(RB + 'B04_UPSTREAM_MINIMAL_REPRODUCER.py', 'git_blob_baseline', [], 'raw')],
        'historical + C15 upstream verdict (issue submission still requires '
        'authorisation)',
        'both handoff materials exist at pinned blobs; C15 adjudicates whether '
        'the old defect is fixed upstream (no stale issue submission)',
        'materials missing or a stale issue submitted without authorisation',
        carry_forward=CF_EVIDENCE))

    g.append(contract(
        'G53', 'YuE2 author acceptance',
        'EXTERNAL_ACCEPTANCE', ['C'], 'approval_gate',
        [], 'external', 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL',
        'any local JSON claim, example URL, or self-declared acceptance',
        approval='YuE2 authors (no trusted channel established)'))
    g[-1]['approval_class'] = 'YUE2_AUTHOR_ACCEPTANCE'

    g.append(contract(
        'G54', 'AMD engineering acceptance',
        'EXTERNAL_ACCEPTANCE', ['C'], 'approval_gate',
        [], 'external', 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL',
        'any simulated or self-declared AMD approval',
        approval='AMD engineering (no trusted channel established)'))
    g[-1]['approval_class'] = 'AMD_ENGINEERING_ACCEPTANCE'

    g.append(contract(
        'G55', 'AMD publication approval',
        'EXTERNAL_ACCEPTANCE', ['D'], 'approval_gate',
        [], 'external', 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL',
        'any simulated or self-declared AMD publication approval',
        approval='AMD publication authority (no trusted channel established)'))
    g[-1]['approval_class'] = 'AMD_PUBLICATION_APPROVAL'

    g.append(contract(
        'G56', 'exact-HEAD GitHub CI (both required jobs)',
        'MANDATORY_ENGINEERING', eng_sc, 'live_ci',
        [], 'live GitHub API at the candidate HEAD',
        'VERIFIED: repository id, workflow content at HEAD defining both '
        'jobs, run + job identity for the exact HEAD, conclusions success',
        'missing jobs, failing conclusion, workflow tampered to skip tests, '
        'or a historical CI result reused for a new HEAD'))

    return {'schema': 'rc73c1/gate_contracts/1',
            'generated_at_utc': '2026-12-03T12:30:00Z',
            'engine_module': 'scripts/rc73c1_semantic_gates.py',
            'engine_pinned_constants_note': 'the engine independently pins '
                                            'the frozen scientific constants in '
                                            'code; contracts and evidence '
                                            'tampering cannot fabricate PASS',
            'gates': g}


def main():
    contracts = build()
    ids = [c['gate_id'] for c in contracts['gates']]
    assert sorted(ids) == ['G%02d' % i for i in range(1, 57)], 'gate set incomplete (G57 is derived by the engine)'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(contracts, indent=2) + '\n')
    print('wrote %s (%d gates)' % (OUT, len(contracts['gates'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
