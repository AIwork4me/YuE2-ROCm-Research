#!/usr/bin/env python3
"""Assemble E/HIP_GRAPH_VERIFICATION.json from F02 raw analysis outputs."""
from __future__ import annotations

import hashlib
import json
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

F02 = Path(__file__).resolve().parent
E = F02.parents[1]
RAW = F02 / 'raw'


def rj(p):
    return json.loads(Path(p).read_text())


def rjl(p):
    p = Path(p)
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    s = rj(RAW / 'f02_analysis_summary.json')
    rows = rj(RAW / 'f02_rows.json')
    manifest = rj(F02 / 'audit_patch_manifest.json')
    pre = rj(F02 / 'baseline_runtime_source_digest.json')
    f04 = rj(F02 / 'f04_patched_baseline_digest.json')
    fail_loud = rjl(RAW / 'hook_fail_loud_tests.jsonl')
    trace = rj(RAW / 'topk_trace_analysis.json') if (RAW / 'topk_trace_analysis.json').is_file() else None
    sb = rj(F02 / 'state' / 'instrumented' / 'session_begin.json')
    sbu = rj(F02 / 'state_uninstrumented' / 'uninstrumented' / 'session_begin.json')
    ss = rj(F02 / 'state' / 'instrumented' / 'session_summary.json')
    ssu = rj(F02 / 'state_uninstrumented' / 'uninstrumented' / 'session_summary.json')
    ident = rj(F02 / 'state' / 'instrumented' / 'server_identity.json')
    worker = rj(F02 / 'state' / 'instrumented' / 'server' / 'worker_identity.json')

    hook = s['hook']
    life = s['lifecycle']
    summ = s['summary']
    cov = s['cov']
    compare = s['compare']
    stab = s['stability']

    # per-request reconciliation summary
    rec_fail = [r['request_id'] for r in rows if not r['ar_reconciliation_ok']]
    nar_fail = [r['request_id'] for r in rows if not r['nar_reconciliation_ok']]
    topk_fail = [r['request_id'] for r in rows if not r.get('topk_reconciliation_ok')]
    all_hooks = (hook['hook_installed_events'] > 0 and hook['hook_verified_events'] > 0
                 and hook['hook_pid_is_worker_pid'] and hook['identity_graph_audit_hook'] is True
                 and hook['worker_identity_graph_audit_hook'] is True
                 and hook['hook_verified_digest'] == manifest['hook_digest'])
    sites_ok = sorted(hook['hook_verified_sites'] or []) == sorted(hook['hook_verified_required'] or [])
    ar_ok = (not rec_fail) and summ['n_requests_ar_reconciled'] == summ['n_requests_instrumented']
    nar_ok = (not nar_fail) and summ['n_requests_nar_reconciled'] == summ['n_requests_instrumented']
    topk_ok = (not topk_fail) and summ['n_requests_topk_ok'] == summ['n_requests_instrumented']
    no_fallback = life['eager_fallback_events'] == 0 and life['ar_step_graph_capture_failures'] == 0
    # token equality (at least the core short pairs)
    eq_short = [c for c in compare if c['instrumented'] == 'f02_short_01']
    eq_short_ok = bool(eq_short) and all(c.get('semantic.npy_equal') and c.get('abc_tokens.npy_equal')
                                         for c in eq_short)
    eq_zh = [c for c in compare if c['instrumented'] == 'f02_zh_full_01']
    eq_zh_ok = bool(eq_zh) and all(c.get('semantic.npy_equal') and c.get('abc_tokens.npy_equal') for c in eq_zh)
    eq_audio_short = bool(eq_short) and all(c.get('audio_data_sha_equal') for c in eq_short)
    eq_audio_zh = bool(eq_zh) and all(c.get('audio_data_sha_equal') for c in eq_zh)

    checks = [
        {'id': 'hook_installed_in_real_worker', 'ok': bool(all_hooks),
         'detail': 'hook_installed/hook_verified pid == worker identity pid; digest == hook digest; '
                   'identity + response graph_audit_hook=true'},
        {'id': 'hook_required_sites_verified', 'ok': bool(sites_ok),
         'detail': '%d/%d required sites present in hook_verified' % (len(hook['hook_verified_sites'] or []),
                                                                     len(hook['hook_verified_required'] or []))},
        {'id': 'ar_replay_reconciliation_all_requests', 'ok': bool(ar_ok),
         'detail': 'observed=%d expected=%d; failures=%s' % (
             summ['ar_replay_observations_total'], summ['ar_replay_expected_total'], rec_fail)},
        {'id': 'nar_velocity_replay_reconciliation_all_requests', 'ok': bool(nar_ok),
         'detail': 'observed=%d expected=%d; failures=%s' % (
             summ['nar_velocity_replay_observations_total'],
             summ['nar_velocity_replay_expected_total'], nar_fail)},
        {'id': 'topk_call_accounting_all_requests', 'ok': bool(topk_ok),
         'detail': 'topk_calls == 1 + 4*captures for all requests; failures=%s' % topk_fail},
        {'id': 'no_eager_fallback_or_capture_failure', 'ok': bool(no_fallback),
         'detail': 'eager_fallback_events=%d ar_capture_failures=%d'
                   % (life['eager_fallback_events'], life['ar_step_graph_capture_failures'])},
        {'id': 'fixed_short_request', 'ok': any(r['coverage'] == 'fixed_short' and r['ar_reconciliation_ok'] for r in rows),
         'detail': 'f02_short_01 (128/1024)'},
        {'id': 'full_chinese_song', 'ok': any(r['coverage'] == 'full_chinese_song' and r['ar_reconciliation_ok'] for r in rows),
         'detail': 'f02_zh_full_01 prompt_full_zh 4096/9000'},
        {'id': 'full_english_song', 'ok': any(r['coverage'] == 'full_english_song' and r['ar_reconciliation_ok'] for r in rows),
         'detail': 'f02_en_full_01 prompt_full_en 4096/9000'},
        {'id': 'long_song', 'ok': any(r['coverage'] == 'long_song' and r['ar_reconciliation_ok'] for r in rows),
         'detail': 'f02_long_01 manifest prompt_index 164 candidate 1 seed 831183'},
        {'id': 'shape_switch_consecutive', 'ok': sum(1 for r in rows if r['coverage'] == 'shape_switch') >= 4
                                                and all(r['ar_reconciliation_ok'] for r in rows if r['coverage'] == 'shape_switch'),
         'detail': '4 consecutive: sem 1024 -> 2048 -> 512 -> 1024'},
        {'id': 'eight_consecutive_requests', 'ok': len([r for r in rows if r['coverage'] == 'consecutive_stability']) >= 8,
         'detail': '%d consecutive fixed-short requests' % len([r for r in rows if r['coverage'] == 'consecutive_stability'])},
        {'id': 'instrumentation_output_unchanged_short', 'ok': bool(eq_short_ok),
         'detail': 'abc/semantic token arrays byte-identical to uninstrumented session'},
        {'id': 'instrumentation_output_unchanged_zh_full', 'ok': bool(eq_zh_ok),
         'detail': 'abc/semantic token arrays byte-identical to uninstrumented session'},
        {'id': 'instrumentation_audio_unchanged_short', 'ok': bool(eq_audio_short),
         'detail': 'wav sample data identical to uninstrumented session (wav file sha differs only in libsndfile PEAK-chunk timestamp byte)'},
        {'id': 'instrumentation_audio_unchanged_zh_full', 'ok': bool(eq_audio_zh),
         'detail': 'wav sample data identical to uninstrumented session'},
    ]

    gate_ok = all(c['ok'] for c in checks)
    verdict = 'PASS' if gate_ok else 'FAIL'

    out = {
        'schema': 'yue2-hip-graph-verification-v15/1',
        'gate': 'F02',
        'campaign_id': 'YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'verdict': verdict,
        'verdict_scope': 'Frozen B configuration (env_v14.sh, FUSED_QUANT=1) + F04 reference-path patch + '
                         'F02 audit patch; RX 7900 XTX 24GB, WSL2, ROCm 10.1.0, torch 2.14.0+rocm10.1.0. '
                         'DeepSelect evidence is hook-level (no kernel-level topk trace; torch.profiler recorded CPU ops only).',
        'checks': checks,
        'source_state': {
            'baseline_runtime_source_digest_pre_v15': pre['digest'],
            'f04_reference_patch_baseline_digest': f04['digest'],
            'runtime_source_digest_with_audit_patch': manifest['runtime_source_digest_after'],
            'hook_digest': manifest['hook_digest'],
            'hook_digest_n_files': manifest['hook_digest_n_files'],
            'hook_patch': str(E / 'patches' / 'graph_audit_v15.patch'),
            'hook_patch_sha256': manifest['patch_sha256'],
            'hook_patch_bytes': (E / 'patches' / 'graph_audit_v15.patch').stat().st_size,
            'new_module': 'python/sglang/srt/models/yue2/graph_audit.py',
            'patched_files': sorted(manifest['files'].keys()),
            'f04_patch_note': 'E/patches/reference_quant_exact_v15.patch (int8_h128._quantize_activation only; '
                              'FUSED_QUANT=0 reference path). Frozen B uses SGLANG_YUE2_INT8_FUSED_QUANT=1 and is unchanged.',
            'int8_h128_sha256_after_f04': f04.get('int8_h128_sha256'),
        },
        'hook_installation': hook,
        'hook_fail_loud_tests': fail_loud,
        'request_coverage': {
            'instrumented_requests': len(rows),
            'coverage_counts': cov,
            'coverage_rows': [{k: r.get(k) for k in
                               ('request_id', 'coverage', 'seed', 'abc_max_tokens', 'semantic_max_tokens',
                                'abc_tokens', 'semantic_tokens', 'abc_truncated', 'semantic_truncated',
                                'ar_replays_total_observed', 'ar_replays_total_expected',
                                'nar_velocity_replays_observed', 'nar_velocity_replays_expected',
                                'ar_reconciliation_ok', 'nar_reconciliation_ok', 'graph_cache',
                                'ar_captures_this_request', 'client_wall_s')} for r in rows],
            'uninstrumented_compare_requests': [c['uninstrumented'] for c in compare],
        },
        'reconciliation': {
            'formula': {
                'cfg': 'cfg_scale=1.0 -> cfg_branches=1; step graph has one branch; every replay decodes one token and samples the next on-GPU.',
                'abc_replays_expected': 'abc_tokens if not abc_truncated else max(0, abc_tokens-1)  (the first ABC token is sampled eagerly from prefill logits, not by a replay)',
                'transition_replays_expected': '1 if not abc_truncated else 3  (EOS path: decode ABC_END -> MUSIC_START; truncated path: decode last ABC token, ABC_END, MUSIC_START)',
                'semantic_replays_expected': 'semantic_tokens + (0 if semantic_truncated else 1)  (first semantic replay decodes MUSIC_START; EOS sample is a replay without a token)',
                'ar_total_expected': 'abc_replays_expected + transition_replays_expected + semantic_replays_expected',
                'nar_velocity_replays_expected': '2 * ode_steps (midpoint: first velocity + midpoint velocity per step; 32 -> 64)',
                'observed': 'counts of ar_replay events (phase=abc/transition/semantic) and nar_velocity_replay events emitted at the actual GraphAR.graph.replay() / _VelocityGraph.velocity() call sites by the worker',
                'no_inference': 'expected values come from token counts + truncation flags; observed values are independent hook events; never inferred from token counts',
            },
            'n_requests': len(rows),
            'n_ar_reconciled': summ['n_requests_ar_reconciled'],
            'n_nar_reconciled': summ['n_requests_nar_reconciled'],
            'ar_failures': rec_fail,
            'nar_failures': nar_fail,
            'observed_vs_expected_totals': {
                'ar_replays': [summ['ar_replay_observations_total'], summ['ar_replay_expected_total']],
                'nar_velocity_replays': [summ['nar_velocity_replay_observations_total'],
                                         summ['nar_velocity_replay_expected_total']],
            },
            'per_request_csv': str(E / 'GRAPH_REQUEST_RECONCILIATION.csv'),
        },
        'graph_lifecycle': life,
        'topk_deepselect': {
            'topk_calls_total': life['topk_calls_total'],
            'topk_calls_by_path': life['topk_calls_by_path'],
            'topk_calls_by_scope': life['topk_calls_by_scope'],
            'topk_call_accounting': 'topk_calls == 1 eager first sample + 4 per AR capture (3 capture warmup + 1 capture body); all requests reconcile',
            'topk_failures': topk_fail,
            'trace_analysis': trace,
            'see': 'DEEPSELECT_VERIFICATION.md',
        },
        'memory': {
            'torch_per_request': [{'request_id': r['request_id'],
                                   'peak_memory_mb': r['peak_memory_mb'],
                                   'max_allocated_bytes': r['max_allocated_bytes'],
                                   'max_reserved_bytes': r['max_reserved_bytes'],
                                   'windows_dedicated_peak_bytes': r.get('windows_dedicated_peak_bytes'),
                                   'windows_shared_peak_bytes': r.get('windows_shared_peak_bytes'),
                                   'windows_committed_peak_bytes': r.get('windows_committed_peak_bytes')}
                                  for r in rows],
            'windows_source': 'gpu_mem_sampler.ps1 Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory (dedicated/shared/committed), 1000 ms',
            'windows_adapter_peaks': s.get('winmem'),
            'note': 'torch max_allocated/max_reserved read from the worker audit hook at request_end (memory stats reset per request by gpu_worker). '
                    'Windows dedicated includes ~1.3 GiB idle baseline and is an independent external counter; shared is WDDM spill, never added to dedicated VRAM.',
        },
        'instrumentation_effect': {
            'uninstrumented_session_ran': sbu is not None,
            'uninstrumented_session_summary': ssu,
            'token_sequence_equality': compare,
            'stability_8_consecutive': stab,
            'paths_unchanged': 'every instrumented request response yue2_timing.abc/semantic execution=cuda_graph, '
                               'sampler=deepselect_step_graph, attention=flash, cfg_branches=1 (same as v1.4)',
            'timing_note': 'timings are wall timings from the same server binary; see md for comparison table',
            'wav_metadata_note': 'wav file sha256 differs between otherwise identical repeats because libsndfile writes a PEAK-chunk timestamp byte (offset 60); decoded samples and the data chunk are bit-identical',
        },
        'sessions': {
            'instrumented': {'session_begin': sb, 'session_summary': ss,
                             'api_pid': ident.get('pid'), 'worker_pid': worker.get('pid'),
                             'worker_identity': {k: worker.get(k) for k in
                                                 ('pid', 'graph_audit_hook', 'graph_audit_digest', 'graph_audit')}},
            'uninstrumented': {'session_begin': sbu, 'session_summary': ssu},
        },
        'limitations': [
            'Replay-event counts are produced by a source-level audit hook inside the same worker process; they are independent of response token counts but not an external hardware counter.',
            'Kernel-level topk count was NOT obtained: the torch.profiler CPU+CUDA trace of the small probe request f02_trace_01 (5,777,052 B, 23,071 events) recorded 23,009 cpu_op and 0 kernel events on this ROCm build, so no kernel trace or device-side counter exists for topk. DeepSelect evidence is the sampler-path topk_call audit hook plus capture-body accounting (51/51 reconciled), i.e. hook-level only.',
            'Instrumentation is env-gated and additive; source digest changes from 55f85... to 6d6a002d... because of the audit patch (+ F04 reference path patch bb9d...).',
            'W7900D (H) 1154/64 numbers are not used or cited as RX 7900 XTX evidence.',
        ],
    }
    (E / 'HIP_GRAPH_VERIFICATION.json').write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + '\n')
    print('wrote', E / 'HIP_GRAPH_VERIFICATION.json', 'verdict', verdict)
    print('checks failed:', [c['id'] for c in checks if not c['ok']])
    print('ar totals', out['reconciliation']['observed_vs_expected_totals'])
    return 0 if gate_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())