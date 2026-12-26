#!/usr/bin/env python3
"""Post-probe verification + deliverable update (runs after q3o-single-probe)."""
import json, os, time
E = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification'
PROBE = E + '/analysis/q3o/q3o_single_B_p020_c1.json'
VER = E + '/Q3O_PLACEMENT_VERIFICATION.json'
REF = {'audio_frames': 12148, 'audio_seconds': 121.47866666666667, 'finish_reason': 'stop',
       'generated_tokens': 156, 'prompt_tokens': 2078, 'input_samples': 1943659,
       'feature_frames': 12148, 'input_audio_seconds': 121.479, 'overall_0_5': 3.888888888888889,
       'overall_0_1': 0.7777777777777778, 'weight_sum': 9.0, 'invalid_score_count': 0,
       'truncated': False, 'full_audio_no_truncation': True, 'seconds': 31.638, 'tok_per_s': 4.93,
       'weight_timing': None}

def main():
    if not os.path.exists(PROBE):
        print('[after-probe] no probe output at', PROBE); return 0
    p = json.load(open(PROBE)); v = json.load(open(VER))
    res = p.get('result') or {}; lm = p.get('last_metrics') or {}
    got = (res.get('scores') or {}).get('q3o')
    q = res.get('q3o') or {}
    checks = {
        'value_eq': got == REF['overall_0_5'],
        'overall_0_5_eq': q.get('overall_0_5') == REF['overall_0_5'],
        'overall_0_1_eq': q.get('overall_0_1') == REF['overall_0_1'],
        'weight_sum_eq': q.get('weight_sum') == REF['weight_sum'],
        'invalid_score_count_0': q.get('invalid_score_count') == 0,
        'generated_tokens_eq': lm.get('generated_tokens') == REF['generated_tokens'],
        'prompt_tokens_eq': lm.get('prompt_tokens') == REF['prompt_tokens'],
        'finish_reason_stop': lm.get('finish_reason') == 'stop',
        'audio_frames_eq': lm.get('audio_frames') == REF['audio_frames'],
        'input_samples_eq': lm.get('input_samples') == REF['input_samples'],
        'input_audio_seconds_eq': lm.get('input_audio_seconds') == REF['input_audio_seconds'],
        'valid_feature_frames_eq': lm.get('feature_frames') == REF['feature_frames'],
        'valid_feature_frames_eq2': lm.get('valid_feature_frames', lm.get('feature_frames')) == REF['feature_frames'],
        'full_audio_no_truncation': lm.get('full_audio_no_truncation') is True,
    }
    all_ok = all(checks.values())
    status = 'EXACT_MATCH' if all_ok else 'MISMATCH'
    wall = p.get('wall_seconds') or 0
    gen = lm.get('generated_tokens') or 0
    per_tok = wall / gen if gen else None
    est_song = per_tok * 304.56 if per_tok else None
    est_hours = est_song * 384 / 3600 if est_song else None
    v['recorded_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    v['status'] = 'SINGLE_PROBE_COMPLETE_' + ('EQUIVALENT' if all_ok else 'MISMATCH')
    v['single_audio_probe'] = {
        'status': 'COMPLETE', 'job': 'q3o-single-probe', 'wall_seconds': wall,
        'last_metrics': lm, 'score_value': got,
        'engine_variant': p.get('engine_variant'), 'resident_layers': p.get('resident_layers'),
        'streamed_layers': p.get('streamed_layers'), 'placement_receipt': p.get('receipt'),
        'stream_stats_total': p.get('stream_stats_total'), 'expert_store_stats': p.get('expert_store_stats'),
        'host_mem_after_kB': p.get('host_mem_after'), 'vram_after': p.get('vram_after'),
        'vram_peak_alloc_gib': lm.get('vram_peak_alloc_gib'),
        'vram_before_scoring': p.get('vram_before_scoring'),
        'alloc_before_scoring': p.get('alloc_before_scoring'), 'reserved_before_scoring': p.get('reserved_before_scoring'),
        'output': 'analysis/q3o/q3o_single_B_p020_c1.json',
        'routing_trace': 'analysis/q3o/q3o_routing_trace_B_p020_c1.json',
    }
    v['numeric_equivalence'] = {'status': status, 'checks': checks, 'all_checks_pass': all_ok,
        'reference_v13_sub_scores': REF,
        'observed': {'value': got, 'overall_0_5': q.get('overall_0_5'), 'overall_0_1': q.get('overall_0_1'),
                     'weight_sum': q.get('weight_sum'), 'generated_tokens': lm.get('generated_tokens'),
                     'prompt_tokens': lm.get('prompt_tokens'), 'finish_reason': lm.get('finish_reason'),
                     'audio_frames': lm.get('audio_frames'), 'input_samples': lm.get('input_samples'),
                     'input_audio_seconds': lm.get('input_audio_seconds'),
                     'feature_frames': lm.get('feature_frames')}}
    v['throughput'] = {'wall_seconds': wall, 'generated_tokens': gen, 'seconds_per_token': per_tok,
        'tok_per_s': lm.get('tok_per_s'), 'estimate_full384_hours_scaled_by_mean_tokens': est_hours,
        'note': 'extrapolation from this single 156-token / 121.5s-audio probe; H mean generated_tokens=304.56' }
    v['verdict'] = ('EXACT NUMERIC EQUIVALENCE on B_p020_c1 (all checks pass); 384 full run not started in this session. '
                    'Q3O stays 0/384 PENDING.') if all_ok else ('NUMERIC MISMATCH on the single probe; see checks. Q3O stays 0/384 PENDING.')
    json.dump(v, open(VER, 'w'), indent=1)
    print('[after-probe]', status, 'checks', json.dumps(checks), 'wall', wall, 'est_hours', est_hours)
    return 0 if all_ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
