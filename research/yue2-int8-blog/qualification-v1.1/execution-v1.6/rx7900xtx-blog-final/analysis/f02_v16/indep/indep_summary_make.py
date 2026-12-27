#!/usr/bin/env python3
"""F02 independent trajectory validation summary aggregator."""
from __future__ import annotations
import json
from pathlib import Path

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
I = F / 'analysis' / 'f02_v16' / 'indep'
SLOTS = ['B_p185_c1', 'B_p042_c0', 'B_p090_c0']


def main():
    hashes = json.loads((I / 'trajectory_hashes.json').read_text())
    out = {'schema': 'yue2-v16-f02-independent-validation-summary/1', 'slots': {}}
    for slot in SLOTS:
        d = I / slot; h = hashes[slot]
        r = {'steps_expected': h['steps'], 'seq_sha256_expected': h['seq_sha256'],
             'prefix_sha256_expected': h['prefix_sha256'], 'arms': {}}
        for arm in ('R', 'B0', 'B1'):
            w = d / arm / 'worker_result.json'
            if not w.is_file(): continue
            m = json.loads(w.read_text())
            r['arms'][arm] = {'steps': m.get('sequence_tokens'), 'sequence_sha256': m.get('sequence_sha256'),
                              'prefix_sha256': m.get('prefix_sha256'), 'seq_sha_ok': m.get('sequence_sha256') == h['seq_sha256'],
                              'prefix_ok': m.get('prefix_sha256') == h['prefix_sha256'],
                              'step_time_median_s': m.get('step_time_median_s'), 'load_seconds': m.get('load_seconds')}
        for pair, cf in [('R_vs_B1', 'compare_R_B1.json'), ('R_vs_B0', 'compare_R_B0.json'), ('B0_vs_B1', 'compare_B0_B1.json')]:
            p = d / cf
            if not p.is_file(): continue
            c = json.loads(p.read_text()); s = c['summary']
            tie = c.get('top1_max_value_equal_but_argmax_index_diff', 0)
            n = c['steps']; mm = c['top1_mismatch_count']
            r[pair] = {'n': n, 'top1_agreement': s['top1_agreement'], 'top1_mismatch_count': mm,
                        'top1_agreement_toprows_legacy': s.get('top1_agreement_toprows_legacy'),
                        'top1_max_value_equal_count': c.get('top1_max_value_equal_count'),
                        'tie_mismatch_count': tie,
                        'tie_aware_top1_agreement': (n - (mm - tie)) / n,
                        'top5_overlap_mean': s['top5_overlap_mean'],
                        'relative_l2_mean': s['relative_l2_mean'], 'relative_l2_median': s['relative_l2_median'],
                        'relative_l2_p95': s['relative_l2_p95'], 'relative_l2_max': s['relative_l2_max'],
                        'max_abs_diff_max': s['max_abs_diff_max'],
                        'first_nonzero_logit_diff': c['first_nonzero_logit_diff'],
                        'first_top1_divergence': c['first_top1_divergence'],
                        'first_top1_divergence_toprows_legacy': c.get('first_top1_divergence_toprows_legacy'),
                        'verdict': c['verdict'], 'ref_margin_stats': c.get('ref_margin_stats'),
                        'cand_margin_stats': c.get('cand_margin_stats'),
                        'sequence_sha256_equal': c['sequence_sha256_equal'], 'prefix_sha256_equal': c['prefix_sha256_equal']}
            if 'phases' in c: r[pair]['phases'] = c['phases']
        shp = d / 'logits_sha256.json'
        if shp.is_file():
            sh = json.loads(shp.read_text()); r['logits_sha256'] = sh
        out['slots'][slot] = r
    (I / 'indep_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    for s in SLOTS:
        r = out['slots'][s]
        print('===', s, r['steps_expected'], 'arms', sorted(r['arms']), 'pairs', [k for k in r if k in ('R_vs_B1','R_vs_B0','B0_vs_B1')])
        for k in ('R_vs_B1','R_vs_B0','B0_vs_B1'):
            if k in r: print(' ', k, {kk: r[k][kk] for kk in ('top1_agreement','relative_l2_max','max_abs_diff_max','first_top1_divergence','tie_mismatch_count','tie_aware_top1_agreement','verdict')})


if __name__ == '__main__':
    main()
