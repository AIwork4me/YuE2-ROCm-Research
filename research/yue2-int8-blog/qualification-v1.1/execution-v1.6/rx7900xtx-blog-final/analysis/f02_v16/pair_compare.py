#!/usr/bin/env python3
"""F02 pair compare for v1.6 forced replays: strict canonical argmax top1 + tie-aware fields."""
from __future__ import annotations
import argparse, csv, datetime, json, math, time
from pathlib import Path
import numpy as np


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', type=Path, required=True)
    ap.add_argument('--cand', type=Path, required=True)
    ap.add_argument('--out-json', type=Path, required=True)
    ap.add_argument('--out-csv', type=Path, required=True)
    ap.add_argument('--label', default='compare')
    args = ap.parse_args()
    t0 = time.time()
    rm = json.loads((args.ref / 'worker_result.json').read_text())
    cm = json.loads((args.cand / 'worker_result.json').read_text())
    ref = np.load(args.ref / 'logits.npy', mmap_mode='r')
    cand = np.load(args.cand / 'logits.npy', mmap_mode='r')
    assert ref.shape == cand.shape, (ref.shape, cand.shape)
    n = int(ref.shape[0]); V = int(ref.shape[1])
    assert rm['sequence_sha256'] == cm['sequence_sha256'], 'sequence sha differs'
    assert rm['prefix_sha256'] == cm['prefix_sha256'], 'prefix sha differs'
    rtop = rm['top_rows']; ctop = cm['top_rows']
    assert len(rtop) == n and len(ctop) == n

    rows = []
    rels = []; maxabs = []; top1ok = []; top5s = []; margins_r = []; margins_c = []
    t1_val_equal = []
    first_nz = None; first_top1 = None; first_top1_toprows = None
    for i in range(n):
        a = np.asarray(ref[i], dtype=np.float32)
        b = np.asarray(cand[i], dtype=np.float32)
        d = b - a
        max_abs = float(np.abs(d).max())
        rel = float(np.sqrt(np.dot(d, d)) / max(np.sqrt(np.dot(a, a)), 1e-30))
        # strict canonical argmax: first index of max (np.argmax semantics)
        ia = int(np.argmax(a)); ib = int(np.argmax(b))
        va = float(a[ia]); vb = float(b[ib])
        m = int(ia == ib)
        # top2 margin from full row (largest minus second largest)
        pa = np.partition(a, V - 2)[V - 2:]; pb = np.partition(b, V - 2)[V - 2:]
        ma = float(pa.max() - pa.min()); mb = float(pb.max() - pb.min())
        if ma < 0: ma = 0.0
        if mb < 0: mb = 0.0
        r5 = rtop[i].get('top5_ids') or []; c5 = ctop[i].get('top5_ids') or []
        t5 = len(set(r5) & set(c5)) / 5.0 if r5 and c5 else 0.0
        rels.append(rel); maxabs.append(max_abs); top1ok.append(m); top5s.append(t5)
        margins_r.append(ma); margins_c.append(mb); t1_val_equal.append(bool(va == vb))
        if max_abs > 0 and first_nz is None: first_nz = i
        if not m and first_top1 is None: first_top1 = i
        if rtop[i]['top1'] != ctop[i]['top1'] and first_top1_toprows is None: first_top1_toprows = i
        rows.append({'index': i, 'phase': rtop[i].get('phase', ''), 'top1_match': m,
                     'top5_overlap': t5, 'ref_top1': ia, 'cand_top1': ib,
                     'ref_top1_val': va, 'cand_top1_val': vb,
                     'top1_val_equal': int(bool(va == vb)),
                     'ref_margin': ma, 'cand_margin': mb,
                     'max_abs_diff': max_abs, 'relative_l2': rel,
                     'toprows_ref_top1': int(rtop[i]['top1']), 'toprows_cand_top1': int(ctop[i]['top1']),
                     'toprows_top1_match': int(rtop[i]['top1'] == ctop[i]['top1'])})
        if i and i % 2000 == 0: print('step', i, flush=True)

    def summ(idx):
        ii = list(idx); rr = [rels[i] for i in ii]; aa = [maxabs[i] for i in ii]
        t1 = [top1ok[i] for i in ii]; t5 = [top5s[i] for i in ii]
        tr1 = [rows[i]['toprows_top1_match'] for i in ii]
        return {'n': len(ii),
                'top1_agreement': (sum(t1) / len(t1) if t1 else None),
                'top1_agreement_toprows_legacy': (sum(tr1) / len(tr1) if tr1 else None),
                'top5_overlap_mean': (float(np.mean(t5)) if t5 else None),
                'relative_l2_mean': (float(np.mean(rr)) if rr else None),
                'relative_l2_median': (float(np.median(rr)) if rr else None),
                'relative_l2_p95': (pct(rr, 95) if rr else None),
                'relative_l2_max': (max(rr) if rr else None),
                'max_abs_diff_max': (max(aa) if aa else None)}

    phases = {}
    for ph in ('abc', 'transition', 'semantic'):
        ii = [i for i, r in enumerate(rows) if r['phase'] == ph]
        if ii: phases[ph] = summ(ii)
    wins = []
    for st in range(0, n, 1024):
        ii = range(st, min(st + 1024, n)); w = summ(ii); w['start'] = st; w['end'] = min(st + 1024, n); wins.append(w)
    near = {}
    for th in (0.01, 0.1, 0.5, 1.0):
        ii = [i for i, m in enumerate(margins_r) if abs(m) < th]
        near[str(th)] = summ(ii) if ii else {'n': 0}
    near['all'] = summ(range(n))
    mism = [i for i in range(n) if not top1ok[i]]
    mism_detail = [rows[i] for i in mism[:100]]
    # tie audit
    tie_rows = [i for i in range(n) if top1ok[i] == 0 and t1_val_equal[i]]
    out = {'schema': 'yue2-v16-forced-replay-compare/2', 'label': args.label,
           'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'ref_dir': str(args.ref), 'cand_dir': str(args.cand),
           'ref_arm': rm.get('arm'), 'cand_arm': cm.get('arm'),
           'sequence_sha256': rm['sequence_sha256'], 'prefix_sha256': rm['prefix_sha256'],
           'sequence_sha256_equal': rm['sequence_sha256'] == cm['sequence_sha256'],
           'prefix_sha256_equal': rm['prefix_sha256'] == cm['prefix_sha256'],
           'steps': n, 'vocab': V, 'first_nonzero_logit_diff': first_nz,
           'first_top1_divergence': first_top1,
           'first_top1_divergence_toprows_legacy': first_top1_toprows,
           'summary': summ(range(n)), 'phases': phases, 'context_windows_1024': wins, 'near_tie': near,
           'top1_mismatch_count': len(mism), 'top1_mismatch_first10': mism[:10], 'top1_mismatch_sample': mism_detail,
           'top_rows_top1_mismatch_count': int(sum(1 for r in rows if not r['toprows_top1_match'])),
           'top1_max_value_equal_count': int(sum(t1_val_equal)),
           'top1_max_value_equal_but_argmax_index_diff': len(tie_rows),
           'tie_mismatch_first10': tie_rows[:10],
           'greedy_sequence_equal': rm.get('greedy_sequence_sha256') == cm.get('greedy_sequence_sha256'),
           'ref_worker_median_s': rm.get('step_time_median_s'), 'cand_worker_median_s': cm.get('step_time_median_s'),
           'thresholds': {'top1_agreement_min': 0.99, 'relative_l2_max': 0.01},
           'verdict': {'top1_ok': (sum(top1ok) / n) >= 0.99, 'relative_l2_ok': max(rels) <= 0.01},
           'ref_margin_stats': {'mean': float(np.mean(margins_r)), 'median': float(np.median(margins_r)), 'min': float(min(margins_r)), 'zero_count': int(sum(1 for x in margins_r if x == 0))},
           'cand_margin_stats': {'mean': float(np.mean(margins_c)), 'median': float(np.median(margins_c)), 'min': float(min(margins_c)), 'zero_count': int(sum(1 for x in margins_c if x == 0))},
           'elapsed_s': round(time.time() - t0, 2)}
    out['verdict']['PASS'] = bool(out['verdict']['top1_ok'] and out['verdict']['relative_l2_ok'])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + '\n')
    with args.out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: out[k] for k in ('label', 'steps', 'first_nonzero_logit_diff', 'first_top1_divergence',
                                          'first_top1_divergence_toprows_legacy', 'top1_mismatch_count', 'summary', 'verdict', 'elapsed_s')}, indent=3))


if __name__ == '__main__':
    main()
