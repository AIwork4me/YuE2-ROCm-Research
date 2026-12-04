#!/usr/bin/env python3
"""RC7.4-X SONG-04 final analysis: D0/D4 target-duration hit rates + costs."""
from __future__ import annotations

import json
import statistics as st
import glob
from pathlib import Path

OUT = Path('/data/yue2/overnight/rc74-x/song04_ab')
PLAN = json.loads((OUT / 'experiment_plan.json').read_text())


def attempts():
    rows = []
    for d in sorted(OUT.glob('t*_a*_s*')):
        rj = d / 'candidate_0' / 'result.json'
        if not rj.is_file():
            continue
        try:
            r = json.loads(rj.read_text())
        except Exception:
            continue
        sem = r.get('timing', {}).get('semantic', {})
        slot = d.name.rsplit('_a', 1)[0]
        att = int(d.name.split('_a')[1].split('_')[0])
        rows.append(dict(slot=slot, attempt=att, seed=int(d.name.split('_s')[1]),
                         status=r.get('status'), duration=r.get('audio_seconds'),
                         tokens=sem.get('output_tokens'), eos=sem.get('eos'),
                         truncated=sem.get('truncated'),
                         wall=None))
    return rows


def main():
    rows = attempts()
    targets = {t['target']: t for t in PLAN['targets']}
    csv = [['slot', 'target', 'tol', 'attempt', 'seed', 'duration_s', 'tokens',
            'natural_eos', 'hit']]
    by_slot = {}
    for r in rows:
        tgt = int(r['slot'].split('_')[0][1:])
        tol = targets[tgt]['tol']
        hit = (r['duration'] is not None and r['eos']
               and abs(r['duration'] - tgt) <= tol)
        r['hit'] = hit
        csv.append([r['slot'], tgt, tol, r['attempt'], r['seed'],
                    round(r['duration'], 1) if r['duration'] else None,
                    r['tokens'], r['eos'], hit])
        by_slot.setdefault(r['slot'], []).append(r)
    (OUT / 'TARGET_DURATION_AB_RESULTS.csv').write_text(
        '\n'.join(','.join(str(x) for x in row) for row in csv))

    report = {'schema': 'rc74x-song04-final/1', 'targets': {}}
    for t in PLAN['targets']:
        tgt, tol = t['target'], t['tol']
        slots = [s for s in by_slot if s.startswith(f"t{tgt}_")]
        first, last, anyhit, costs, durs = [], [], [], [], []
        for s in slots:
            atts = sorted(by_slot[s], key=lambda r: r['attempt'])
            first.append(atts[0]['hit'])
            last.append(atts[-1]['hit'])
            anyhit.append(any(a['hit'] for a in atts))
            costs.append(len(atts))
            durs.append(atts[-1]['duration'])
        n = len(slots)
        report['targets'][f"{tgt}s"] = {
            'n_slots': n, 'tolerance': tol,
            'first_attempt_hit_rate': sum(first) / n if n else None,
            'final_attempt_hit_rate': sum(last) / n if n else None,
            'stop_on_hit_rate': sum(anyhit) / n if n else None,
            'mean_attempts_per_slot': st.mean(costs) if costs else None,
            'mean_final_duration_s': st.mean(durs) if durs else None,
            'stdev_final_duration_s': st.stdev(durs) if len(durs) > 1 else None,
            'all_natural_eos': all(r['eos'] for r in rows if r['slot'].startswith(f"t{tgt}_")),
        }
    (OUT / 'SONG04_FINAL.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    # generation cost from receipts
    infl = []
    for f in glob.glob(str(OUT / 'receipts/receipt_*.json')):
        d = json.loads(open(f).read())
        if d.get('server_inference_time_s'):
            infl.append(d['server_inference_time_s'])
    if infl:
        report['server_inference_seconds'] = {
            'n': len(infl), 'mean': st.mean(infl), 'total': sum(infl)}
        (OUT / 'SONG04_FINAL.json').write_text(json.dumps(report, indent=1))
        print('server inference: n=%d mean=%.1fs total=%.0fs' % (len(infl), st.mean(infl), sum(infl)))


if __name__ == '__main__':
    main()
