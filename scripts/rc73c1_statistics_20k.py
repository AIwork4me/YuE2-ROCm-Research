#!/usr/bin/env python3
"""RC7.3-C.1 C11 extension — 20k+ iteration bootstrap confirmation.

Mission B02 requires >= 20,000 resamples for the corrected two-sided 95%
percentile bootstrap. The pre-registered C11 analysis used 10,000 (the
historical iteration count, kept for bit-exact historical replay). This
companion run NEVER replaces the pre-registered artifact: it imports the
versioned module's own loaders to rebuild the identical delta vectors,
re-verifies every frozen aggregate, then re-runs the corrected percentile
bootstrap at 20,000 and 100,000 iterations (same seed, same algorithm) and
reports interval stability (Monte-Carlo convergence of the quantile
estimates).

Fail-closed: any frozen-aggregate mismatch aborts with a nonzero exit.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rc73c1_statistics as S  # noqa: E402

MAN = Path('/data/yue2/rc71/eval_full/rc7_1_selected_192_manifest.json')
Q3O_LEG = Path('/data/yue2/rc71/eval_full/q3o')
Q3O_COR = Path('/data/yue2/rc72/q3o_corrected')
PER_ROWS = Path('/data/yue2/rc71/eval_full/per_full/rows.jsonl')
PER_RC51 = Path('/tmp/opencode/rc6.1-audit/reports/w79000_rc5/rc5_1'
                '/07_PER_BEFORE_AFTER.csv')
PER_RC51 = Path('/tmp/opencode/rc6.1-audit/reports/w7900_rc5/rc5_1'
                '/07_PER_BEFORE_AFTER.csv')
OUT = Path('/data/yue2/rc73_c1/C11_results/'
           'C11_BOOTSTRAP_20K_CONFIRMATION.json')


def q3o_deltas():
    ids = S.load_selected(MAN)
    a = S.q3o_scores(Q3O_LEG, ids)
    b = S.q3o_scores(Q3O_COR, ids)
    if round(statistics.mean(a.values()), 6) != S.Q3O_FROZEN['legacy_mean']:
        raise SystemExit('FROZEN MISMATCH: legacy mean')
    if round(statistics.mean(b.values()), 6) != S.Q3O_FROZEN['corrected_mean']:
        raise SystemExit('FROZEN MISMATCH: corrected mean')
    return [b[i] - a[i] for i in ids]


def per_deltas():
    b_rows = {}
    with PER_ROWS.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                b_rows[r['id']] = r
    a = S.load_per_a(PER_RC51)
    if set(a) != set(b_rows):
        raise SystemExit('FROZEN MISMATCH: candidate ID sets differ')
    deltas = []
    for p in range(192):
        cs = sorted(c for c in a if c.startswith(f'wsb_{p:03d}_'))
        sel_a_val = min(a[c] for c in cs)
        cid_b = S.official_select(b_rows, p)
        sel_b_val = float(b_rows[cid_b]['per'])
        deltas.append(sel_a_val - sel_b_val)
    if abs(statistics.mean(deltas) - (-0.001223400087161055)) > 1e-9:
        raise SystemExit(f'FROZEN MISMATCH: PER mean delta {statistics.mean(deltas)}')
    return deltas


def run(deltas, n_boot, seed):
    boots = S.historical_bootstrap(deltas, n_boot, seed)
    corrected = [S.percentile_linear(boots, q) for q in S.QUANTILES]
    return {
        'n_boot': n_boot, 'seed': seed,
        'ci95_percentile': [round(x, 9) for x in corrected],
        'bootstrap_mean': statistics.mean(boots),
        'bootstrap_std': statistics.stdev(boots),
        'fraction_below_zero': sum(1 for b in boots if b < 0) / n_boot,
    }


def main() -> int:
    out = {}
    qd = q3o_deltas()
    out['q3o'] = {
        'mean_delta': statistics.mean(qd),
        'runs': [run(qd, n, S.SEED) for n in (10_000, 20_000, 100_000)],
    }
    pd_ = per_deltas()
    out['per'] = {
        'mean_delta': statistics.mean(pd_),
        'runs': [run(pd_, n, S.SEED) for n in (10_000, 20_000, 100_000)],
    }
    # stability verdict: 20k and 100k intervals within Monte-Carlo tolerance
    def stable(task):
        r = out[task]['runs']
        w20, w100 = r[1]['ci95_percentile'], r[2]['ci95_percentile']
        return max(abs(a - b) for a, b in zip(w20, w100))
    out['stability'] = {
        'q3o_20k_vs_100k_max_abs_diff': stable('q3o'),
        'per_20k_vs_100k_max_abs_diff': stable('per'),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out['stability'], indent=1))
    for task in ('q3o', 'per'):
        for r in out[task]['runs']:
            print(f"{task} n_boot={r['n_boot']:>6} CI95={r['ci95_percentile']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
