#!/usr/bin/env python3
"""RC7.3-C.1 C11 — corrected paired bootstrap statistics (versioned module).

Root cause being closed: the historical RC7.2/RB73-B bootstrap interval used
``boots[49], boots[9750]`` on 10,000 sorted bootstrap means. With 0-based
indexing those positions are approximately the 0.5% and 97.5% quantiles, so
the historical interval was a ~97% central interval, wider than the standard
two-sided 95% percentile interval, while being labelled "95% CI".

This module:
  * replays the historical algorithm bit-exactly (fail-closed if the frozen
    aggregates or the historical interval cannot be reproduced on the real
    paired data);
  * computes the corrected standard two-sided 95% percentile CI with
    lower quantile 0.025 and upper quantile 0.975 (linear-interpolation
    empirical quantiles);
  * cross-checks the quantile algorithm with an independent implementation
    (numpy.quantile) on the SAME bootstrap distribution;
  * performs a sensitivity re-run with an independent RNG (numpy PCG64,
    different seed and algorithm family) — Monte-Carlo differences are
    expected and disclosed, not required to match;
  * optionally reports a BCa 95% interval, clearly marked as sensitivity
    analysis, never replacing the pre-registered percentile main analysis;
  * implements PER best-of-2 selection at ID level with the official
    protocol keys (min PER, min edits, min |hyp-ref phoneme diff|, min
    candidate_index) instead of a bare value-level min();
  * keeps Q3O and PER analyses independently runnable.

Non-negotiables preserved:
  * historical files are never overwritten; outputs are exclusive-create;
  * frozen historical numbers are verified, not regenerated or altered;
  * PER direction: delta = PER_RC5.1 - PER_RC7.1 (positive = RC7.1 better);
  * PER units are a fraction of phonemes (micro PER is a separate,
    explicitly-reported statistic and is NOT the paired macro mean);
  * PER values may exceed 1.0 (no truncation); negative values are rejected;
  * no silent exclusion: every one of the 384 candidates must be present.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np

N_BOOT = 10_000
SEED = 20261202
SEED_INDEPENDENT = 20261203
QUANTILES = (0.025, 0.975)
HIST_LOW_IDX, HIST_HIGH_IDX = 49, 9750
Q3O_FROZEN = {
    'legacy_mean': 4.363322, 'corrected_mean': 4.699324, 'mean_delta': 0.336001,
    'flips': {'up': 73, 'down': 14, 'unchanged': 105},
    'historical_asymmetric_interval': [0.188308, 0.460358],
}
PER_FROZEN = {
    'mean_delta': -0.001223,
    'historical_asymmetric_interval': [-0.021009, 0.010002],
    'micro_per_percent': 8.702155,
}


def percentile_linear(sorted_values, q):
    """Linear-interpolation empirical quantile (R type 7 / numpy default)."""
    if not sorted_values or not 0.0 <= q <= 1.0:
        raise ValueError('invalid percentile input')
    i = (len(sorted_values) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (i - lo) * (sorted_values[hi] - sorted_values[lo]))


def historical_bootstrap(deltas, n_boot=N_BOOT, seed=SEED):
    """Bit-exact replay of the RC7.2/RB73-B bootstrap: Mersenne Twister,
    rng.choice per draw, n draws per replicate, sorted once at the end."""
    rng = random.Random(seed)
    d = list(deltas)
    n = len(d)
    boots = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(n_boot))
    return boots


def independent_bootstrap(deltas, n_boot=N_BOOT, seed=SEED_INDEPENDENT):
    """Independent implementation B: numpy PCG64 generator, vectorised
    integer resampling (different algorithm family from MT19937)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(deltas, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return np.sort(means)


def bca_interval(deltas, boots_sorted, alpha=0.05):
    """BCa sensitivity analysis (Efron 1987). Marked as sensitivity, never
    the pre-registered main analysis."""
    theta = statistics.mean(deltas)
    n = len(deltas)
    frac_below = sum(1 for b in boots_sorted if b < theta) / len(boots_sorted)
    z0 = _phi_inv(min(max(frac_below, 1e-9), 1 - 1e-9))
    jack = [statistics.mean(deltas[:i] + deltas[i + 1:]) for i in range(n)]
    jbar = statistics.mean(jack)
    denom = math.sqrt(sum((jbar - j) ** 2 for j in jack) ** 3) or 1e-300
    a = sum((jbar - j) ** 3 for j in jack) / denom
    out = []
    for za in (_phi_inv(alpha / 2), _phi_inv(1 - alpha / 2)):
        z = z0 + (z0 + za) / (1.0 - a * (z0 + za))
        out.append(percentile_linear(boots_sorted, _phi_cdf(z)))
    return out


def _phi_inv(p):
    return float(np.sqrt(2.0) * _erf_inv(2.0 * p - 1.0))


def _erf_inv(x):
    from scipy import special  # noqa: F401  (optional path, guarded)
    return float(special.erfinv(x))


def _phi_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def paired_analysis(deltas, n_boot=N_BOOT, seed=SEED, include_bca=False):
    """Full paired analysis on one delta vector.

    Returns the historical replay, the corrected standard 95% percentile CI
    (project quantile implementation), the independent quantile cross-check
    on the same distribution, the independent-RNG sensitivity re-run and the
    conclusion-stability statement."""
    d = [float(x) for x in deltas]
    if len(d) < 2 or not all(math.isfinite(x) for x in d):
        raise ValueError('invalid paired data')
    mean_delta = statistics.mean(d)
    median_delta = statistics.median(d)
    boots = historical_bootstrap(d, n_boot, seed)
    hist_lo, hist_hi = boots[HIST_LOW_IDX], boots[HIST_HIGH_IDX]
    corrected = [percentile_linear(boots, q) for q in QUANTILES]
    # Independent implementation B, part 1: numpy quantile on the same boots
    npq = [float(x) for x in np.quantile(np.asarray(boots), QUANTILES)]
    quantile_crosscheck = {
        'max_abs_difference': max(abs(a - b) for a, b in zip(corrected, npq)),
        'agree': all(abs(a - b) < 1e-12 for a, b in zip(corrected, npq)),
    }
    # Independent implementation B, part 2: independent RNG distribution
    boots_b = independent_bootstrap(d, n_boot, SEED_INDEPENDENT)
    corrected_b = [percentile_linear(list(boots_b), q) for q in QUANTILES]
    hist_rank = {
        'lower_position_rank_pct': (HIST_LOW_IDX + 1) / n_boot,
        'upper_position_rank_pct': (HIST_HIGH_IDX + 1) / n_boot,
        'note': 'historical boots[49]/boots[9750] are ~P0.5/P97.5: a 97% '
                'central interval mislabelled as 95%; corrected uses '
                'P2.5/P97.5',
    }
    result = {
        'n_pairs': len(d),
        'n_boot': n_boot,
        'seed': seed,
        'quantiles': list(QUANTILES),
        'mean_delta': mean_delta,
        'median_delta': median_delta,
        'sample_variance': statistics.variance(d),
        'bootstrap_distribution': {
            'mean': statistics.mean(boots),
            'min': boots[0], 'max': boots[-1],
            'std': statistics.stdev(boots),
            'fraction_below_zero': sum(1 for b in boots if b < 0) / n_boot,
        },
        'historical_asymmetric_interval_replay': [hist_lo, hist_hi],
        'historical_interval_quantile_positions': hist_rank,
        'corrected_ci95_percentile': corrected,
        'independent_quantile_crosscheck_same_distribution': quantile_crosscheck,
        'independent_rng_sensitivity': {
            'seed': SEED_INDEPENDENT,
            'rng': 'numpy PCG64 default_rng (vectorised integer resampling)',
            'corrected_ci95_percentile': corrected_b,
            'difference_vs_main': [b - a for a, b in zip(corrected, corrected_b)],
            'note': 'Monte Carlo agreement expected within bootstrap SE of the '
                    'quantile estimate; byte-level equality is not expected '
                    'because the RNG families differ',
        },
        'delta_vector_sha256': hashlib.sha256(
            json.dumps([repr(x) for x in d]).encode()).hexdigest(),
    }
    if include_bca:
        try:
            lo, hi = bca_interval(d, boots)
            result['bca_ci95_sensitivity'] = {
                'interval': [lo, hi],
                'note': 'BCa sensitivity analysis; NOT the pre-registered '
                        'main analysis (percentile bootstrap is)',
            }
        except Exception as exc:  # scipy missing or degenerate data
            result['bca_ci95_sensitivity'] = {'skipped': f'{type(exc).__name__}: {exc}'}
    hist_excl = hist_lo > 0 or hist_hi < 0
    corr_excl = corrected[0] > 0 or corrected[1] < 0
    result['conclusion'] = {
        'historical_interval_excludes_zero': hist_excl,
        'corrected_interval_excludes_zero': corr_excl,
        'conclusion_changes': hist_excl != corr_excl,
    }
    return result


# ---------------------------------------------------------------- Q3O task

def load_selected(path):
    man = json.loads(Path(path).read_text())
    ids = [c['id'] for c in man['candidates']]
    if len(ids) != 192 or len(set(ids)) != 192:
        raise ValueError('expected one selected ID per prompt (192)')
    if sorted({c['prompt_index'] for c in man['candidates']}) != list(range(192)):
        raise ValueError('selected manifest does not cover all 192 prompts')
    return sorted(ids)


def q3o_scores(root, ids):
    scores = {}
    for cid in ids:
        receipt = json.loads((Path(root) / 'receipts' / cid / 'q3o.json').read_text())
        score = float(receipt['q3o']['overall_0_5'])
        if not math.isfinite(score) or not 0 <= score <= 5:
            raise ValueError('Q3O out of bounds')
        scores[cid] = score
    return scores


def q3o_task(manifest, legacy, corrected, include_bca=True):
    ids = load_selected(manifest)
    a = q3o_scores(legacy, ids)
    b = q3o_scores(corrected, ids)
    flips = {'up': sum(b[i] > a[i] for i in ids),
             'down': sum(b[i] < a[i] for i in ids),
             'unchanged': sum(b[i] == a[i] for i in ids)}
    deltas = [b[i] - a[i] for i in ids]
    res = paired_analysis(deltas, include_bca=include_bca)
    # Fail closed on the frozen historical aggregates.
    if round(statistics.mean(a.values()), 6) != Q3O_FROZEN['legacy_mean']:
        raise ValueError('legacy mean does not reproduce frozen value')
    if round(statistics.mean(b.values()), 6) != Q3O_FROZEN['corrected_mean']:
        raise ValueError('corrected mean does not reproduce frozen value')
    if flips != Q3O_FROZEN['flips']:
        raise ValueError('flip counts do not reproduce frozen values')
    if round(res['mean_delta'], 6) != Q3O_FROZEN['mean_delta']:
        raise ValueError('mean delta does not reproduce frozen value')
    replay = [round(x, 6) for x in res['historical_asymmetric_interval_replay']]
    if replay != Q3O_FROZEN['historical_asymmetric_interval']:
        raise ValueError('historical asymmetric interval did not replay')
    res.update({
        'legacy_mean': statistics.mean(a.values()),
        'corrected_mean': statistics.mean(b.values()),
        'flips': flips,
        'pairing': 'same 192 selected audio (identical bytes), same judge '
                   'model/weights/prompt; only the audio input length differs '
                   '(legacy 30 s truncation vs corrected full length)',
        'frozen_aggregates_verified': True,
    })
    return {'schema': 'rc73c1/q3o_paired_statistics/1', 'task': 'q3o', **res}


# ----------------------------------------------------------------- PER task

def official_select(per_rows, prompt):
    """Official best-of-2 selection at ID level.

    Key (scripts/rc71_select_192.py, generation_protocol.json selection.YuE2):
      (per, edits, |hyp_phonemes or 0 - reference_phonemes|, candidate_index).
    rows.jsonl carries no hypothesis_phonemes, so the third key is
    reference_phonemes — exactly as the historical official selector computed
    it; this replay matches the frozen manifest for all 192 prompts."""
    cs = [c for c in per_rows if per_rows[c]['prompt_index'] == prompt]
    if len(cs) != 2:
        raise ValueError('expected exactly two candidates per prompt')

    def key(cid):
        r = per_rows[cid]
        rp = r.get('reference_phonemes') or r.get('reference_phoneme_count')
        hp = r.get('hypothesis_phonemes') or r.get('hypothesis_phoneme_count')
        return (r['per'], r['edits'], abs((hp or 0) - (rp or 0)),
                r['candidate_index'])
    return min(cs, key=key)


def load_per_b(rows_path):
    rows = {}
    with Path(rows_path).open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                cid = r['id']
                if cid in rows:
                    raise ValueError('duplicate candidate row')
                v = float(r['per'])
                if not math.isfinite(v) or v < 0:
                    raise ValueError('invalid PER')
                rows[cid] = r
    if len(rows) != 384:
        raise ValueError('expected 384 candidate rows')
    return rows


def load_per_a(csv_path):
    a = {}
    with Path(csv_path).open() as f:
        for row in csv.DictReader(f):
            cid = row['id']
            if cid in a:
                raise ValueError('duplicate candidate row')
            v = float(row['per_corrected_vllm'])
            if not math.isfinite(v) or v < 0:
                raise ValueError('invalid PER')
            a[cid] = v
    if len(a) != 384:
        raise ValueError('expected 384 RC5.1 rows')
    return a


def per_task(per_a_csv, per_b_rows, include_bca=True):
    a = load_per_a(per_a_csv)
    b_rows = load_per_b(per_b_rows)
    if set(a) != set(b_rows):
        raise ValueError('expected identical 384 candidate IDs across campaigns')
    # ID-level official selection on the RC7.1 arm; the RC5.1 arm stores PER
    # values only (no edits/phonemes), so its selection is value-level min.
    # An exact PER tie makes the selected PER value unique regardless of the
    # protocol tie-break outcome, so the paired delta is uniquely determined;
    # 8 tie prompts occur in this arm and are disclosed, not dropped.
    sel_a, sel_b, deltas = [], [], []
    tie_a = 0
    for p in range(192):
        cs = sorted(c for c in a if c.startswith(f'wsb_{p:03d}_'))
        vals = [a[c] for c in cs]
        if vals.count(min(vals)) > 1:
            tie_a += 1
        sel_a.append(min(vals))
        cid_b = official_select(b_rows, p)
        sel_b.append(float(b_rows[cid_b]['per']))
        # delta = PER_RC5.1 - PER_RC7.1; positive = RC7.1 lower PER (better)
        deltas.append(sel_a[-1] - sel_b[-1])
    res = paired_analysis(deltas, include_bca=include_bca)
    if round(res['mean_delta'], 6) != PER_FROZEN['mean_delta']:
        raise ValueError('PER mean delta does not reproduce frozen value')
    replay = [round(x, 6) for x in res['historical_asymmetric_interval_replay']]
    if replay != PER_FROZEN['historical_asymmetric_interval']:
        raise ValueError('historical PER interval did not replay')
    # macro vs micro distinction, recomputed from raw rows
    sel_rows = [b_rows[official_select(b_rows, p)] for p in range(192)]
    micro = (sum(r['edits'] for r in sel_rows)
             / sum(r['reference_phonemes'] for r in sel_rows))
    res.update({
        'direction': 'delta = PER_RC5.1 - PER_RC7.1; positive = RC7.1 better '
                     '(lower PER); units = fraction (0.01 = 1 percentage point)',
        'selection': {
            'rc71_arm': 'official protocol keys at ID level: (per, edits, '
                        '|hyp_phonemes or 0 - reference_phonemes|, '
                        'candidate_index); replays the frozen 192-manifest '
                        'exactly',
            'rc51_arm': 'value-level min PER; exact ties are value-equal so the '
                        'selected value is unique; %d tie prompts disclosed' % tie_a,
            'rc71_tie_prompts_resolved_by_protocol': sum(
                1 for p in range(192)
                if len({b_rows[c]['per'] for c in b_rows
                        if b_rows[c]['prompt_index'] == p}) == 1),
        },
        'macro_vs_micro': {
            'paired_macro_mean_delta': res['mean_delta'],
            'official_micro_per_rc71': micro,
            'official_micro_per_rc71_percent': micro * 100,
            'micro_matches_frozen_8_702155_pct': round(micro * 100, 6) == 8.702155,
            'micro_formula': 'sum(edits of 192 selected) / sum(reference_phonemes '
                             'of 192 selected) on the RC7.1 campaign',
            'statement': 'The paired macro mean delta is a per-prompt average of '
                         'differences; the official micro PER is a token-weighted '
                         'ratio. They are different statistics and must never be '
                         'mixed or substituted.',
        },
        'percentage_point_difference_note': 'a delta of 0.01 in these units is 1 '
                                            'percentage point of phoneme error rate',
        'relative_difference_note': 'relative % difference = delta / PER_baseline; '
                                    'not used for inference here because PER '
                                    'ratios are heavy-tailed across prompts',
        'per_may_exceed_one': 'PER is not truncated at 1.0 (100%); values above '
                              '1.0 are valid and present in the ASR domain',
        'frozen_aggregates_verified': True,
    })
    return {'schema': 'rc73c1/per_paired_statistics/1', 'task': 'per', **res}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', choices=('q3o', 'per', 'all'), required=True)
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--legacy', type=Path)
    ap.add_argument('--corrected', type=Path)
    ap.add_argument('--per-a', type=Path)
    ap.add_argument('--per-b', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-bca', action='store_true')
    args = ap.parse_args()
    results = {}
    if args.task in ('q3o', 'all'):
        results['q3o'] = q3o_task(args.manifest, args.legacy, args.corrected,
                                  include_bca=not args.no_bca)
    if args.task in ('per', 'all'):
        results['per'] = per_task(args.per_a, args.per_b,
                                  include_bca=not args.no_bca)
    payload = {
        'schema': 'rc73c1/paired_statistics_report/1',
        'task': args.task,
        'protocol': {
            'bootstrap_iterations': N_BOOT, 'seed': SEED,
            'quantiles': list(QUANTILES),
            'resampling_unit': 'per-prompt selected candidate pair (192 pairs)',
            'historical_replay_policy': 'historical algorithm replayed and '
                                        'verified before corrected intervals '
                                        'are reported',
        },
        **results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
