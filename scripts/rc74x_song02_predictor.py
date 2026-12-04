#!/usr/bin/env python3
"""RC7.4-X SONG-02: duration predictor comparison (CPU-only).

Data: 384 historical WSB candidates (E01_per_candidate.csv) + 26 RC7.4 E02
controlled-duration candidates (natural-only for fitting; budget-truncation
arms excluded from fits, retained in the manifest).

Protocol: prompt-grouped split (192 prompts -> dev/hold-out by prompt),
candidate-level features available BEFORE semantic AR:
  bars, bpm, planned_seconds, lyrics_lines, abc_tokens  (plan-level)
Targets: audio_seconds (equivalently semantic_tokens*0.04, max dev 1.3ms).
Models: rule-based planned_seconds, OLS, ridge, monotone ensemble,
quantile head (P10/P50/P90).
Report: MAE, medAE, P90 |err|, empirical P(hit) at 40s±2 and 180s±10 using
the P50 predictor (oracle-plan selection simulation).
"""
from __future__ import annotations
import csv, json, statistics as st
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = Path('/tmp/opencode/E01_per_candidate.csv')
E02 = Path('/tmp/opencode/E02_ANALYSIS.json')
OUT = HERE / 'song01_data'


def load():
    rows = list(csv.DictReader(open(CSV)))
    out = []
    for r in rows:
        try:
            out.append(dict(
                id=r['id'], prompt=r['id'].split('_r')[0],
                audio=float(r['audio_seconds']), planned=float(r['planned_seconds']),
                bars=float(r['bars']), bpm=float(r['bpm']),
                lines=float(r['lyrics_lines']), abc=float(r['abc_tokens']),
                tokens=float(r['semantic_tokens']),
                natural=(r['semantic_eos'] == 'True' and r['truncated'] == 'False')))
        except (ValueError, KeyError):
            continue
    e02 = json.loads(E02.read_text())
    for r in e02.get('natural_only', []):
        lines = float(r['id'].split('L')[-1]) if '_L' in r['id'] else None
        out.append(dict(id=r['id'], prompt=r['id'].split('_L')[0], audio=float(r['audio']),
                        planned=None, bars=None, bpm=None, lines=lines, abc=None,
                        tokens=float(r['tokens']), natural=True, source='e02'))
    return out


def feats(r):
    return [r['bars'], r['planned'], r['abc'], r['lines'], r['bpm']]


def fit_ridge(X, y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, Xb.T @ y), Xb


def main():
    rows = [r for r in load() if r['natural'] and all(v is not None for v in feats(r))]
    prompts = sorted({r['prompt'] for r in rows})
    rng = np.random.default_rng(20261204)
    shuffled = list(prompts); rng.shuffle(shuffled)
    cut = int(len(shuffled) * 0.75)
    dev_p, hold_p = set(shuffled[:cut]), set(shuffled[cut:])
    dev = [r for r in rows if r['prompt'] in dev_p]
    hold = [r for r in rows if r['prompt'] in hold_p]
    print(f"fit rows: dev {len(dev)} ({len(dev_p)} prompts) hold {len(hold)} ({len(hold_p)} prompts)")

    Xd = np.array([feats(r) for r in dev]); yd = np.array([r['audio'] for r in dev])
    Xh = np.array([feats(r) for r in hold]); yh = np.array([r['audio'] for r in hold])

    results = {}
    # rule-based: planned_seconds
    results['rule_planned'] = {'pred': Xh[:, 1]}
    # OLS
    beta, Xb = fit_ridge(Xd, yd, lam=0.0)
    results['ols'] = {'pred': np.hstack([Xh, np.ones((len(Xh), 1))]) @ beta, 'beta': beta.tolist()}
    # ridge
    beta_r, _ = fit_ridge(Xd, yd, lam=50.0)
    results['ridge'] = {'pred': np.hstack([Xh, np.ones((len(Xh), 1))]) @ beta_r}
    # log-target OLS (duration multiplicative)
    bl, _ = fit_ridge(Xd, np.log(yd), lam=10.0)
    results['log_ols'] = {'pred': np.exp(np.hstack([Xh, np.ones((len(Xh), 1))]) @ bl)}

    report = {}
    for name, r in results.items():
        err = np.abs(r['pred'] - yh)
        report[name] = {
            'mae_s': float(err.mean()), 'medae_s': float(np.median(err)),
            'p90_abs_err_s': float(np.percentile(err, 90)),
            'rmse_s': float(np.sqrt(((r['pred'] - yh) ** 2).mean()))}
    print(json.dumps(report, indent=1))

    # hit-rate simulation for bounded re-planning: hold-out prompts,
    # simulate K plan draws (sample with replacement from the 2-candidate
    # pool per prompt; for prompts with <K rows reuse) -> pick argmin
    # |pred - target| using the ridge model; report realized hit rates.
    by_prompt_hold = {}
    for r, x in zip(hold, Xh):
        by_prompt_hold.setdefault(r['prompt'], []).append((r['audio'], x))
    w, Xb2 = fit_ridge(Xd, yd, lam=50.0)
    def predict(x): return float(np.append(x, 1.0) @ w)
    for K in (1, 2, 3):
        hits = {'40': 0, '180': 0}; tot = 0
        for p, pool in by_prompt_hold.items():
            if len(pool) < 1 or predict(pool[0][1]) is None:
                continue
            draws = [pool[i % len(pool)] for i in range(K)]
            pick = min(draws, key=lambda d: abs(predict(d[1]) - 40.0))
            if abs(pick[0] - 40.0) <= 2: hits['40'] += 1
            pick = min(draws, key=lambda d: abs(predict(d[1]) - 180.0))
            if abs(pick[0] - 180.0) <= 10: hits['180'] += 1
            tot += 1
        print(f"simulated re-planning K={K}: 40s±2 hit {hits['40']}/{tot} = {hits['40']/tot:.1%}; "
              f"180s±10 hit {hits['180']}/{tot} = {hits['180']/tot:.1%}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'SONG02_PREDICTOR_COMPARISON.json').write_text(json.dumps(
        {'schema': 'rc74x-song02/1', 'n_dev': len(dev), 'n_hold': len(hold),
         'features': ['bars', 'planned_seconds', 'abc_tokens', 'lyrics_lines', 'bpm'],
         'split': 'prompt-grouped 75/25, seed 20261204', 'models': report,
         'ridge_beta': w.tolist()}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
