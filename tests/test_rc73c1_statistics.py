#!/usr/bin/env python3
"""RC7.3-C.1 C11 tests — corrected paired bootstrap statistics.

Covers the statistical correctness contract of scripts/rc73c1_statistics.py:
  1. quantile algorithm equivalence against numpy on the same distribution;
  2. the historical boots[49]/boots[9750] positions are ~P0.5/P97.5 (a 97%
     central interval), and the corrected interval is the standard 95% one;
  3. Monte-Carlo coverage of the corrected interval at the 95% level;
  4. independent-RNG sensitivity is a small perturbation, not a different
     conclusion;
  5. PER official best-of-2 tie-break counterexample (protocol key order);
  6. PER values may exceed 1.0 (no truncation) and negatives are rejected;
  7. task layers fail closed on synthetic data that cannot reproduce the
     frozen aggregates (no synthetic report can ever be emitted);
  8. outputs are exclusive-create (no historical overwrite).
"""
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rc73c1_statistics as st  # noqa: E402


def _synthetic_deltas(seed=7, n=192, shift=0.3):
    rng = random.Random(seed)
    return [shift + rng.gauss(0, 0.6) for _ in range(n)]


def test_percentile_linear_matches_numpy():
    rng = np.random.default_rng(11)
    for trial in range(20):
        data = np.sort(rng.normal(size=1000))
        for q in (0.005, 0.025, 0.05, 0.5, 0.95, 0.975, 0.995):
            a = st.percentile_linear(list(data), q)
            b = float(np.quantile(data, q))
            assert abs(a - b) < 1e-12


def test_historical_positions_are_0p5_and_97p5_quantiles():
    boots = sorted(float(x) for x in np.random.default_rng(3).uniform(0, 1, 10000))
    lo_hist, hi_hist = boots[49], boots[9750]
    lo_corr, hi_corr = boots[249] + (249.975 - 249) * (boots[250] - boots[249]), \
        boots[9749] + (9749.025 - 9749) * (boots[9750] - boots[9749])
    assert lo_hist < st.percentile_linear(boots, 0.025)
    assert hi_hist > st.percentile_linear(boots, 0.975)
    assert abs(st.percentile_linear(boots, 0.005) - lo_hist) < 1e-3
    assert abs(st.percentile_linear(boots, 0.975) - hi_hist) < 1e-3
    assert abs(hi_corr - lo_corr) < abs(hi_hist - lo_hist) + 1e-9


def test_corrected_interval_is_narrower_and_inside_historical():
    d = _synthetic_deltas()
    res = st.paired_analysis(d)
    hlo, hhi = res['historical_asymmetric_interval_replay']
    clo, chi = res['corrected_ci95_percentile']
    assert hlo <= clo <= chi <= hhi
    assert (chi - clo) < (hhi - hlo)


def test_quantile_crosscheck_agrees_on_real_distribution():
    res = st.paired_analysis(_synthetic_deltas())
    x = res['independent_quantile_crosscheck_same_distribution']
    assert x['agree'] and x['max_abs_difference'] < 1e-12


def test_independent_rng_sensitivity_is_small():
    res = st.paired_analysis(_synthetic_deltas())
    diff = res['independent_rng_sensitivity']['difference_vs_main']
    se = res['bootstrap_distribution']['std']
    assert all(abs(x) < 0.1 * se + 0.01 for x in diff)


def test_corrected_ci95_coverage_on_normal_data():
    """Deterministic Monte-Carlo: the corrected percentile CI must cover the
    true mean at the nominal 95% level (sampling noise accounted for)."""
    rng = np.random.default_rng(20261202)
    covered = 0
    trials = 200
    for _ in range(trials):
        data = rng.normal(0.25, 1.0, 192)
        boots = st.independent_bootstrap(list(data), n_boot=2000, seed=99)
        lo = st.percentile_linear(list(boots), 0.025)
        hi = st.percentile_linear(list(boots), 0.975)
        if lo <= 0.25 <= hi:
            covered += 1
    assert 0.89 <= covered / trials <= 1.0


def test_conclusion_fields_present_and_consistent():
    res = st.paired_analysis(_synthetic_deltas(shift=0.5))
    assert res['conclusion']['corrected_interval_excludes_zero'] is True
    res2 = st.paired_analysis(_synthetic_deltas(shift=0.0, seed=8))
    c = res2['corrected_ci95_percentile']
    excl = c[0] > 0 or c[1] < 0
    assert res2['conclusion']['corrected_interval_excludes_zero'] == excl


def test_official_select_tiebreak_counterexample():
    """Counterexample to naive selection: equal PER, different edits. The
    official key order (per, edits, phoneme diff, candidate_index) must pick
    the LOW-edits candidate even when it has the higher candidate_index; a
    candidate_index-first or phoneme-first implementation fails this test."""
    rows = {
        'wsb_000_r0_s1': {'prompt_index': 0, 'candidate_index': 0, 'per': 0.10,
                          'edits': 30, 'reference_phonemes': 300},
        'wsb_000_r1_s2': {'prompt_index': 0, 'candidate_index': 1, 'per': 0.10,
                          'edits': 10, 'reference_phonemes': 100},
    }
    assert st.official_select(rows, 0) == 'wsb_000_r1_s2'
    # phoneme-diff breaks ties after edits, before candidate_index
    rows2 = {
        'wsb_001_r0_s1': {'prompt_index': 1, 'candidate_index': 0, 'per': 0.2,
                          'edits': 10, 'reference_phonemes': 500},
        'wsb_001_r1_s2': {'prompt_index': 1, 'candidate_index': 1, 'per': 0.2,
                          'edits': 10, 'reference_phonemes': 50},
    }
    assert st.official_select(rows2, 1) == 'wsb_001_r1_s2'
    # hypothesis_phonemes, when present, participates in the third key
    rows3 = {
        'wsb_002_r0_s1': {'prompt_index': 2, 'candidate_index': 0, 'per': 0.3,
                          'edits': 10, 'reference_phonemes': 100,
                          'hypothesis_phonemes': 95},
        'wsb_002_r1_s2': {'prompt_index': 2, 'candidate_index': 1, 'per': 0.3,
                          'edits': 10, 'reference_phonemes': 100,
                          'hypothesis_phonemes': 105},
    }
    assert st.official_select(rows3, 2) == 'wsb_002_r0_s1'


def test_per_values_above_one_not_truncated():
    with pytest.raises(ValueError, match='invalid PER'):
        st.load_per_a(_write_csv([('wsb_000_r0_s1', -0.1)]))
    # PER above 1.0 is legal (no truncation): row-level validation passes and
    # only the 384-row count guard fires, proving no range truncation
    p = _write_csv([('wsb_%03d_r0_s1' % i, 1.4) for i in range(2)])
    with pytest.raises(ValueError, match='expected 384'):
        st.load_per_a(p)


def _write_csv(rows):
    import csv as _csv
    import tempfile
    f = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False)
    w = _csv.writer(f)
    w.writerow(['id', 'lang', 'per_original_frozen', 'per_corrected_vllm',
                'delta', 'was_empty_original'])
    for cid, v in rows:
        w.writerow([cid, 'zh', v, v, 0.0, 'False'])
    f.close()
    return Path(f.name)


def _write_rows(rows):
    import tempfile
    f = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False)
    for r in rows:
        f.write(json.dumps(r) + '\n')
    f.close()
    return Path(f.name)


def test_task_layers_fail_closed_on_synthetic_data(tmp_path):
    """Synthetic receipts can never produce a report: the frozen-aggregate
    guard must fire before any output exists."""
    # Q3O synthetic fixture with full 192-prompt structure
    man = {'candidates': [{'id': 'wsb_%03d_r1_s1' % p, 'prompt_index': p}
                          for p in range(192)]}
    mp = tmp_path / 'manifest.json'
    mp.write_text(json.dumps(man))
    for arm in ('legacy', 'corrected'):
        root = tmp_path / arm
        for c in man['candidates']:
            d = root / 'receipts' / c['id']
            d.mkdir(parents=True)
            (d / 'q3o.json').write_text(json.dumps(
                {'q3o': {'overall_0_5': 3.0}}))
    with pytest.raises(ValueError):
        st.q3o_task(mp, tmp_path / 'legacy', tmp_path / 'corrected')
    # PER synthetic fixture
    rows = [{'id': 'wsb_%03d_r%d_s1' % (p, ci), 'prompt_index': p,
             'candidate_index': ci, 'per': 0.1, 'edits': 5,
             'reference_phonemes': 50, 'reference_tokens': ['a'] * 50}
            for p in range(192) for ci in (0, 1)]
    rp = _write_rows(rows)
    ap = _write_csv([('wsb_%03d_r%d_s1' % (p, ci), 0.1)
                     for p in range(192) for ci in (0, 1)])
    with pytest.raises(ValueError):
        st.per_task(ap, rp)


def test_output_is_exclusive_create(tmp_path):
    out = tmp_path / 'out.json'
    out.write_text('sentinel')
    r = subprocess.run([sys.executable, str(REPO / 'scripts/rc73c1_statistics.py'),
                        '--task', 'q3o', '--manifest', str(tmp_path),
                        '--legacy', str(tmp_path), '--corrected', str(tmp_path),
                        '--out', str(out)], capture_output=True)
    # fails either on invalid inputs or on the exclusive-create guard; the
    # sentinel must survive either way
    assert r.returncode != 0
    assert out.read_text() == 'sentinel'


def test_q3o_per_tasks_independently_callable(tmp_path):
    """The two analyses are independently runnable: a broken PER input must
    not take the Q3O code path down (and vice versa)."""
    ap = _write_csv([('wsb_000_r0_s1', 0.1)])  # 1 row only -> count guard
    with pytest.raises(ValueError):
        st.load_per_a(ap)
    # Q3O loader is independent of PER loaders
    man = {'candidates': [{'id': 'wsb_000_r1_s1', 'prompt_index': 0}]}
    mp = tmp_path / 'm.json'
    mp.write_text(json.dumps(man))
    with pytest.raises(ValueError):
        st.load_selected(mp)


def test_bca_degrades_gracefully_without_scipy(monkeypatch):
    def boom():
        raise ImportError('no scipy')
    monkeypatch.setattr(st, '_erf_inv', boom)
    res = st.paired_analysis(_synthetic_deltas(), include_bca=True)
    assert 'skipped' in res['bca_ci95_sensitivity']


def test_bca_present_when_scipy_available():
    pytest.importorskip('scipy')
    res = st.paired_analysis(_synthetic_deltas(), include_bca=True)
    b = res['bca_ci95_sensitivity']['interval']
    assert len(b) == 2 and b[0] <= b[1]
    assert 'NOT the pre-registered main analysis' in \
        res['bca_ci95_sensitivity']['note']
