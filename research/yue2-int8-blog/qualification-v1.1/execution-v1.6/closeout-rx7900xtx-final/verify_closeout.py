#!/usr/bin/env python3
"""One-command CPU-only verification of the sanitized public evidence package.

Run from anywhere with Python 3.10+ and NumPy (see requirements.txt).
The script reads only files next to itself, never the private workspace.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
import io
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / 'public_evidence'
CHECKS = []


def check(name, condition, detail=''):
    if not condition:
        raise AssertionError(f'{name}: {detail}')
    CHECKS.append(name)


def near(a, b, tol=1e-9, name=''):
    check(name or 'numeric equality', abs(float(a) - float(b)) <= tol, f'{a!r} vs {b!r} (tol {tol})')


def load_csv(name):
    with (DATA / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_manifest():
    manifest = load_json('MANIFEST.json')
    files = manifest['files']
    actual = {p.name for p in DATA.iterdir() if p.is_file() and p.name != 'MANIFEST.json'}
    check('manifest file set', actual == set(files), f'missing={sorted(set(files) - actual)} extra={sorted(actual - set(files))}')
    for name, meta in files.items():
        p = DATA / name
        check('manifest size ' + name, p.stat().st_size == meta['bytes'])
        check('manifest sha256 ' + name, sha256_file(p) == meta['sha256'])


def verify_strict_scan():
    spec = importlib.util.spec_from_file_location('scan_strict_closeout', BASE / 'scripts' / 'scan_strict.py')
    scanner = importlib.util.module_from_spec(spec); spec.loader.exec_module(scanner)
    result = scanner.scan(DATA)
    check('strict exposure scan clean', result['findings_total'] == 0, json.dumps(result['by_rule']))
    check('strict scan covers package files', result['files_scanned'] >= 20, str(result['files_scanned']))
    return result


def verify_generation(expected):
    rows = load_csv('generation_384.csv')
    exp = expected['generation']
    check('384 generation rows', len(rows) == 384 and len({r['slot_id'] for r in rows}) == 384)
    check('all generation rows success', all(r['status'] == 'success' for r in rows) and exp['status_success'] == 384)
    check('all attempts_used == 1', all(int(r['attempts_used']) == 1 for r in rows) and exp['attempts_all_1'])
    check('48 kHz stereo audio frames', all(int(r['sample_rate']) == 48000 for r in rows))
    audio = np.array([int(r['audio_frames']) / int(r['sample_rate']) for r in rows], dtype=float)
    wall = np.array([float(r['client_wall_s']) for r in rows], dtype=float)
    rtf = wall / audio
    near(audio.sum(), exp['sum_audio_seconds'], 1e-6, 'sum audio seconds')
    near(wall.sum(), exp['sum_client_wall_s'], 1e-6, 'sum client wall seconds')
    near(wall.sum() / audio.sum(), exp['weighted_rtf'], 1e-12, 'all-384 weighted RTF')
    check('RTF < 1 count = 308', int((rtf < 1).sum()) == exp['rtf_lt_1'] == 308)
    near((rtf < 1).mean(), exp['rtf_lt_1_fraction'], 1e-12, 'RTF<1 fraction')
    near(np.median(rtf), exp['median_rtf'], 1e-12, 'median RTF')
    near(np.percentile(rtf, 95), exp['p95_rtf'], 1e-12, 'P95 RTF')
    near(rtf.min(), exp['rtf_min'], 1e-12, 'min RTF'); near(rtf.max(), exp['rtf_max'], 1e-12, 'max RTF')
    abc_tr = int(sum(r['abc_truncated'] == 'True' for r in rows)); sem_tr = int(sum(r['semantic_truncated'] == 'True' for r in rows))
    any_tr = int(sum(r['abc_truncated'] == 'True' or r['semantic_truncated'] == 'True' for r in rows))
    check('truncation counts 8/6/10 retained', (abc_tr, sem_tr, any_tr) == (exp['abc_truncated'], exp['semantic_truncated'], exp['any_truncated']) == (8, 6, 10))
    near(wall.sum() / audio.sum(), 0.938151952953704, 1e-12, 'weighted RTF target 0.938151952953704')
    return {'weighted_rtf': float(wall.sum() / audio.sum()), 'sum_audio_s': float(audio.sum()), 'sum_wall_s': float(wall.sum()), 'rtf_lt_1': int((rtf < 1).sum())}


def verify_quality(expected):
    cand = load_csv('candidates_384.csv'); asr = load_csv('asr_repeats_1536.csv'); metrics = load_csv('metrics_1536.csv')
    exp = expected['quality']
    check('384 candidates / 1536 ASR / 1536 metrics / 192 selected', (len(cand), len(asr), len(metrics)) == (384, 1536, 1536) and sum(r['selected'] == 'True' for r in cand) == 192)
    check('candidate slot ids unique', len({r['slot_id'] for r in cand}) == 384)
    prompts = Counter(int(r['prompt_index']) for r in cand)
    check('192 prompts x 2 candidates', len(prompts) == 192 and all(v == 2 for v in prompts.values()))
    check('selected one per prompt', len({r['prompt_index'] for r in cand if r['selected'] == 'True'}) == 192)
    by_slot = defaultdict(list)
    for r in asr: by_slot[r['slot_id']].append(r)
    check('4 ASR repeats per slot', len(by_slot) == 384 and all(sorted(int(x['repeat_index']) for x in v) == [0, 1, 2, 3] for v in by_slot.values()))
    check('every ASR PER == edits / reference_phonemes', all(abs(float(r['per']) - int(r['edits']) / int(r['reference_phonemes'])) < 1e-15 for r in asr))
    check('all 4 repeats numerically identical per slot', all(len({(x['edits'], x['reference_phonemes'], x['hyp_phonemes'], x['per'], x['truncated'], x['empty']) for x in v}) == 1 for v in by_slot.values()))
    def best(rows):
        return min(rows, key=lambda x: (float(x['per']), int(x['edits']), abs(int(x['hyp_phonemes']) - int(x['reference_phonemes'])), int(x['repeat_index'])))
    best_by_slot = {s: best(v) for s, v in by_slot.items()}
    cmap = {r['slot_id']: r for r in cand}
    for s, b in best_by_slot.items():
        c = cmap[s]
        if not (int(c['asr_best_repeat']) == int(b['repeat_index']) and int(c['asr_edits']) == int(b['edits']) and int(c['asr_ref_phonemes']) == int(b['reference_phonemes']) and int(c['asr_hyp_phonemes']) == int(b['hyp_phonemes']) and abs(float(c['per']) - float(b['per'])) < 1e-15):
            raise AssertionError('best repeat mismatch for ' + s)
    CHECKS.append('best-of-4 repeat mapping matches 384 candidates')
    # metrics mapping
    check('metric rows are 384 x 4', Counter(r['metric'] for r in metrics) == Counter({'PER': 384, 'SongBench': 384, 'MuQ-MuLan': 384, 'AllMusicCaps': 384}))
    check('Q3O absent from candidate metrics', all(r['q3o_present'] == 'False' for r in cand))
    check('metric rows unique by slot+metric', len({(r['slot_id'], r['metric']) for r in metrics}) == 1536)
    metric_col = {'PER': 'per', 'SongBench': 'songbench', 'MuQ-MuLan': 'mulan', 'AllMusicCaps': 'allmusiccaps'}
    for r in metrics:
        c = cmap[r['slot_id']]; sub = json.loads(r['sub_scores_json']); value = float(r['value'])
        if abs(value - float(c[metric_col[r['metric']]])) > 1e-12: raise AssertionError('metric mismatch ' + r['slot_id'] + ' ' + r['metric'])
        if r['metric'] == 'PER':
            if not (int(r['numerator']) == int(c['asr_edits']) and int(r['denominator']) == int(c['asr_ref_phonemes']) and abs(value - int(r['numerator']) / int(r['denominator'])) < 1e-15): raise AssertionError('PER ratio mismatch')
        elif r['metric'] == 'SongBench':
            if abs(sum(float(v) for v in sub.values()) / len(sub) - value) > 1e-12 or abs(float(sub['Global Avg']) - value) > 1e-12: raise AssertionError('SongBench subscore mismatch')
        elif r['metric'] == 'MuQ-MuLan':
            if abs(float(sub['mulan']) - value) > 1e-12: raise AssertionError('MuLan subscore mismatch')
        else:
            if abs(float(sub['allmusiccaps']) - value) > 1e-12: raise AssertionError('AMC subscore mismatch')
    CHECKS.append('1536 metric values match candidates and subscores')
    # full and selected aggregates
    def agg(rows):
        return {'n': len(rows), 'per_micro': sum(int(r['asr_edits']) for r in rows) / sum(int(r['asr_ref_phonemes']) for r in rows),
                'per_edits': sum(int(r['asr_edits']) for r in rows), 'per_ref_phonemes': sum(int(r['asr_ref_phonemes']) for r in rows),
                'songbench_mean': float(np.mean([float(r['songbench']) for r in rows])), 'mulan_mean': float(np.mean([float(r['mulan']) for r in rows])),
                'allmusiccaps_mean': float(np.mean([float(r['allmusiccaps']) for r in rows]))}
    full = agg(cand); selected = agg([r for r in cand if r['selected'] == 'True'])
    for k, v in exp['full'].items():
        if isinstance(v, float): near(full[k], v, 1e-12, 'full ' + k)
        else: check('full ' + k, full[k] == v, f'{full[k]} != {v}')
    for k, v in exp['selected'].items():
        if isinstance(v, float): near(selected[k], v, 1e-12, 'selected ' + k)
        else: check('selected ' + k, selected[k] == v, f'{selected[k]} != {v}')
    check('full PER 17.755349%', abs(full['per_micro'] - 0.17755349394949424) < 1e-12)
    check('selected PER 8.410751%', abs(selected['per_micro'] - 0.08410751010566626) < 1e-12)
    # reconstruct 192 winners from candidate tuples
    winners = {}
    for p in range(192):
        rows = [r for r in cand if int(r['prompt_index']) == p]
        w = min(rows, key=lambda r: (float(r['per']), int(r['asr_edits']), abs(int(r['asr_hyp_phonemes']) - int(r['asr_ref_phonemes'])), int(r['candidate_index'])))
        winners[p] = w['slot_id']
    selected_slots = {r['slot_id'] for r in cand if r['selected'] == 'True'}
    check('192 selections reproduced from frozen tuple', set(winners.values()) == selected_slots and len(selected_slots) == 192)
    return {'full': full, 'selected': selected}


def recompute_f07_bootstrap(pairs):
    groups = ['fixed_1024', 'fixed_2048', 'fixed_4096', 'natural']
    children = np.random.SeedSequence(160726).spawn(4 * len(groups) + 2)
    out = {}; draws_totals = {}
    for gi, g in enumerate(groups):
        rows = sorted([p for p in pairs if p['group'] == g], key=lambda p: p['pair_id'])
        tr = np.array([p['T_R_s'] for p in rows], dtype=float); tb = np.array([p['T_B_s'] for p in rows], dtype=float)
        clusters = [p['prompt_index'] for p in rows]; uniq = sorted(set(clusters), key=int)
        inds = [[i for i, c in enumerate(clusters) if c == u] for u in uniq]
        ctr = np.array([tr[idx].sum() for idx in inds]); ctb = np.array([tb[idx].sum() for idx in inds])
        rng = np.random.default_rng(children[4 * gi]); draw = rng.integers(0, len(uniq), size=(20000, len(uniq)))
        rs = ctr[draw].sum(1); bs = ctb[draw].sum(1); ratio = rs / bs; draws_totals[g] = (rs, bs)
        out[g] = {'n_pairs': len(rows), 'n_prompts': len(uniq), 'n_blocks': len({p['block'] for p in rows}), 'n_seeds': len({p['seed'] for p in rows}),
                  'n_languages': len({p['language'] for p in rows}), 'sum_T_R_s': float(tr.sum()), 'sum_T_B_s': float(tb.sum()),
                  'speedup_ratio_of_sums': float(tr.sum() / tb.sum()), 'time_reduction': float(1 - tb.sum() / tr.sum()),
                  'saved_seconds': float(tr.sum() - tb.sum()), 'paired_median_ratio': float(np.median(tr / tb)),
                  'n_pairs_ratio_gt_1': int((tr / tb > 1).sum()), 'ci95_ratio_of_sums': [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]}
    rs = sum(draws_totals[g][0] for g in groups); bs = sum(draws_totals[g][1] for g in groups); ratio = rs / bs
    all_r = np.concatenate([[p['T_R_s'] for p in pairs if p['group'] == g] for g in groups]); all_b = np.concatenate([[p['T_B_s'] for p in pairs if p['group'] == g] for g in groups])
    out['overall'] = {'n_pairs': len(pairs), 'n_prompts': sum(out[g]['n_prompts'] for g in groups), 'sum_T_R_s': float(all_r.sum()), 'sum_T_B_s': float(all_b.sum()),
                      'speedup_ratio_of_sums': float(all_r.sum() / all_b.sum()), 'time_reduction': float(1 - all_b.sum() / all_r.sum()),
                      'saved_seconds': float(all_r.sum() - all_b.sum()), 'paired_median_ratio': float(np.median(all_r / all_b)),
                      'n_pairs_ratio_gt_1': int((all_r / all_b > 1).sum()), 'ci95_ratio_of_sums': [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]}
    return out


def compare_tree(actual, expected, path=''):
    if isinstance(expected, dict):
        check('keys ' + path, set(actual) == set(expected), f'{set(actual) ^ set(expected)}')
        for k in expected: compare_tree(actual[k], expected[k], path + '.' + k)
    elif isinstance(expected, list):
        check('list length ' + path, len(actual) == len(expected))
        for i, (a, b) in enumerate(zip(actual, expected)): compare_tree(a, b, path + f'[{i}]')
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        check('value ' + path, actual == expected, f'{actual!r} != {expected!r}')
    elif isinstance(expected, (int, float)):
        near(actual, expected, 1e-8 if isinstance(expected, float) else 0, 'value ' + path)
    else:
        check('value ' + path, actual == expected)


def verify_f07(expected):
    rows = load_csv('f07_pairs_152.csv')
    check('152 F07 rows / 76 pairs / 76 R / 76 B', len(rows) == 152 and len({r['pair_id'] for r in rows}) == 76 and Counter(r['arm'] for r in rows) == Counter({'R_legacy': 76, 'B': 76}))
    check('F07 rows all success, INT8, dispatch proof', all(r['status'] == 'success' and r['int8_enabled'] == 'True' and r['quant_dispatch_proof_ok'] == 'True' for r in rows))
    check('F07 groups 20/20/12/24', Counter(r['group'] for r in rows) == Counter({'fixed_1024': 40, 'fixed_2048': 40, 'fixed_4096': 24, 'natural': 48}))
    by = defaultdict(dict)
    for r in rows: by[r['pair_id']][r['arm']] = r
    for pid, arms in by.items():
        check('pair complete ' + pid, set(arms) == {'R_legacy', 'B'})
        r, b = arms['R_legacy'], arms['B']
        for k in ('prompt_index', 'seed', 'language', 'group', 'abc_max_tokens', 'semantic_max_tokens', 'block', 'pair_order'):
            if r[k] != b[k]: raise AssertionError(f'pair mismatch {pid} {k}')
        if not (r['quant_mode'] == 'reference' and r['quant_fused'] == 'False' and r['quant_ref'] == 'legacy' and r['quant_symbol'] == ''): raise AssertionError('R_legacy config mismatch ' + pid)
        if not (b['quant_mode'] == 'fused' and b['quant_fused'] == 'True' and b['quant_ref'] == 'exact' and b['quant_symbol'] == 'quantize_act_h128'): raise AssertionError('B config mismatch ' + pid)
        if r['device_name'] != 'AMD Radeon RX 7900 XTX' or b['device_name'] != 'AMD Radeon RX 7900 XTX': raise AssertionError('device mismatch')
    pairs = [{'pair_id': pid, 'group': a['B']['group'], 'prompt_index': a['B']['prompt_index'], 'seed': a['B']['seed'], 'language': a['B']['language'],
              'block': a['B']['block'], 'T_R_s': float(a['R_legacy']['client_wall_s']), 'T_B_s': float(a['B']['client_wall_s'])} for pid, a in by.items()]
    actual = recompute_f07_bootstrap(pairs)
    compare_tree(actual, expected['f07'], 'f07')
    check('F07 fixed_4096 CI excludes 1.0', actual['fixed_4096']['ci95_ratio_of_sums'][0] > 1.0)
    check('F07 natural elapsed CI includes 1.0', actual['natural']['ci95_ratio_of_sums'][0] < 1.0 < actual['natural']['ci95_ratio_of_sums'][1])
    check('F07 overall stratified CI excludes 1.0', actual['overall']['ci95_ratio_of_sums'][0] > 1.0)
    return actual


def verify_natural(expected):
    rows = [r for r in load_csv('f07_pairs_152.csv') if r['group'] == 'natural']
    check('natural 48 rows / 24 pairs / 12 prompts / 2 seeds each', len(rows) == 48 and len({r['pair_id'] for r in rows}) == 24 and len({r['prompt_index'] for r in rows}) == 12)
    by_prompt = defaultdict(list)
    for r in rows: by_prompt[r['prompt_index']].append(r)
    a = []
    for key in sorted(by_prompt, key=int):
        rr = [r for r in by_prompt[key] if r['arm'] == 'R_legacy']; bb = [r for r in by_prompt[key] if r['arm'] == 'B']
        check('cluster pairs ' + key, len(rr) == 2 and len(bb) == 2 and len({r['seed'] for r in by_prompt[key]}) == 2)
        for r in by_prompt[key]:
            if not (float(r['client_wall_s']) > 0 and float(r['audio_seconds']) > 0): raise AssertionError('nonpositive duration')
        a.append([sum(float(r['client_wall_s']) for r in rr), sum(float(r['audio_seconds']) for r in rr), sum(float(r['client_wall_s']) for r in bb), sum(float(r['audio_seconds']) for r in bb)])
    a = np.array(a, dtype=float); point = a.sum(0)
    rng = np.random.default_rng(np.random.SeedSequence(160726).spawn(18)[12]); draw = rng.integers(0, 12, size=(20000, 12)); s = a[draw].sum(1); rw, ra, bw, ba = s.T
    metrics = {'elapsed_ratio': (point[0] / point[2], rw / bw), 'rtf_R': (point[0] / point[1], rw / ra), 'rtf_B': (point[2] / point[3], bw / ba),
               'rtf_ratio': ((point[0] / point[1]) / (point[2] / point[3]), (rw / ra) / (bw / ba)),
               'rtf_reduction': (1 - (point[2] / point[3]) / (point[0] / point[1]), 1 - (bw / ba) / (rw / ra)),
               'rtf_difference': ((point[0] / point[1]) - (point[2] / point[3]), (rw / ra) - (bw / ba)), 'audio_change': (point[3] / point[1] - 1, ba / ra - 1)}
    exp = expected['natural_rtf']
    for k, (est, sample) in metrics.items():
        near(est, exp['metrics'][k]['estimate'], 1e-10, 'natural ' + k + ' estimate')
        near(np.percentile(sample, 2.5), exp['metrics'][k]['ci95'][0], 1e-9, 'natural ' + k + ' CI lo')
        near(np.percentile(sample, 97.5), exp['metrics'][k]['ci95'][1], 1e-9, 'natural ' + k + ' CI hi')
    for k, v in zip(('R_wall_s', 'R_audio_s', 'B_wall_s', 'B_audio_s'), point): near(v, exp['sums'][k], 1e-6, 'natural ' + k)
    per = [((r[0] / r[1]) / (r[2] / r[3])) for r in a]
    check('natural prompt count with B RTF lower', int(sum(x > 1 for x in per)) == exp['prompts_lower_B_rtf'] == 11)
    loo = [(((point[0] - a[i, 0]) / (point[1] - a[i, 1])) / ((point[2] - a[i, 2]) / (point[3] - a[i, 3]))) for i in range(12)]
    near(min(loo), exp['leave_one_prompt_out_ratio_range'][0], 1e-9, 'LOO min'); near(max(loo), exp['leave_one_prompt_out_ratio_range'][1], 1e-9, 'LOO max')
    check('natural primary elapsed CI spans 1.0', exp['metrics']['elapsed_ratio']['ci95'][0] < 1 < exp['metrics']['elapsed_ratio']['ci95'][1])
    check('natural exploratory rtf_ratio CI above 1.0', exp['metrics']['rtf_ratio']['ci95'][0] > 1.0)
    check('natural exploratory HIP rtf_B CI below 1.0', exp['metrics']['rtf_B']['ci95'][1] < 1.0)
    check('natural exploratory R rtf_R CI includes 1.0', exp['metrics']['rtf_R']['ci95'][0] < 1 < exp['metrics']['rtf_R']['ci95'][1])
    return {'metrics': exp['metrics'], 'sums': exp['sums']}


def verify_replay_and_instrumented(expected):
    steps = load_csv('f07_replay_steps.csv')
    check('replay steps rows 97,776', len(steps) == 97776)
    sums = {}

    for arm in ('R_legacy', 'B'):
        vals = [float(r['step_seconds']) for r in steps if r['arm'] == arm]
        check('replay steps per arm 48,888 ' + arm, len(vals) == 48888)
        sums[arm] = sum(vals)
    near(sums['R_legacy'], expected['f07_replay']['steps']['R_legacy']['sum_s'], 1e-6, 'replay sum R')
    near(sums['B'], expected['f07_replay']['steps']['B']['sum_s'], 1e-6, 'replay sum B')
    near(sums['R_legacy'] / sums['B'], 1.2115120797921581, 1e-12, 'replay ratio 1.2115')
    near(1 - sums['B'] / sums['R_legacy'], 0.1745852008577944, 1e-12, 'replay time reduction 17.46%')
    traj = load_csv('f07_replay_trajectories.csv')
    check('8 replay trajectories x 2 arms', len(traj) == 16 and len({r['trajectory_id'] for r in traj}) == 8)
    check('replay sequence/prefix digest equality booleans all true', all(r['sequence_sha_equals_pair'] == 'True' and r['prefix_sha_equals_pair'] == 'True' for r in traj))
    check('49,024 sequence tokens', int(sum(int(r['sequence_tokens']) for r in traj if r['arm'] == 'R_legacy')) == 49024)
    check('16-step warmup excluded in every trajectory', all(int(r['warmup_steps_excluded']) == 16 and int(r['n_timed_steps']) == int(r['decode_steps']) - 16 for r in traj))
    ins = load_csv('f07_instrumented_steps.csv')
    check('instrumented 8 x 2 x 32 = 512 steps', len(ins) == 512)
    q = [float(r['quant_step_ms']) for r in ins if r['arm'] == 'R_legacy']; qb = [float(r['quant_step_ms']) for r in ins if r['arm'] == 'B']
    g = [float(r['gemv_step_ms']) for r in ins if r['arm'] == 'R_legacy']; gb = [float(r['gemv_step_ms']) for r in ins if r['arm'] == 'B']
    check('instrumented 256 steps per arm', len(q) == 256 and len(qb) == 256 and len(g) == 256 and len(gb) == 256)
    qr = float(np.mean(q)); qbr = float(np.mean(qb)); gr = float(np.mean(g)); gbr = float(np.mean(gb))
    near(qr, 11.8036185625, 1e-9, 'quant mean R'); near(qbr, 1.7731925703125, 1e-9, 'quant mean B')
    near(gr, 5.9591299765625, 1e-9, 'gemv mean R'); near(gbr, 5.80187706640625, 1e-9, 'gemv mean B')
    near(qr / qbr, 6.656704274606666, 1e-9, 'quant ratio unrounded')
    near(gr / gbr, 1.0271037990561311, 1e-9, 'gemv ratio unrounded')
    check('quant ratio four-decimal 6.6567', round(qr / qbr, 4) == 6.6567)
    check('gemv ratio four-decimal 1.0271', round(gr / gbr, 4) == 1.0271)
    near((round(qr, 4) / round(qbr, 4)), 6.65666591473043, 1e-9, 'published-style rounded4 quant ratio')
    near((round(gr, 4) / round(gbr, 4)), 1.02709457246764, 1e-9, 'published-style rounded4 gemv ratio')
    return {'replay_ratio': sums['R_legacy'] / sums['B'], 'quant_ratio': qr / qbr, 'gemv_ratio': gr / gbr}


def verify_graph(expected):
    rows = load_csv('graph_request_counts.csv'); summary = load_json('graph_summary.json')
    check('graph 19 requests, 1 warmup, 18 primary', len(rows) == 19 and sum(r['is_warmup'] == 'True' for r in rows) == 1)
    non = [r for r in rows if r['is_warmup'] == 'False']
    check('graph 18 warmup-excluded requests', len(non) == 18)
    check('AR replays 42,547 excl / 43,701 all', sum(int(r['ar_replays_total_observed']) for r in non) == 42547 and sum(int(r['ar_replays_total_observed']) for r in rows) == 43701)
    check('NAR replays 1,152 excl / 1,216 all', sum(int(r['nar_velocity_replays_observed']) for r in non) == 1152 and sum(int(r['nar_velocity_replays_observed']) for r in rows) == 1216)
    check('eager fallback events = 0', sum(int(r['eager_fallback_events']) for r in rows) == 0)
    check('eager decode steps = 35 (not fallback)', sum(int(r['eager_decode_steps']) for r in rows) == 35)
    check('AR/NAR accounting observed == expected', all(int(r['ar_replays_total_observed']) == int(r['ar_replays_total_expected']) for r in rows) and all(int(r['nar_velocity_replays_observed']) == int(r['nar_velocity_replays_expected']) for r in rows))
    check('reconciliation flags all true', all(r['ar_reconciliation_ok'] == 'True' and r['nar_reconciliation_ok'] == 'True' and r['topk_reconciliation_ok'] == 'True' for r in rows))
    check('topk calls 51', sum(int(r['topk_calls_this_request']) for r in rows) == 51)
    check('graph summary counts match', summary['counts']['request_begin_excl_warmup'] == 18 and summary['counts']['ar_replays_excl_warmup'] == 42547 and summary['counts']['nar_replays_excl_warmup'] == 1152 and summary['counts']['ar_replays_all'] == 43701 and summary['counts']['nar_replays_all'] == 1216 and summary['counts']['ar_accounting_reconciled'] == 19)
    check('graph event count 45,284', summary['event_count'] == 45284)
    return {'requests_excl_warmup': 18, 'ar_excl_warmup': 42547, 'nar_excl_warmup': 1152, 'eager_fallback_events': 0, 'eager_decode_steps': 35}


def verify_vae(expected):
    raw = load_csv('vae_timing_raw.csv'); check('VAE timing rows 621', len(raw) == 621)
    steady = defaultdict(list)
    for r in raw:
        if r['kind'] == 'real' and r['phase'] == 'steady': steady[(r['variant'], r['latent_id'])].append(float(r['gpu_decode_seconds']))
    v0 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V0'}; v1 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V1'}
    check('48 real latents per VAE variant', len(v0) == 48 and len(v1) == 48)
    near(sum(v0.values()), 1644.6774835, 1e-6, 'VAE V0 sum medians')
    near(sum(v1.values()), 112.618908, 1e-6, 'VAE V1 sum medians')
    near(sum(v0.values()) / sum(v1.values()), 14.603919649975651, 1e-9, 'VAE speedup 14.60x')
    check('boundary latents present but excluded from timing', sum(r['kind'] == 'boundary' for r in raw) > 0 and len([k for k in steady if k[1].startswith('boundary_')]) == 0)
    thr = load_json('vae_thresholds.json')['thresholds_vs_V0']
    num = load_csv('vae_numerics_51.csv'); check('VAE numerics 51 inputs (48 real + 3 boundary)', len(num) == 51 and sum(r['kind'] == 'real' for r in num) == 48 and sum(r['kind'] == 'boundary' for r in num) == 3)
    def pass_num(r):
        return (r['shape_match'] == 'True' and r['finite'] == 'True' and float(r['max_abs_error']) <= thr['max_abs_error'] and float(r['nrmse']) <= thr['nrmse']
                and float(r['snr_db']) >= thr['snr_db_min'] and float(r['multires_logmag_nrmse']) <= thr['multires_logmag_nrmse_max']
                and float(r['peak_relative_diff']) <= thr['peak_relative_diff_max'] and float(r['rms_relative_diff']) <= thr['rms_relative_diff_max']
                and float(r['silence_fraction_abs_diff']) <= thr['silence_fraction_abs_diff_max'] and float(r['clip_fraction_abs_diff']) <= thr['clip_fraction_abs_diff_max'])
    check('51/51 numeric tolerance pass recomputed', all(pass_num(r) for r in num) and all(r['pass'] == 'True' for r in num))
    real = [r for r in num if r['kind'] == 'real']
    near(min(float(r['snr_db']) for r in real), 109.11268399745525, 1e-9, 'min SNR real 109.11 dB')
    near(max(float(r['max_abs_error']) for r in real), 0.0001907944679260254, 1e-12, 'worst max_abs real')
    check('PCM24 bit-identical 0/51', sum(r['pcm24_bit_equal'] == 'True' for r in num) == 0)
    q = load_csv('vae_quality_arms_96.csv'); check('VAE quality 96 arms / 24 prompts x 4', len(q) == 96 and len({int(r['prompt_index']) for r in q}) == 24 and Counter(r['variant'] for r in q) == Counter({'V0': 48, 'V1': 48}))
    qmap = defaultdict(dict)
    for r in q: qmap[(int(r['prompt_index']), r['variant'])][int(r['candidate_index'])] = r
    def winner(rows, ev):
        return min(rows.values(), key=lambda r: (float(r[f'{ev}_per']), int(r[f'{ev}_edits']), abs(int(r[f'{ev}_hyp_phonemes']) - int(r[f'{ev}_ref_phonemes'])), int(r['candidate_index'])))['candidate_index']
    for ev, exp_flips, exp_count in (('native', [12], 1), ('fallback', [71, 75, 103, 105, 114, 149], 6)):
        prompts = sorted({int(r['prompt_index']) for r in q})
        flips = [p for p in prompts if winner(qmap[(p, 'V0')], ev) != winner(qmap[(p, 'V1')], ev)]
        check('VAE ' + ev + ' winner flips', flips == exp_flips and len(flips) == exp_count, f'{flips}')
        v0tr = sum(1 for r in q if r['variant'] == 'V0' and int(r[f'{ev}_truncated_repeats']) > 0); v1tr = sum(1 for r in q if r['variant'] == 'V1' and int(r[f'{ev}_truncated_repeats']) > 0)
        if ev == 'native': check('VAE native truncated arms 7 vs 6', (v0tr, v1tr) == (7, 6), f'{(v0tr, v1tr)}')
        else: check('VAE fallback truncated arms 8 vs 9', (v0tr, v1tr) == (8, 9), f'{(v0tr, v1tr)}')
    rows = qmap[(12, 'V0')]; r = next(r for r in rows.values() if r['slot_id'] == 'B_p012_c1')
    check('V0 ASR truncation record B_p012_c1 = 4/4 native repeats', int(r['native_truncated_repeats']) == 4 and int(r['fallback_truncated_repeats']) == 4)
    rep = load_json('vae_repeatability.json')
    check('VAE repeatability summary', rep['n_inputs'] == 51 and rep['v1']['all_5_steady_equal'] == 51 and rep['v1']['cross_process_equal'] == 51 and rep['v0']['two_process_inputs'] == 17 and rep['v0']['single_process_inputs'] == 34)
    return {'speedup': 14.603919649975651, 'n_pass': 51, 'min_snr': 109.11268399745525, 'pcm24_bit_equal': 0}


def verify_isa_hardware(expected):
    isa = load_json('isa_summary.json')
    check('ISA production B0: 16 v_dot4_i32_i8, 0 WMMA', isa['production_b0']['v_dot4_i32_i8_total'] == 16 and isa['production_b0']['v_wmma_total'] == 0 and isa['production_b0']['kernel'] == 'gemv_int8_block_kernel')
    check('ISA B1 clean/audit: 16 each', isa['b1_clean']['v_dot4_i32_i8_total'] == 16 and isa['b1_audit']['v_dot4_i32_i8_total'] == 16)
    check('ISA note: static only, not WMMA', 'static' in isa['method'].lower() and 'not measured' in isa['method'].lower())
    hw = load_json('hardware_identity.json')
    check('hardware RX 7900 XTX / gfx1100 / 24GB', hw['gpu']['name'] == 'AMD Radeon RX 7900 XTX' and hw['gpu']['gcn_arch'] == 'gfx1100' and hw['gpu']['total_memory_bytes'] == 25728102400)
    check('models hash pinning', hw['models']['base_model_sha256'] == '1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9' and hw['models']['int8_delta_sha256'] == '20a95c25c4d0ebdeea164661adcfb8a6677b2a0a208e58634aabedd40fd5086d' and hw['models']['vae_legacy_sha256'] == 'b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044')
    check('38 F07 sessions / 152 runs / 384 generation rows', hw['f07_session_count'] == 38 and hw['f07_runs'] == 152 and hw['generation_rows'] == 384)
    check('runtime ROCm 10.1 / torch 2.14+rocm10.1', '10.1.0' in hw['runtime']['rocm'] and hw['runtime']['torch'] == '2.14.0+rocm10.1.0')
    return {'gpu': hw['gpu']['name'], 'sessions': hw['f07_session_count']}


def run_tests():
    if str(BASE / 'scripts') not in sys.path: sys.path.insert(0, str(BASE / 'scripts'))
    loader = unittest.TestLoader(); suite = loader.discover(str(BASE / 'tests'), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=0, stream=io.StringIO()).run(suite)
    check('synthetic unit tests', result.wasSuccessful() and result.testsRun >= 6, f'run={result.testsRun} failures={len(result.failures)} errors={len(result.errors)}')
    return {'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors)}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--receipt'); ap.add_argument('--skip-tests', action='store_true')
    args = ap.parse_args()
    expected = load_json('results_expected.json')
    verify_manifest()
    scan_result = verify_strict_scan()
    tests = {'skipped': True} if args.skip_tests else run_tests()
    generation = verify_generation(expected); quality = verify_quality(expected); f07 = verify_f07(expected); natural = verify_natural(expected)
    replay = verify_replay_and_instrumented(expected); graph = verify_graph(expected); vae = verify_vae(expected); hw = verify_isa_hardware(expected)
    receipt = {'schema': 'yue2-rx7900xtx-closeout-local-verification/1', 'verdict': 'PASS', 'checks_passed': len(CHECKS), 'files_in_package': len(load_json('MANIFEST.json')['files']),
               'manifest_sha256': sha256_file(DATA / 'MANIFEST.json'), 'strict_scan': {'findings_total': scan_result['findings_total'], 'files_scanned': scan_result['files_scanned']},
               'python': platform.python_version(), 'numpy': np.__version__, 'tests': tests, 'generation': generation, 'f07': {'groups': {k: {'n_pairs': v['n_pairs'], 'ratio': v['speedup_ratio_of_sums'], 'ci95': v['ci95_ratio_of_sums']} for k, v in f07.items()}},
               'natural_rtf': natural, 'replay_instrumented': replay, 'graph': graph, 'vae': vae, 'isa_hardware': hw, 'verified_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if args.receipt: Path(args.receipt).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'verdict': 'PASS', 'checks_passed': len(CHECKS), 'files_in_package': receipt['files_in_package'], 'strict_scan_findings': 0,
                      'tests': tests, 'generation_weighted_rtf': generation['weighted_rtf'], 'f07': receipt['f07']['groups'],
                      'natural_rtf_ratio': natural['metrics']['rtf_ratio'], 'replay_ratio': replay['replay_ratio'], 'quant_ratio': replay['quant_ratio'],
                      'gemv_ratio': replay['gemv_ratio'], 'vae_speedup': vae['speedup'], 'graph': graph}, indent=1))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except AssertionError as exc:
        print('VERIFY FAIL: ' + str(exc), file=sys.stderr); sys.exit(1)
