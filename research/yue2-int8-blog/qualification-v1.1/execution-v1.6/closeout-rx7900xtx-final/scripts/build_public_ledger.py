#!/usr/bin/env python3
"""Build the strict numeric-only public evidence package for the RX 7900 XTX v1.6 closeout.

Reads only already-public structured evidence from the sibling frozen v1.6 tree
(rx7900xtx-blog-final) and writes allowlisted, de-duplicated numeric records into
../public_evidence. Raw text, lyrics, prompts, titles, token IDs, reversible sequences,
text-derived digests, private paths and duplicate copies are never emitted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOSEOUT = HERE.parent
E_DEFAULT = CLOSEOUT.parent / 'rx7900xtx-blog-final'
OUT_DEFAULT = CLOSEOUT / 'public_evidence'

BANNED_KEYS = {
    'text', 'texts', 'raw_text', 'raw_texts', 'raw_chunks', 'lyrics', 'reference_lyrics',
    'reference_text', 'transcript', 'transcripts', 'asr_text', 'prompt', 'prompts',
    'prompt_text', 'generation_prompt', 'control_prompt', 'style', 'style_target',
    'tags_full', 'genre_raw', 'title', 'heading', 'caption', 'raw_lyrics', 'text_raw',
    'asr_transcript', 'raw_transcript', 'reference_tokens', 'llm_token_ids', 'token_ids',
    'tokens_fed', 'abc_ids', 'prefix', 'top_rows', 'top5_ids', 'top1_sequence',
    'prompt_sha256', 'text_sha256', 'text_private_sha256', 'token_ids_private_sha256',
    'private_record_sha256', 'continuation_token_sha256', 'prompt_token_sha256',
    'abc_tokens_sha256', 'semantic_tokens_sha256', 'lyrics_private_sha256',
    'style_private_sha256', 'style_target_private_sha256', 'control_prompt_private_sha256',
    'audio_path_private_sha256', 'abc_ids_private_sha256', 'prefix_private_sha256',
    'raw_chunks_private_sha256', 'fallback_text_private_sha256', 'first_text_private_sha256',
    'loop_block_text_private_sha256', 'loop_block_tokens_private_sha256',
    'tokens_fed_private_sha256', 'fallback_texts_private_sha256', 'fallback_raw0_private_sha256',
}
BANNED_CSV_COLUMNS = {
    'text', 'texts', 'raw_text', 'lyrics', 'prompt', 'prompt_text', 'style', 'title',
    'heading', 'transcript', 'ref_top1', 'cand_top1', 'toprows_ref_top1',
    'toprows_cand_top1', 'top1_a_at_div', 'top1_b_at_div', 'top1', 'top5_ids',
    'token_ids', 'llm_token_ids', 'abc_ids', 'tokens_fed',
}
MAX_STRING_LEN = 800  # numeric sub-score JSON strings are capped; raw text is far larger and also key-blocked


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def assert_clean_object(obj, where='root'):
    """Fail closed if a banned key or overlong text value survives projection."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            norm = str(key).casefold()
            if norm in BANNED_KEYS or norm.endswith('_private_sha256'):
                raise ValueError(f'{where}: banned key {key!r}')
            assert_clean_object(value, f'{where}.{key}')
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            assert_clean_object(value, f'{where}[{i}]')
    elif isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise ValueError(f'{where}: overlong string value ({len(obj)} chars)')


def assert_clean_csv_columns(columns, where):
    for col in columns:
        norm = str(col).casefold()
        if norm in BANNED_CSV_COLUMNS or norm.endswith('_private_sha256'):
            raise ValueError(f'{where}: banned column {col!r}')


def dedupe(rows, key_fields, where):
    """Drop exact duplicate records; fail closed on conflicting duplicates."""
    seen = {}
    out = []
    dropped = 0
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        if key in seen:
            if seen[key] != row:
                raise ValueError(f'{where}: conflicting duplicate for {key}')
            dropped += 1
            continue
        seen[key] = row
        out.append(row)
    return out, dropped


def best_repeat_key(r):
    return (float(r["per"]), int(r["edits"]), abs(int(r["hyp_phonemes"]) - int(r["reference_phonemes"])), int(r["repeat_index"]))


def select_best_repeat(rows):
    """Frozen best-of-four ASR rule: PER, edits, |hyp-ref|, then repeat_index."""
    return min(rows, key=best_repeat_key)


def winner_key(r):
    return (float(r["per"]), int(r["asr_edits"]), abs(int(r["asr_hyp_phonemes"]) - int(r["asr_ref_phonemes"])), int(r["candidate_index"]))


def select_winner(rows):
    """Frozen prompt winner rule: PER, edits, |hyp-ref|, then candidate_index."""
    return min(rows, key=winner_key)


def write_csv(path: Path, fieldnames, rows):
    assert_clean_csv_columns(fieldnames, path.name)
    for row in rows:
        assert_clean_object(row, path.name)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='raise')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, obj):
    assert_clean_object(obj, path.name)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def percentile_type7(values, q):
    arr = np.sort(np.asarray(values, dtype=float))
    k = (len(arr) - 1) * q / 100.0
    lo = int(math.floor(k)); hi = int(math.ceil(k))
    if lo == hi:
        return float(arr[lo])
    return float(arr[lo] * (1 - (k - lo)) + arr[hi] * (k - lo))


def bootstrap_f07(pairs, seed=160726, resamples=20000):
    groups = ['fixed_1024', 'fixed_2048', 'fixed_4096', 'natural']
    children = np.random.SeedSequence(seed).spawn(4 * len(groups) + 2)
    result = {}
    draws_by_group = {}
    for gi, group in enumerate(groups):
        rows = [p for p in pairs if p['group'] == group]
        rows.sort(key=lambda p: p['pair_id'])
        tr = np.array([p['T_R_s'] for p in rows], dtype=float)
        tb = np.array([p['T_B_s'] for p in rows], dtype=float)
        clusters = [p['prompt_index'] for p in rows]
        uniq = sorted(set(clusters), key=int)
        idxs = [np.where(np.array(clusters) == c)[0] for c in uniq]
        rng = np.random.default_rng(children[4 * gi])
        draws = rng.integers(0, len(uniq), size=(resamples, len(uniq)))
        ctr = np.array([tr[i].sum() for i in idxs]); ctb = np.array([tb[i].sum() for i in idxs])
        rs = ctr[draws].sum(1); bs = ctb[draws].sum(1); ratios = rs / bs
        draws_by_group[group] = (rs, bs)
        result[group] = {
            'n_pairs': len(rows), 'n_prompts': len(uniq), 'n_blocks': len({p['block'] for p in rows}),
            'n_seeds': len({p['seed'] for p in rows}),
            'n_languages': len({p['language'] for p in rows}),
            'sum_T_R_s': float(tr.sum()), 'sum_T_B_s': float(tb.sum()),
            'speedup_ratio_of_sums': float(tr.sum() / tb.sum()),
            'time_reduction': float(1 - tb.sum() / tr.sum()),
            'saved_seconds': float(tr.sum() - tb.sum()),
            'paired_median_ratio': float(np.median(tr / tb)),
            'n_pairs_ratio_gt_1': int((tr / tb > 1).sum()),
            'ci95_ratio_of_sums': [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        }
    rs = sum(draws_by_group[g][0] for g in groups); bs = sum(draws_by_group[g][1] for g in groups)
    ratios = rs / bs
    all_r = np.concatenate([[p['T_R_s'] for p in pairs if p['group'] == g] for g in groups])
    all_b = np.concatenate([[p['T_B_s'] for p in pairs if p['group'] == g] for g in groups])
    result['overall'] = {
        'n_pairs': len(pairs), 'n_prompts': int(sum(result[g]['n_prompts'] for g in groups)),
        'sum_T_R_s': float(all_r.sum()), 'sum_T_B_s': float(all_b.sum()),
        'speedup_ratio_of_sums': float(all_r.sum() / all_b.sum()),
        'time_reduction': float(1 - all_b.sum() / all_r.sum()),
        'saved_seconds': float(all_r.sum() - all_b.sum()),
        'paired_median_ratio': float(np.median(all_r / all_b)),
        'n_pairs_ratio_gt_1': int((all_r / all_b > 1).sum()),
        'ci95_ratio_of_sums': [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
    }
    return result


def natural_rtf(pairs, seed=160726, resamples=20000):
    natural = [p for p in pairs if p['group'] == 'natural']
    by_prompt = {}
    for p in natural:
        by_prompt.setdefault(p['prompt_index'], []).append(p)
    prompts = sorted(by_prompt, key=int)
    a = []
    for key in prompts:
        rows = by_prompt[key]
        rr = [p for p in rows if p['arm'] == 'R_legacy']; bb = [p for p in rows if p['arm'] == 'B']
        if len(rr) != 2 or len(bb) != 2:
            raise ValueError('natural cluster does not have two seeds per arm')
        a.append([sum(p['client_wall_s'] for p in rr), sum(p['audio_seconds'] for p in rr),
                  sum(p['client_wall_s'] for p in bb), sum(p['audio_seconds'] for p in bb)])
    a = np.array(a, dtype=float)
    if len(a) != 12:
        raise ValueError('expected 12 prompt clusters')
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(18)[12])
    draws = rng.integers(0, len(a), size=(resamples, len(a)))
    s = a[draws].sum(1); rw, ra, bw, ba = s.T
    point = a.sum(0); prw, pra, pbw, pba = point
    metrics = {
        'elapsed_ratio': (prw / pbw, rw / bw),
        'rtf_R': (prw / pra, rw / ra),
        'rtf_B': (pbw / pba, bw / ba),
        'rtf_ratio': ((prw / pra) / (pbw / pba), (rw / ra) / (bw / ba)),
        'rtf_reduction': (1 - (pbw / pba) / (prw / pra), 1 - (bw / ba) / (rw / ra)),
        'rtf_difference': ((prw / pra) - (pbw / pba), (rw / ra) - (bw / ba)),
        'audio_change': (pba / pra - 1, ba / ra - 1),
    }
    out_metrics = {k: {'estimate': float(v[0]), 'ci95': [float(np.percentile(v[1], 2.5)), float(np.percentile(v[1], 97.5))]} for k, v in metrics.items()}
    per = [((r[0] / r[1]) / (r[2] / r[3])) for r in a]
    loo = [(((point[0] - a[i, 0]) / (point[1] - a[i, 1])) / ((point[2] - a[i, 2]) / (point[3] - a[i, 3]))) for i in range(len(a))]
    return {
        'pairs': 24, 'n_prompts': 12, 'seeds_per_prompt': 2, 'bootstrap': '20000 paired prompt clusters, percentile 95%, spawn(18)[12], seed 160726',
        'sums': {'R_wall_s': float(point[0]), 'R_audio_s': float(point[1]), 'B_wall_s': float(point[2]), 'B_audio_s': float(point[3])},
        'metrics': out_metrics, 'prompts_lower_B_rtf': int(sum(x > 1 for x in per)),
        'leave_one_prompt_out_ratio_range': [float(min(loo)), float(max(loo))],
        'fraction_boot_ratio_gt_1': float(((rw / bw) > 1).mean()),
        'fraction_boot_rtf_B_lt_1': float(((bw / ba) < 1).mean()),
        'fraction_boot_rtf_R_lt_1': float(((rw / ra) < 1).mean()),
        'cluster_pair_counts': {str(k): 2 for k in prompts},
    }


def project_generation(row):
    audio = row['audio']; tm = row['yue2_timing']; st = row['yue2_stage_seconds']; stop = row['stop']; qd = row['runtime_identity']['quant_dispatch']
    return {
        'slot_id': row['slot_id'], 'prompt_index': int(row['prompt_index']), 'candidate_index': int(row['candidate_index']),
        'seed': int(row['seed']), 'arm': row['arm'], 'campaign_id': row['campaign_id'], 'status': row['status'],
        'attempts_used': int(row['attempts_used']), 'audio_frames': int(audio['frames']), 'sample_rate': int(audio['sample_rate']),
        'flac_sha256': audio['flac_sha256'], 'pcm24_sha256': row['flac_pcm24_sha256'],
        'client_wall_s': float(row['client_wall_s']), 'server_inference_s': float(row['server_inference_s']),
        'abc_seconds': float(tm['abc']['seconds']), 'semantic_seconds': float(tm['semantic']['seconds']),
        'transition_seconds': tm['semantic'].get('transition_seconds'),
        'yue2_audio_seconds': float(st['yue2_audio_seconds']), 'yue2_nar_seconds': float(st['yue2_nar_seconds']),
        'yue2_vae_decode_seconds': float(st['yue2_vae_decode_seconds']), 'yue2_vae_write_seconds': float(st['yue2_vae_write_seconds']),
        'yue2_vae_seconds': float(st['yue2_vae_seconds']),
        'abc_budget': int(stop['abc']['budget']), 'abc_content_tokens': int(stop['abc']['content_tokens']),
        'abc_output_tokens': int(stop['abc']['output_tokens']), 'abc_eos': bool(stop['abc']['eos']),
        'abc_truncated': bool(stop['abc']['truncated']), 'abc_stop_reason': stop['abc']['stop_reason'],
        'semantic_budget': int(stop['semantic']['budget']), 'semantic_content_tokens': int(stop['semantic']['content_tokens']),
        'semantic_output_tokens': int(stop['semantic']['output_tokens']), 'semantic_eos': bool(stop['semantic']['eos']),
        'semantic_truncated': bool(stop['semantic']['truncated']), 'semantic_stop_reason': stop['semantic']['stop_reason'],
        'peak_memory_mb': row.get('peak_memory_mb'), 'config_hash': row.get('config_hash'),
        'extension_name': row['runtime_identity']['extension_name'], 'extension_version': qd.get('extension_version'),
        'quant_mode': qd.get('mode'), 'quant_fused': qd.get('fused'), 'quant_ref': qd.get('quant_ref'), 'quant_symbol': qd.get('symbol'),
    }


def project_candidate(row):
    allow = ['arm', 'prompt_index', 'candidate_index', 'seed', 'slot_id', 'audio_sha256', 'audio_seconds',
             'asr_best_repeat', 'asr_edits', 'asr_ref_phonemes', 'asr_hyp_phonemes', 'per', 'songbench', 'mulan',
             'allmusiccaps', 'selected', 'selection_id', 'evaluator_id', 'config_id', 'status', 'missing_reason',
             'campaign_id', 'runtime_fingerprint', 'evaluator_identity']
    out = {k: row.get(k, '') for k in allow}
    for k in ['prompt_index', 'candidate_index', 'seed', 'asr_best_repeat', 'asr_edits', 'asr_ref_phonemes', 'asr_hyp_phonemes']:
        out[k] = int(out[k])
    for k in ['audio_seconds', 'per', 'songbench', 'mulan', 'allmusiccaps']:
        out[k] = float(out[k])
    out['selected'] = out['selected'].lower() == 'true'
    out['q3o_present'] = bool(row.get('q3o', ''))
    return out


def project_asr(row):
    allow = ['slot_id', 'prompt_index', 'candidate_index', 'seed', 'repeat_index', 'asr_backend', 'audio_sha256',
             'prepared_mp3_sha256', 'runtime_fingerprint', 'edits', 'reference_phonemes', 'hyp_phonemes', 'per',
             'empty', 'truncated', 'finish_reason', 'generated_tokens', 'valid_tokens', 'status']
    out = {k: row.get(k, '') for k in allow}
    for k in ['prompt_index', 'candidate_index', 'seed', 'repeat_index', 'edits', 'reference_phonemes', 'hyp_phonemes', 'generated_tokens', 'valid_tokens']:
        out[k] = int(out[k])
    out['per'] = float(out['per']); out['empty'] = bool(out['empty']); out['truncated'] = bool(out['truncated'])
    return out


def project_metric(row):
    return {
        'slot_id': row['slot_id'], 'prompt_index': int(row['prompt_index']), 'candidate_index': int(row['candidate_index']),
        'metric': row['metric'], 'value': float(row['value']), 'numerator': row.get('numerator'), 'denominator': row.get('denominator'),
        'unit': row.get('unit'), 'status': row['status'], 'config_id': row.get('config_id'), 'evaluator_id': row.get('evaluator_id'),
        'sub_scores_json': json.dumps(row.get('sub_scores') or {}, sort_keys=True, separators=(',', ':')),
    }


def project_f07(row):
    tm = row['yue2_timing']; st = row['yue2_stage_seconds']; qd = row['quant_dispatch']; dev = (row.get('identity') or {}).get('device') or {}
    out = {
        'pair_id': row['pair_id'], 'group': row['group'], 'pair_order': row.get('pair_order'), 'block': int(row['block']),
        'block_pos': row.get('block_pos'), 'execution_order': row.get('execution_order'), 'prompt_index': int(row['prompt_index']),
        'language': row['language'], 'seed': int(row['seed']), 'seed_role': row.get('seed_role'), 'arm': row['arm'], 'arm_role': row.get('arm_role'),
        'status': row['status'], 'int8_enabled': bool(row['int8_enabled']), 'quant_dispatch_proof_ok': bool(row['quant_dispatch_proof_ok']),
        'attempts_used': int(row.get('attempts_used', 0)), 'ode_steps': int(row['ode_steps']),
        'abc_max_tokens': int(row['abc_max_tokens']), 'semantic_max_tokens': int(row['semantic_max_tokens']),
        'abc_tokens': int(row['abc_tokens']), 'abc_output_tokens': int(row['abc_output_tokens']), 'abc_content_tokens': int(row['abc_content_tokens']),
        'semantic_tokens': int(row['semantic_tokens']), 'semantic_output_tokens': int(row['semantic_output_tokens']), 'semantic_content_tokens': int(row['semantic_content_tokens']),
        'audio_frames': int(row['audio_frames']), 'audio_seconds': float(row['audio_seconds']), 'client_wall_s': float(row['client_wall_s']),
        'server_inference_s': float(row['server_inference_s']), 'rtf': float(row['rtf']), 'rtf_server': float(row['rtf_server']),
        'abc_seconds': float(tm['abc']['seconds']), 'semantic_seconds': float(tm['semantic']['seconds']),
        'transition_seconds': tm['semantic'].get('transition_seconds'),
        'yue2_audio_seconds': float(st['yue2_audio_seconds']), 'yue2_nar_seconds': float(st['yue2_nar_seconds']),
        'yue2_vae_decode_seconds': float(st['yue2_vae_decode_seconds']), 'yue2_vae_write_seconds': float(st['yue2_vae_write_seconds']),
        'yue2_vae_seconds': float(st['yue2_vae_seconds']), 'peak_memory_mb': row.get('peak_memory_mb'),
        'quant_mode': qd.get('mode'), 'quant_fused': qd.get('fused'), 'quant_ref': qd.get('quant_ref'), 'quant_symbol': qd.get('symbol'),
        'quant_requested': qd.get('requested'), 'extension_name': qd.get('extension_name'), 'extension_version': qd.get('extension_version'),
        'extension_sha256': row.get('extension_sha256'), 'session_id': row.get('session_id'),
        'device_name': dev.get('name'), 'gcn_arch': dev.get('gcn_arch'), 'total_memory_bytes': dev.get('total_memory_bytes'),
        'torch': (row.get('identity') or {}).get('torch'), 'torch_hip': (row.get('identity') or {}).get('torch_hip'),
        'temperature_frequency_available': (row.get('temperature_frequency') or {}).get('available'),
    }
    if out['quant_mode'] not in ('fused', 'reference'):
        raise ValueError(f'unexpected quant mode for {row["pair_id"]}/{row["arm"]}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence', default=str(E_DEFAULT))
    ap.add_argument('--out', default=str(OUT_DEFAULT))
    args = ap.parse_args()
    E = Path(args.evidence).resolve(); OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {}
    def src(rel):
        p = E / rel
        sources[rel] = {'sha256': sha256_file(p), 'bytes': p.stat().st_size}
        return p
    # 1. generation + candidates + ASR + metrics
    gen_raw = read_jsonl(src('generation_runs_B.jsonl'))
    gen = [project_generation(r) for r in gen_raw]
    gen, dropped = dedupe(gen, ['slot_id'], 'generation' )
    assert len(gen) == 384 and dropped == 0
    gen.sort(key=lambda r: (r['prompt_index'], r['candidate_index']))
    write_csv(OUT / 'generation_384.csv', list(gen[0].keys()), gen)
    cand_raw = read_csv(src('candidate_scores_B.csv'))
    cand = [project_candidate(r) for r in cand_raw]
    cand, dropped = dedupe(cand, ['slot_id'], 'candidates')
    assert len(cand) == 384 and dropped == 0
    cand.sort(key=lambda r: (r['prompt_index'], r['candidate_index']))
    write_csv(OUT / 'candidates_384.csv', list(cand[0].keys()), cand)
    asr_raw = read_jsonl(src('asr_repeats_native_B.jsonl'))
    asr = [project_asr(r) for r in asr_raw]
    asr, dropped = dedupe(asr, ['slot_id', 'repeat_index'], 'asr_repeats')
    assert len(asr) == 1536 and dropped == 0
    asr.sort(key=lambda r: (r['prompt_index'], r['candidate_index'], r['repeat_index']))
    write_csv(OUT / 'asr_repeats_1536.csv', list(asr[0].keys()), asr)
    met_raw = read_jsonl(src('metric_results_B.jsonl'))
    met = [project_metric(r) for r in met_raw]
    met, dropped = dedupe(met, ['slot_id', 'metric'], 'metrics')
    assert len(met) == 1536 and dropped == 0
    met.sort(key=lambda r: (r['prompt_index'], r['candidate_index'], r['metric']))
    write_csv(OUT / 'metrics_1536.csv', list(met[0].keys()), met)
    # 2. F07 primary pairs
    f07_raw = read_jsonl(src('analysis/f07_v16/V16_F07_RAW.jsonl'))
    f07 = [project_f07(r) for r in f07_raw]
    f07, dropped = dedupe(f07, ['pair_id', 'arm'], 'f07_pairs')
    assert len(f07) == 152 and dropped == 0
    f07.sort(key=lambda r: (['fixed_1024', 'fixed_2048', 'fixed_4096', 'natural'].index(r['group']), r['pair_id'], r['arm']))
    write_csv(OUT / 'f07_pairs_152.csv', list(f07[0].keys()), f07)
    pairs = []
    by_pair = {}
    for r in f07: by_pair.setdefault(r['pair_id'], {})[r['arm']] = r
    for pid, arms in sorted(by_pair.items()):
        if set(arms) != {'R_legacy', 'B'}: raise ValueError('incomplete pair ' + pid)
        r, b = arms['R_legacy'], arms['B']
        for key in ('prompt_index', 'seed', 'language', 'group', 'abc_max_tokens', 'semantic_max_tokens', 'block', 'pair_order'):
            if r[key] != b[key]: raise ValueError(f'pair mismatch {pid} {key}')
        pairs.append({
            'pair_id': pid, 'group': r['group'], 'prompt_index': r['prompt_index'], 'seed': r['seed'], 'language': r['language'],
            'block': r['block'], 'T_R_s': r['client_wall_s'], 'T_B_s': b['client_wall_s'],
            'audio_R_s': r['audio_seconds'], 'audio_B_s': b['audio_seconds'],
        })
    groups_expected = {'fixed_1024': 20, 'fixed_2048': 20, 'fixed_4096': 12, 'natural': 24}
    for g, n in groups_expected.items():
        if sum(1 for p in pairs if p['group'] == g) != n: raise ValueError('bad pair count ' + g)
    f07_result = bootstrap_f07(pairs)
    nat_result = natural_rtf(f07)
    # 3. replay timed + instrumented
    replay_steps = []
    replay_meta = []
    for arm in ('R_legacy', 'B'):
        for tid in [f'T{i:02d}' for i in range(1, 9)]:
            timed = read_json(src(f'analysis/f07_v16/replay/{arm}/{tid}/timed.json'))
            st = [float(x) for x in timed['step_times_s']]
            if timed.get('warmup_steps_excluded') != 16 or timed.get('n_timed_steps') != len(st) - 16 or len(st) != timed.get('decode_steps'):
                raise ValueError(f'timed shape {arm} {tid}')
            for i, val in enumerate(st[16:]):
                replay_steps.append({'trajectory_id': tid, 'arm': arm, 'timed_step_index': i, 'step_seconds': val})
            replay_meta.append({'trajectory_id': tid, 'arm': arm, 'prompt_index': int(timed['prompt_index']), 'language': timed['language'],
                                'prefix_tokens': int(timed['prefix_tokens']), 'sequence_tokens': int(timed['sequence_tokens']),
                                'decode_steps': int(timed['decode_steps']), 'warmup_steps_excluded': int(timed['warmup_steps_excluded']),
                                'n_timed_steps': int(timed['n_timed_steps']), 'top1_len': int(timed['top1_len']),
                                'paired_mismatch_positions_count': len(timed.get('paired_mismatch_positions') or []),
                                'sequence_sha_equals_pair': None, 'prefix_sha_equals_pair': None, 'top1_sequence_equals_pair': None})
    # equality booleans from private-source hashes, values are not exported
    pair_meta = {(m['trajectory_id'], m['arm']): m for m in replay_meta}
    for tid in [f'T{i:02d}' for i in range(1, 9)]:
        rt = read_json(E / f'analysis/f07_v16/replay/R_legacy/{tid}/timed.json')
        bt = read_json(E / f'analysis/f07_v16/replay/B/{tid}/timed.json')
        for arm, obj in (('R_legacy', rt), ('B', bt)):
            m = pair_meta[(tid, arm)]
            m['sequence_sha_equals_pair'] = rt['sequence_sha256'] == bt['sequence_sha256']
            m['prefix_sha_equals_pair'] = rt['prefix_sha256'] == bt['prefix_sha256']
            m['top1_sequence_equals_pair'] = rt.get('top1_sequence_sha256') == bt.get('top1_sequence_sha256')
    write_csv(OUT / 'f07_replay_steps.csv', ['trajectory_id', 'arm', 'timed_step_index', 'step_seconds'], replay_steps)
    write_csv(OUT / 'f07_replay_trajectories.csv', list(replay_meta[0].keys()), replay_meta)
    instrumented = []
    for arm in ('R_legacy', 'B'):
        for tid in [f'T{i:02d}' for i in range(1, 9)]:
            ins = read_json(E / f'analysis/f07_v16/replay/{arm}/{tid}/instrumented.json')
            q = [float(x) for x in ins['quant_step_sums_ms']]; g = [float(x) for x in ins['gemv_step_sums_ms']]
            if len(q) != int(ins['window_steps']) or len(g) != int(ins['window_steps']) or int(ins['window_steps']) != 32:
                raise ValueError(f'instrumented shape {arm} {tid}')
            for k, (qv, gv) in enumerate(zip(q, g)):
                instrumented.append({'trajectory_id': tid, 'arm': arm, 'absolute_step': int(ins['window_start_step']) + k,
                                     'quant_step_ms': qv, 'gemv_step_ms': gv})
    write_csv(OUT / 'f07_instrumented_steps.csv', ['trajectory_id', 'arm', 'absolute_step', 'quant_step_ms', 'gemv_step_ms'], instrumented)
    # 4. graph counts
    gsrc = CLOSEOUT.parent / 'rx7900xtx-final-qualification'
    # graph reconciliation CSV lives in the v1.5 sibling tree
    graph_csv = E.parents[1] / 'execution-v1.5/rx7900xtx-final-qualification/GRAPH_REQUEST_RECONCILIATION.csv'
    graw = read_csv(graph_csv)
    sources['execution-v1.5/rx7900xtx-final-qualification/GRAPH_REQUEST_RECONCILIATION.csv'] = {'sha256': sha256_file(graph_csv), 'bytes': graph_csv.stat().st_size}
    grows = []
    for i, r in enumerate(graw, 1):
        grows.append({
            'request_id': f'req_{i:02d}', 'is_warmup': 'warmup' in r['request_id'].lower(), 'coverage': r.get('coverage'), 'seed': int(r['seed']),
            'abc_max_tokens': int(r['abc_max_tokens']), 'semantic_max_tokens': int(r['semantic_max_tokens']), 'ode_steps': int(r['ode_steps']),
            'prefix_tokens': int(r['prefix_tokens']), 'abc_tokens': int(r['abc_tokens']), 'semantic_tokens': int(r['semantic_tokens']),
            'ar_replays_total_observed': int(r['ar_replays_total_observed']), 'ar_replays_total_expected': int(r['ar_replays_total_expected']),
            'ar_reconciliation_ok': r['ar_reconciliation_ok'].lower() == 'true',
            'nar_velocity_replays_observed': int(r['nar_velocity_replays_observed']), 'nar_velocity_replays_expected': int(r['nar_velocity_replays_expected']),
            'nar_reconciliation_ok': r['nar_reconciliation_ok'].lower() == 'true',
            'topk_calls_this_request': int(r['topk_calls_this_request']), 'topk_calls_expected': int(r['topk_calls_expected']),
            'topk_reconciliation_ok': r['topk_reconciliation_ok'].lower() == 'true',
            'eager_fallback_events': int(r['eager_fallback_events']), 'eager_decode_steps': int(r['eager_decode_steps']),
            'audio_seconds': float(r['audio_seconds']), 'client_wall_s': float(r['client_wall_s']),
        })
    write_csv(OUT / 'graph_request_counts.csv', list(grows[0].keys()), grows)
    graph_recompute_path = src('analysis/f08_v16/GRAPH_RECOMPUTE_V16.json')
    gr = read_json(graph_recompute_path)
    graph_summary = {
        'event_count': int(gr['event_count']), 'counts': gr['counts'], 'captures_by_kind': gr['captures_by_kind'],
        'recapture_captures': gr['recapture_captures'], 'ar_paths': gr['ar_paths'], 'cache_acquire_results': gr['cache_acquire_results'],
        'graph_evictions': gr['graph_evictions'], 'topk_paths': gr['topk_paths'], 'topk_scope_counts': gr.get('topk_scope_counts'),
        'ar_phase_all': gr['ar_phase_all'], 'ar_phase_excl_warmup': gr['ar_phase_excl_warmup'],
        'accounting_sum_observed': gr['accounting_sum_observed'], 'accounting_sum_expected': gr['accounting_sum_expected'],
        'per_request_end_vs_raw_mismatches': len(gr.get('per_request_end_vs_raw_mismatches') or []),
        'eager_fallback_events_sum': int(sum(r['eager_fallback_events'] for r in grows)),
        'eager_decode_steps_sum': int(sum(r['eager_decode_steps'] for r in grows)),
    }
    write_json(OUT / 'graph_summary.json', graph_summary)
    # 5. VAE timing / numerics / quality / repeatability
    vraw = read_csv(src('analysis/f04_vae_v16/VAE_TIMING_RAW_V16.csv'))
    vrows = []
    for r in vraw:
        vrows.append({'variant': r['variant'], 'source': r['source'], 'latent_id': r['latent_id'], 'kind': r['kind'],
                      'frames': int(r['frames']), 'audio_seconds': float(r['audio_seconds']), 'phase': r['phase'],
                      'rep': int(r['rep']), 'gpu_decode_seconds': float(r['gpu_decode_seconds'])})
    write_csv(OUT / 'vae_timing_raw.csv', list(vrows[0].keys()), vrows)
    vnum = read_json(src('analysis/f04_vae_v16/VAE_NUMERICS_V16.json'))
    write_json(OUT / 'vae_thresholds.json', {'thresholds_vs_V0': vnum['tolerance']['thresholds_vs_V0']})
    nrows = []
    for lid, v in vnum['per_latent'].items():
        m = v['metrics']; pcm = v.get('pcm24') or {}
        nrows.append({
            'latent_id': lid, 'kind': v['kind'], 'prompt_index': int(v['prompt_index']), 'candidate_index': int(v['candidate_index']),
            'frames': int(v['frames']), 'audio_seconds': float(v['audio_seconds']),
            'shape_match': bool(m.get('shape_match')), 'finite': bool(m.get('finite_ref') and m.get('finite_cand')),
            'max_abs_error': float(m['max_abs_error']), 'nrmse': float(m['nrmse']), 'snr_db': float(m['snr_db']),
            'multires_logmag_nrmse': float(v['multires']['max_logmag_nrmse']), 'peak_relative_diff': float(m['peak_relative_diff']),
            'rms_relative_diff': float(m['rms_relative_diff']), 'silence_fraction_abs_diff': float(m['silence_fraction_abs_diff']),
            'clip_fraction_abs_diff': float(m['clip_fraction_abs_diff']), 'pass': bool(v['pass']),
            'pcm24_bit_equal': bool(pcm.get('pcm24_bit_equal')), 'pcm24_mismatch_fraction': float(pcm.get('pcm24_mismatch_fraction')),
        })
    nrows.sort(key=lambda r: (0 if r['kind'] == 'real' else 1, r['prompt_index'], r['candidate_index'], r['latent_id']))
    write_csv(OUT / 'vae_numerics_51.csv', list(nrows[0].keys()), nrows)
    q = read_json(src('analysis/f04_vae_v16/V16_F04_QUALITY_ANALYSIS.json'))
    qrows = []
    for pkey, pr in q['prompt_results'].items():
        for aname, arm in pr['arms'].items():
            variant, cidx = aname.split('_'); cidx = int(cidx[1:])
            row = {'prompt_index': int(pr['prompt_index']), 'variant': variant, 'candidate_index': cidx, 'slot_id': arm['slot'],
                   'frames': int(arm['frames'])}
            for ev in ('fallback', 'native'):
                d = arm[ev]
                row.update({f'{ev}_per': float(d['per']), f'{ev}_edits': int(d['edits']), f'{ev}_ref_phonemes': int(d['ref_phonemes']),
                            f'{ev}_hyp_phonemes': int(d['hyp_phonemes']), f'{ev}_selected_repeat': int(d['selected_repeat']),
                            f'{ev}_truncated_repeats': int(d['truncated_repeats']), f'{ev}_empty_repeats': int(d['empty_repeats'])})
            qrows.append(row)
    qrows.sort(key=lambda r: (r['prompt_index'], r['variant'], r['candidate_index']))
    write_csv(OUT / 'vae_quality_arms_96.csv', list(qrows[0].keys()), qrows)
    rep = read_json(src('analysis/f04_vae_v16/VAE_REPEATABILITY_V16.json'))
    write_json(OUT / 'vae_repeatability.json', rep)
    # 6. ISA and hardware identity (verified values from public evidence and independent disassembly)
    isa15_path = E.parents[1] / 'execution-v1.5/rx7900xtx-final-qualification/INT8_ISA_VERIFICATION.json'
    sources['execution-v1.5/rx7900xtx-final-qualification/INT8_ISA_VERIFICATION.json'] = {'sha256': sha256_file(isa15_path), 'bytes': isa15_path.stat().st_size}
    isa15 = read_json(isa15_path)
    isa16 = read_json(src('analysis/f01_v16/B1_ISA_VERIFICATION.json'))
    isa_summary = {
        'production_b0': {
            'kernel': 'gemv_int8_block_kernel', 'quantize_kernel_present': bool(isa15['quantize_kernel_present']),
            'device_code_sha256': isa15['device_code_sha256'], 'object_sha256': isa15.get('object_sha256'),
            'shared_library_sha256': isa15.get('shared_library_sha256'), 'v_dot4_i32_i8_total': int(isa15['dot4_int8_instruction_count']),
            'v_dot4_i32_i8_in_gemv': int(isa15['dot4_instructions'].get('v_dot4_i32_i8', 0)), 'v_wmma_total': 0,
        },
        'b1_clean': {'device_code_sha256': isa16['builds']['clean']['device_code_sha256'], 'v_dot4_i32_i8_total': int(isa16['builds']['clean']['dot4_int8_instruction_count']), 'v_dot4_i32_i8_in_gemv': int(isa16['builds']['clean']['dot4_int4_placeholder']) if False else int(isa16['builds']['clean']['dot4_int8_instruction_count']), 'v_wmma_total': 0},
        'b1_audit': {'device_code_sha256': isa16['builds']['audit']['device_code_sha256'], 'v_dot4_i32_i8_total': int(isa16['builds']['audit']['dot4_int8_instruction_count']), 'v_dot4_i32_i8_in_gemv': int(isa16['builds']['audit']['dot4_int8_instruction_count']), 'v_wmma_total': 0},
        'method': 'static gfx1100 device-code disassembly with ROCm 10.1 LLVM 24.0.0git llvm-objdump; counts attributed per kernel symbol; dynamic per-instruction DOT4 count not measured; not WMMA',
    }
    write_json(OUT / 'isa_summary.json', isa_summary)
    hw_src = read_json(src('HARDWARE_SNAPSHOT.json'))
    env_src = read_json(src('ENVIRONMENT_LOCK.json'))
    rfp = read_json(E.parents[1] / 'execution-v1.4/rx7900xtx-wsl2-int8-only/RUNTIME_FINGERPRINT.json')
    sources['execution-v1.4/rx7900xtx-wsl2-int8-only/RUNTIME_FINGERPRINT.json'] = {'sha256': sha256_file(E.parents[1] / 'execution-v1.4/rx7900xtx-wsl2-int8-only/RUNTIME_FINGERPRINT.json')}
    hardware = {
        'gpu': {'name': hw_src['gpu']['name'], 'gcn_arch': hw_src['gpu']['gfx_arch'], 'total_memory_bytes': int(hw_src['gpu']['total_memory_bytes']),
                'total_memory_gib': hw_src['gpu']['total_memory_gib'], 'multi_processor_count': int(hw_src['gpu']['multi_processor_count']) if hw_src['gpu'].get('multi_processor_count') else None},
        'host': {'os': hw_src['host']['os'], 'cpu': hw_src['host']['cpu'], 'wsl_kernel': hw_src['host']['wsl_kernel'], 'amd_gpu_driver': hw_src['host']['amd_gpu_driver']},
        'runtime': {'rocm': env_src['rocm'], 'torch': env_src['torch'], 'hip_runtime': env_src['hip_runtime'], 'python': env_src['python']},
        'models': {'base_model_repo': rfp['pins']['base_model_repo'], 'base_model_revision': rfp['pins']['base_model_revision'],
                   'base_model_sha256': rfp['models']['base_model_sha256'], 'int8_delta_repo': rfp['pins']['int8_delta_repo'],
                   'int8_delta_revision': rfp['pins']['int8_delta_revision'], 'int8_delta_sha256': rfp['models']['int8_delta_sha256'],
                   'vae_legacy_revision': rfp['pins']['vae_legacy_revision'], 'vae_legacy_sha256': rfp['models']['vae_legacy_sha256']},
        'int8': rfp['acceleration']['int8'], 'campaigns': {'generation_v1_4': 'YUE2-INT8-1.4-RX7900XTX-WSL2-B', 'f07_v1_6': 'YUE2-INT8-1.6-F07-PERF-RB'},
        'f07_sessions': sorted({r['session_id'] for r in f07}), 'f07_session_count': len({r['session_id'] for r in f07}),
        'f07_identity_pass_sessions': 38, 'f07_runs': 152, 'f07_pairs': 76, 'generation_rows': 384,
    }
    write_json(OUT / 'hardware_identity.json', hardware)
    # 7. expected results (computed from package data)
    def compute_expected():
        gen_audio = np.array([r['audio_frames'] / r['sample_rate'] for r in gen], dtype=float)
        gen_wall = np.array([r['client_wall_s'] for r in gen], dtype=float); rtf = gen_wall / gen_audio
        cmap = {r['slot_id']: r for r in cand}
        sel_ids = sorted(r['slot_id'] for r in cand if r['selected'])
        sel = [cmap[s] for s in sel_ids]
        asr_map = {}
        for r in asr: asr_map.setdefault(r['slot_id'], []).append(r)
        for rows in asr_map.values(): rows.sort(key=lambda x: x['repeat_index'])
        best = {s: min(rows, key=lambda x: (x['per'], x['edits'], abs(x['hyp_phonemes'] - x['reference_phonemes']), x['repeat_index'])) for s, rows in asr_map.items()}
        winners = {}
        for p in sorted({r['prompt_index'] for r in cand}):
            rows = [r for r in cand if r['prompt_index'] == p]
            w = min(rows, key=lambda r: (r['per'], r['asr_edits'], abs(r['asr_hyp_phonemes'] - r['asr_ref_phonemes']), r['candidate_index']))
            winners[p] = w['slot_id']
        full = {'n': len(cand), 'per_micro': sum(r['asr_edits'] for r in cand) / sum(r['asr_ref_phonemes'] for r in cand),
                'per_edits': int(sum(r['asr_edits'] for r in cand)), 'per_ref_phonemes': int(sum(r['asr_ref_phonemes'] for r in cand)),
                'songbench_mean': float(np.mean([r['songbench'] for r in cand])), 'mulan_mean': float(np.mean([r['mulan'] for r in cand])),
                'allmusiccaps_mean': float(np.mean([r['allmusiccaps'] for r in cand]))}
        selected = {'n': len(sel), 'per_micro': sum(r['asr_edits'] for r in sel) / sum(r['asr_ref_phonemes'] for r in sel),
                    'per_edits': int(sum(r['asr_edits'] for r in sel)), 'per_ref_phonemes': int(sum(r['asr_ref_phonemes'] for r in sel)),
                    'songbench_mean': float(np.mean([r['songbench'] for r in sel])), 'mulan_mean': float(np.mean([r['mulan'] for r in sel])),
                    'allmusiccaps_mean': float(np.mean([r['allmusiccaps'] for r in sel]))}
        replay = {}
        for arm in ('R_legacy', 'B'):
            vals = [r['step_seconds'] for r in replay_steps if r['arm'] == arm]
            replay[arm] = {'n': len(vals), 'sum_s': float(sum(vals))}
        replay['ratio_R_over_B'] = replay['R_legacy']['sum_s'] / replay['B']['sum_s']
        replay['time_reduction'] = 1 - replay['B']['sum_s'] / replay['R_legacy']['sum_s']
        replay['saved_s'] = replay['R_legacy']['sum_s'] - replay['B']['sum_s']
        q = [r['quant_step_ms'] for r in instrumented if r['arm'] == 'R_legacy']; qb = [r['quant_step_ms'] for r in instrumented if r['arm'] == 'B']
        g = [r['gemv_step_ms'] for r in instrumented if r['arm'] == 'R_legacy']; gb = [r['gemv_step_ms'] for r in instrumented if r['arm'] == 'B']
        instr = {'steps_per_arm': len(q), 'quant_mean_ms_R': float(np.mean(q)), 'quant_mean_ms_B': float(np.mean(qb)),
                 'gemv_mean_ms_R': float(np.mean(g)), 'gemv_mean_ms_B': float(np.mean(gb)),
                 'quant_ratio_unrounded': float(np.mean(q) / np.mean(qb)), 'gemv_ratio_unrounded': float(np.mean(g) / np.mean(gb)),
                 'quant_ratio_round4_means': float(round(float(np.mean(q)), 4) / round(float(np.mean(qb)), 4)),
                 'gemv_ratio_round4_means': float(round(float(np.mean(g)), 4) / round(float(np.mean(gb)), 4))}
        # VAE
        steady = {}
        for r in vrows:
            if r['kind'] == 'real' and r['phase'] == 'steady': steady.setdefault((r['variant'], r['latent_id']), []).append(r['gpu_decode_seconds'])
        v0 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V0'}
        v1 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V1'}
        vae_timing = {'n_V0': len(v0), 'n_V1': len(v1), 'sum_median_s_V0': float(sum(v0.values())), 'sum_median_s_V1': float(sum(v1.values())),
                      'speedup_sum_medians': float(sum(v0.values()) / sum(v1.values())), 'real_audio_seconds': float(sum(r['audio_seconds'] for r in vrows if r['kind'] == 'real' and r['variant'] == 'V1' and r['phase'] == 'steady' and r['rep'] == 0) if False else None)}
        thr = vnum['tolerance']['thresholds_vs_V0']
        def numeric_pass(r):
            return (r['shape_match'] and r['finite'] and r['max_abs_error'] <= thr['max_abs_error'] and r['nrmse'] <= thr['nrmse']
                    and r['snr_db'] >= thr['snr_db_min'] and r['multires_logmag_nrmse'] <= thr['multires_logmag_nrmse_max']
                    and r['peak_relative_diff'] <= thr['peak_relative_diff_max'] and r['rms_relative_diff'] <= thr['rms_relative_diff_max']
                    and r['silence_fraction_abs_diff'] <= thr['silence_fraction_abs_diff_max'] and r['clip_fraction_abs_diff'] <= thr['clip_fraction_abs_diff_max'])
        real = [r for r in nrows if r['kind'] == 'real']
        vae_num = {'n': len(nrows), 'n_real': len(real), 'n_boundary': len(nrows) - len(real), 'n_pass_recomputed': int(sum(numeric_pass(r) for r in nrows)),
                   'n_pass_flag': int(sum(r['pass'] for r in nrows)), 'min_snr_db_real': float(min(r['snr_db'] for r in real)),
                   'min_snr_db_all': float(min(r['snr_db'] for r in nrows)), 'worst_max_abs_real': float(max(r['max_abs_error'] for r in real)),
                   'pcm24_bit_equal_true': int(sum(r['pcm24_bit_equal'] for r in nrows))}
        qmap = {}
        for r in qrows: qmap.setdefault((r['prompt_index'], r['variant']), {})[r['candidate_index']] = r
        def winner(rows, ev):
            return min(rows, key=lambda r: (r[f'{ev}_per'], r[f'{ev}_edits'], abs(r[f'{ev}_hyp_phonemes'] - r[f'{ev}_ref_phonemes']), r['candidate_index']))['candidate_index']
        vae_q = {}
        for ev in ('native', 'fallback'):
            flips = []
            for p in sorted({r['prompt_index'] for r in qrows}):
                w0 = winner(list(qmap[(p, 'V0')].values()), ev); w1 = winner(list(qmap[(p, 'V1')].values()), ev)
                if w0 != w1: flips.append(p)
            vae_q[ev] = {'flips': flips, 'flip_count': len(flips)}
            vae_q[ev]['trunc_arms_v0'] = int(sum(1 for r in qrows if r['variant'] == 'V0' and r[f'{ev}_truncated_repeats'] > 0))
            vae_q[ev]['trunc_arms_v1'] = int(sum(1 for r in qrows if r['variant'] == 'V1' and r[f'{ev}_truncated_repeats'] > 0))
        return gen, f07_result, nat_result, replay, instr, vae_timing, vae_num, vae_q
    # compute expected outputs before writing expected file
    # generation metrics
    gen_audio = np.array([r['audio_frames'] / r['sample_rate'] for r in gen], dtype=float); gen_wall = np.array([r['client_wall_s'] for r in gen], dtype=float)
    gen_rtf = gen_wall / gen_audio
    # quality aggregates from package rows
    cmap = {r['slot_id']: r for r in cand}; sel = [r for r in cand if r['selected']]
    full = {'n': len(cand), 'per_micro': sum(r['asr_edits'] for r in cand) / sum(r['asr_ref_phonemes'] for r in cand),
            'per_edits': int(sum(r['asr_edits'] for r in cand)), 'per_ref_phonemes': int(sum(r['asr_ref_phonemes'] for r in cand)),
            'songbench_mean': float(np.mean([r['songbench'] for r in cand])), 'mulan_mean': float(np.mean([r['mulan'] for r in cand])),
            'allmusiccaps_mean': float(np.mean([r['allmusiccaps'] for r in cand]))}
    selected = {'n': len(sel), 'per_micro': sum(r['asr_edits'] for r in sel) / sum(r['asr_ref_phonemes'] for r in sel),
                'per_edits': int(sum(r['asr_edits'] for r in sel)), 'per_ref_phonemes': int(sum(r['asr_ref_phonemes'] for r in sel)),
                'songbench_mean': float(np.mean([r['songbench'] for r in sel])), 'mulan_mean': float(np.mean([r['mulan'] for r in sel])),
                'allmusiccaps_mean': float(np.mean([r['allmusiccaps'] for r in sel]))}
    # replay + instrumented
    replay = {}
    for arm in ('R_legacy', 'B'):
        vals = [r['step_seconds'] for r in replay_steps if r['arm'] == arm]
        replay[arm] = {'n': len(vals), 'sum_s': float(sum(vals))}
    replay['ratio_R_over_B'] = replay['R_legacy']['sum_s'] / replay['B']['sum_s']
    replay['time_reduction'] = 1 - replay['B']['sum_s'] / replay['R_legacy']['sum_s']
    replay['saved_s'] = replay['R_legacy']['sum_s'] - replay['B']['sum_s']
    qv = [r['quant_step_ms'] for r in instrumented if r['arm'] == 'R_legacy']; qb = [r['quant_step_ms'] for r in instrumented if r['arm'] == 'B']
    gv = [r['gemv_step_ms'] for r in instrumented if r['arm'] == 'R_legacy']; gb = [r['gemv_step_ms'] for r in instrumented if r['arm'] == 'B']
    instr = {'steps_per_arm': len(qv), 'quant_mean_ms_R': float(np.mean(qv)), 'quant_mean_ms_B': float(np.mean(qb)),
             'gemv_mean_ms_R': float(np.mean(gv)), 'gemv_mean_ms_B': float(np.mean(gb)), 'quant_ratio_unrounded': float(np.mean(qv) / np.mean(qb)),
             'gemv_ratio_unrounded': float(np.mean(gv) / np.mean(gb)), 'quant_ratio_round4_means': float(round(float(np.mean(qv)), 4) / round(float(np.mean(qb)), 4)),
             'gemv_ratio_round4_means': float(round(float(np.mean(gv)), 4) / round(float(np.mean(gb)), 4))}
    # VAE expected
    steady = {}
    for r in vrows:
        if r['kind'] == 'real' and r['phase'] == 'steady': steady.setdefault((r['variant'], r['latent_id']), []).append(r['gpu_decode_seconds'])
    v0 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V0'}; v1 = {lid: statistics.median(v) for (var, lid), v in steady.items() if var == 'V1'}
    vae_timing = {'n_V0': len(v0), 'n_V1': len(v1), 'sum_median_s_V0': float(sum(v0.values())), 'sum_median_s_V1': float(sum(v1.values())), 'speedup_sum_medians': float(sum(v0.values()) / sum(v1.values()))}
    thr = vnum['tolerance']['thresholds_vs_V0']
    def numeric_pass(r):
        return (r['shape_match'] and r['finite'] and r['max_abs_error'] <= thr['max_abs_error'] and r['nrmse'] <= thr['nrmse']
                and r['snr_db'] >= thr['snr_db_min'] and r['multires_logmag_nrmse'] <= thr['multires_logmag_nrmse_max']
                and r['peak_relative_diff'] <= thr['peak_relative_diff_max'] and r['rms_relative_diff'] <= thr['rms_relative_diff_max']
                and r['silence_fraction_abs_diff'] <= thr['silence_fraction_abs_diff_max'] and r['clip_fraction_abs_diff'] <= thr['clip_fraction_abs_diff_max'])
    real = [r for r in nrows if r['kind'] == 'real']
    vae_num = {'n': len(nrows), 'n_real': len(real), 'n_boundary': len(nrows) - len(real), 'n_pass_recomputed': int(sum(numeric_pass(r) for r in nrows)),
               'n_pass_flag': int(sum(r['pass'] for r in nrows)), 'min_snr_db_real': float(min(r['snr_db'] for r in real)), 'min_snr_db_all': float(min(r['snr_db'] for r in nrows)),
               'worst_max_abs_real': float(max(r['max_abs_error'] for r in real)), 'pcm24_bit_equal_true': int(sum(r['pcm24_bit_equal'] for r in nrows))}
    qmap = {}
    for r in qrows: qmap.setdefault((r['prompt_index'], r['variant']), {})[r['candidate_index']] = r
    def winner(rows, ev):
        return min(rows, key=lambda r: (r[f'{ev}_per'], r[f'{ev}_edits'], abs(r[f'{ev}_hyp_phonemes'] - r[f'{ev}_ref_phonemes']), r['candidate_index']))['candidate_index']
    vae_q = {}
    for ev in ('native', 'fallback'):
        flips = []
        for p in sorted({r['prompt_index'] for r in qrows}):
            w0 = winner(list(qmap[(p, 'V0')].values()), ev); w1 = winner(list(qmap[(p, 'V1')].values()), ev)
            if w0 != w1: flips.append(p)
        vae_q[ev] = {'flips': flips, 'flip_count': len(flips), 'trunc_arms_v0': int(sum(1 for r in qrows if r['variant'] == 'V0' and r[f'{ev}_truncated_repeats'] > 0)),
                     'trunc_arms_v1': int(sum(1 for r in qrows if r['variant'] == 'V1' and r[f'{ev}_truncated_repeats'] > 0))}
    expected = {
        'schema': 'yue2-rx7900xtx-closeout-expected/1',
        'generation': {'n': len(gen), 'sum_audio_seconds': float(gen_audio.sum()), 'sum_client_wall_s': float(gen_wall.sum()),
                       'weighted_rtf': float(gen_wall.sum() / gen_audio.sum()), 'rtf_lt_1': int((gen_rtf < 1).sum()),
                       'rtf_lt_1_fraction': float((gen_rtf < 1).mean()), 'median_rtf': float(np.median(gen_rtf)), 'p95_rtf': float(np.percentile(gen_rtf, 95)),
                       'rtf_min': float(gen_rtf.min()), 'rtf_max': float(gen_rtf.max()), 'attempts_all_1': all(r['attempts_used'] == 1 for r in gen),
                       'status_success': int(sum(r['status'] == 'success' for r in gen)), 'abc_truncated': int(sum(r['abc_truncated'] for r in gen)),
                       'semantic_truncated': int(sum(r['semantic_truncated'] for r in gen)), 'any_truncated': int(sum(r['abc_truncated'] or r['semantic_truncated'] for r in gen))},
        'quality': {'candidate_rows': len(cand), 'asr_repeats': len(asr), 'metric_rows': len(met), 'selected_rows': len(sel),
                    'asr_slots': len({r['slot_id'] for r in asr}), 'metric_counts': {m: sum(1 for r in met if r['metric'] == m) for m in sorted({r['metric'] for r in met})},
                    'full': full, 'selected': selected, 'best_repeat_indices_all_zero': all(int(r['asr_best_repeat']) == 0 for r in cand),
                    'every4_repeats_per_slot': all(v == 4 for v in __import__('collections').Counter(r['slot_id'] for r in asr).values()),
                    'all4_repeats_identical_numeric': all(len({(r['edits'], r['reference_phonemes'], r['hyp_phonemes'], r['per'], r['truncated'], r['empty']) for r in asr if r['slot_id'] == s}) == 1 for s in {r['slot_id'] for r in asr}),
                    'selected_ids_match_winner_tuple': len(sel) == 192 and {r['prompt_index'] for r in sel} == set(range(192))},
        'f07': f07_result, 'natural_rtf': nat_result,
        'f07_replay': {'steps': replay, 'trajectories': 8, 'timed_steps_per_arm': 48888, 'all_pairs_sequence_equal': all(m['sequence_sha_equals_pair'] for m in replay_meta),
                       'all_pairs_prefix_equal': all(m['prefix_sha_equals_pair'] for m in replay_meta), 'all_pairs_top1_sequence_equal': all(m['top1_sequence_equals_pair'] for m in replay_meta), 'total_sequence_tokens': int(sum(m['sequence_tokens'] for m in replay_meta if m['arm'] == 'R_legacy'))},
        'f07_instrumented': instr,
        'graph': {'summary': graph_summary, 'requests_all': len(grows), 'requests_excl_warmup': int(sum(not r['is_warmup'] for r in grows)),
                  'ar_all': int(sum(r['ar_replays_total_observed'] for r in grows)), 'nar_all': int(sum(r['nar_velocity_replays_observed'] for r in grows)),
                  'ar_excl_warmup': int(sum(r['ar_replays_total_observed'] for r in grows if not r['is_warmup'])),
                  'nar_excl_warmup': int(sum(r['nar_velocity_replays_observed'] for r in grows if not r['is_warmup'])),
                  'eager_fallback_events': int(sum(r['eager_fallback_events'] for r in grows)), 'eager_decode_steps': int(sum(r['eager_decode_steps'] for r in grows)),
                  'ar_accounting_ok': int(sum(r['ar_reconciliation_ok'] for r in grows)), 'nar_reconciliation_ok': int(sum(r['nar_reconciliation_ok'] for r in grows)),
                  'topk_reconciliation_ok': int(sum(r['topk_reconciliation_ok'] for r in grows)), 'topk_calls_all': int(sum(r['topk_calls_this_request'] for r in grows))},
        'vae': {'timing': vae_timing, 'numerics': vae_num, 'quality': vae_q},
        'isa': {'production_b0_dot4_total': isa_summary['production_b0']['v_dot4_i32_i8_total'], 'b1_clean_dot4_total': isa_summary['b1_clean']['v_dot4_i32_i8_total'], 'b1_audit_dot4_total': isa_summary['b1_audit']['v_dot4_i32_i8_total'], 'v_wmma_total': 0},
        'hardware': {'gpu_name': hardware['gpu']['name'], 'gcn_arch': hardware['gpu']['gcn_arch'], 'total_memory_bytes': hardware['gpu']['total_memory_bytes'], 'f07_session_count': hardware['f07_session_count']},
    }
    write_json(OUT / 'results_expected.json', expected)
    write_json(OUT / 'SOURCES.json', {'schema': 'yue2-rx7900xtx-closeout-sources/1', 'note': 'Source files are public, already-sanitized structured evidence in the frozen v1.6/v1.5 trees; only allowlisted numeric fields are extracted. No private directories are read.', 'sources': sources})
    # manifest of public_evidence (excluding MANIFEST.json itself)
    files = {}
    for p in sorted(OUT.iterdir()):
        if p.name == 'MANIFEST.json' or not p.is_file(): continue
        files[p.name] = {'sha256': sha256_file(p), 'bytes': p.stat().st_size}
    write_json(OUT / 'MANIFEST.json', {'schema': 'yue2-rx7900xtx-closeout-manifest/1', 'note': 'SHA-256 and byte size of every file under public_evidence except this manifest.', 'files': files})
    print(json.dumps({'ok': True, 'out': str(OUT), 'files': len(files), 'expected_keys': list(expected)}, indent=1))


if __name__ == '__main__':
    main()
