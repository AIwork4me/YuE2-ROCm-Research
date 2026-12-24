#!/usr/bin/env python3
"""Compare restored ROCm 10.1 execution against historical 4-slot RTF baseline."""
from __future__ import annotations
import argparse, csv, datetime, json, math, pathlib, statistics, time
from pathlib import Path

def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def parse_utc(s):
    return datetime.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()

def stage_row(r):
    t = r.get('yue2_timing') or {}
    abc = t.get('abc') or {}; sem = t.get('semantic') or {}
    st = r.get('yue2_stage_seconds') or {}
    wall = float(r['client_wall_s'])
    frames = int((r.get('audio') or {}).get('frames') or 0)
    audio = frames / 48000.0
    abc_s = float(abc.get('seconds') or 0.0)
    trans_s = float(sem.get('transition_seconds') or 0.0)
    sem_s = float(sem.get('seconds') or 0.0)
    ar_s = abc_s + trans_s + sem_s
    nar_s = float(st.get('yue2_nar_seconds') or 0.0)
    vae_dec = float(st.get('yue2_vae_decode_seconds') or r.get('vae_decode_seconds') or 0.0)
    vae_wr = float(st.get('yue2_vae_write_seconds') or r.get('vae_write_seconds') or 0.0)
    vae_s = float(st.get('yue2_vae_seconds') or (vae_dec + vae_wr))
    return {
        'slot_id': r['slot_id'], 'seed': r.get('seed'), 'client_wall_s': wall,
        'server_inference_s': float(r.get('server_inference_s') or 0.0),
        'audio_seconds': audio, 'rtf': wall / audio if audio else None,
        'abc_s': abc_s, 'transition_s': trans_s, 'semantic_s': sem_s,
        'ar_total_s': ar_s, 'nar_s': nar_s, 'vae_decode_s': vae_dec,
        'vae_write_s': vae_wr, 'vae_total_s': vae_s,
        'abc_tokens': abc.get('output_tokens'), 'semantic_tokens': sem.get('output_tokens'),
        'abc_tps': (abc.get('output_tokens') or 0) / abc_s if abc_s else None,
        'semantic_tps': (sem.get('output_tokens') or 0) / sem_s if sem_s else None,
        'abc_attention': abc.get('attention'), 'semantic_attention': sem.get('attention'),
        'abc_execution': abc.get('execution'), 'semantic_execution': sem.get('execution'),
        'abc_sampler': abc.get('sampler'), 'semantic_sampler': sem.get('sampler'),
        'nar_fast': r.get('yue2_nar_fast'),
        'flac_sha256': (r.get('audio') or {}).get('flac_sha256') or r.get('flac_pcm24_sha256'),
        'pcm24_samples_sha256': (r.get('audio') or {}).get('pcm24_int32_samples_sha256') or r.get('pcm24_samples_sha256'),
        'abc_stop': (r.get('stop') or {}).get('abc', {}).get('stop_reason'),
        'semantic_stop': (r.get('stop') or {}).get('semantic', {}).get('stop_reason'),
        'peak_vram_bytes': r.get('peak_vram_bytes'), 'peak_memory_mb': r.get('peak_memory_mb'),
        'started_utc': r.get('started_utc'), 'finished_utc': r.get('finished_utc'),
        'runtime_fingerprint': r.get('runtime_fingerprint'),
        'quant_dispatch': ((r.get('runtime_identity') or {}).get('quant_dispatch') or {}),
    }

def agg(rows):
    sum_wall = sum(x['client_wall_s'] for x in rows)
    sum_audio = sum(x['audio_seconds'] for x in rows)
    return {
        'n': len(rows), 'sum_client_wall_s': sum_wall, 'sum_audio_seconds': sum_audio,
        'RTF_sum_wall_over_sum_audio': sum_wall / sum_audio if sum_audio else None,
        'realtime_speed_x': sum_audio / sum_wall if sum_wall else None,
        'mean_rtf': statistics.mean(x['rtf'] for x in rows) if rows else None,
        'abc_s': sum(x['abc_s'] for x in rows), 'transition_s': sum(x['transition_s'] for x in rows),
        'semantic_s': sum(x['semantic_s'] for x in rows), 'ar_total_s': sum(x['ar_total_s'] for x in rows),
        'nar_s': sum(x['nar_s'] for x in rows), 'vae_total_s': sum(x['vae_total_s'] for x in rows),
        'ar_rtf': sum(x['ar_total_s'] for x in rows) / sum_audio if sum_audio else None,
        'nar_rtf': sum(x['nar_s'] for x in rows) / sum_audio if sum_audio else None,
        'vae_rtf': sum(x['vae_total_s'] for x in rows) / sum_audio if sum_audio else None,
    }

def telemetry_summary(path, rows):
    if not Path(path).is_file(): return {}
    trs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        o = json.loads(line); ts = o.get('ts'); card = (o.get('rocm_smi') or {}).get('card0') or {}
        if not card: continue
        def numf(key):
            v = card.get(key)
            if v is None: return None
            try: return float(str(v).replace('(','').replace(')','').replace('Mhz','').split()[0])
            except: return None
        trs.append({'ts': ts, 'gpu_use_pct': numf('GPU use (%)'), 'vram_pct': numf('GPU Memory Allocated (VRAM%)'),
                    'power_w': numf('Average Graphics Package Power (W)'),
                    'temp_edge_c': numf('Temperature (Sensor edge) (C)'),
                    'temp_junction_c': numf('Temperature (Sensor junction) (C)'),
                    'sclk_mhz': numf('sclk clock speed:'), 'mclk_mhz': numf('mclk clock speed:')})
    if not trs: return {}
    def stat(vals, fn):
        vals = [v for v in vals if v is not None]
        return fn(vals) if vals else None
    out = {'samples': len(trs), 'gpu_use_pct': {'max': stat([x['gpu_use_pct'] for x in trs], max), 'mean': stat([x['gpu_use_pct'] for x in trs], statistics.mean)},
           'vram_pct': {'max': stat([x['vram_pct'] for x in trs], max), 'mean': stat([x['vram_pct'] for x in trs], statistics.mean)},
           'power_w': {'max': stat([x['power_w'] for x in trs], max), 'mean': stat([x['power_w'] for x in trs], statistics.mean)},
           'temp_edge_c': {'max': stat([x['temp_edge_c'] for x in trs], max)},
           'temp_junction_c': {'max': stat([x['temp_junction_c'] for x in trs], max)},
           'sclk_mhz': {'max': stat([x['sclk_mhz'] for x in trs], max), 'mean': stat([x['sclk_mhz'] for x in trs], statistics.mean)},
           'per_slot': {}}
    for r in rows:
        try:
            a = parse_utc(r['started_utc']); b = parse_utc(r['finished_utc'])
        except Exception: continue
        win = [x for x in trs if a <= x['ts'] <= b]
        if not win: continue
        out['per_slot'][r['slot_id']] = {
            'samples': len(win),
            'gpu_use_pct_max': stat([x['gpu_use_pct'] for x in win], max),
            'gpu_use_pct_mean': stat([x['gpu_use_pct'] for x in win], statistics.mean),
            'power_w_max': stat([x['power_w'] for x in win], max),
            'power_w_mean': stat([x['power_w'] for x in win], statistics.mean),
            'sclk_mhz_max': stat([x['sclk_mhz'] for x in win], max),
            'sclk_mhz_mean': stat([x['sclk_mhz'] for x in win], statistics.mean),
            'temp_edge_c_max': stat([x['temp_edge_c'] for x in win], max),
        }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--historical', type=Path, required=True)
    ap.add_argument('--current', type=Path, required=True)
    ap.add_argument('--telemetry', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, required=True)
    a = ap.parse_args()
    hist_all = read_jsonl(a.historical)
    slots = ['B_p183_c0','B_p183_c1','B_p059_c0','B_p059_c1']
    hist_by = {r['slot_id']: stage_row(r) for r in hist_all if r.get('arm') == 'B' and r.get('slot_id') in slots}
    cur_all = read_jsonl(a.current)
    seen = {}
    for r in cur_all:
        if r.get('arm') == 'B' and r.get('slot_id') in slots and r.get('status') == 'success':
            seen[r['slot_id']] = stage_row(r)
    rows = []
    for sid in slots:
        h = hist_by.get(sid); c = seen.get(sid)
        if not h or not c: continue
        rows.append({'slot_id': sid, 'seed': c['seed'],
                     'hist_wall_s': h['client_wall_s'], 'new_wall_s': c['client_wall_s'],
                     'wall_delta_s': c['client_wall_s'] - h['client_wall_s'],
                     'wall_delta_pct': 100.0*(c['client_wall_s']/h['client_wall_s']-1),
                     'hist_audio_s': h['audio_seconds'], 'new_audio_s': c['audio_seconds'],
                     'hist_rtf': h['rtf'], 'new_rtf': c['rtf'],
                     'rtf_delta_pct': 100.0*(c['rtf']/h['rtf']-1),
                     'hist_abc_s': h['abc_s'], 'new_abc_s': c['abc_s'],
                     'hist_semantic_s': h['semantic_s'], 'new_semantic_s': c['semantic_s'],
                     'hist_ar_s': h['ar_total_s'], 'new_ar_s': c['ar_total_s'],
                     'hist_nar_s': h['nar_s'], 'new_nar_s': c['nar_s'],
                     'hist_vae_s': h['vae_total_s'], 'new_vae_s': c['vae_total_s'],
                     'abc_tokens': c['abc_tokens'], 'semantic_tokens': c['semantic_tokens'],
                     'hist_abc_tokens': h['abc_tokens'], 'hist_semantic_tokens': h['semantic_tokens'],
                     'abc_tps': c['abc_tps'], 'semantic_tps': c['semantic_tps'],
                     'hist_abc_tps': h['abc_tps'], 'hist_semantic_tps': h['semantic_tps'],
                     'attention': f"{c['abc_attention']}/{c['semantic_attention']}",
                     'execution': f"{c['abc_execution']}/{c['semantic_execution']}",
                     'sampler': f"{c['abc_sampler']}/{c['semantic_sampler']}",
                     'nar_fast': c['nar_fast'], 'flac_match': c['flac_sha256'] == h['flac_sha256'],
                     'pcm24_match': c['pcm24_samples_sha256'] == h['pcm24_samples_sha256'],
                     'hist_flac_sha256': h['flac_sha256'], 'new_flac_sha256': c['flac_sha256'],
                     'peak_vram_bytes': c['peak_vram_bytes'], 'peak_memory_mb': c['peak_memory_mb'],
                     'quant_fused': c['quant_dispatch'].get('fused'), 'quant_mode': c['quant_dispatch'].get('mode'),
                     'runtime_fingerprint': c['runtime_fingerprint']})
    h_all = agg([hist_by[s] for s in slots if s in hist_by])
    c_all = agg([seen[s] for s in slots if s in seen])
    tele = telemetry_summary(a.telemetry, [seen[s] for s in slots if s in seen]) if a.telemetry else {}
    result = {'schema': 'yue2-v13-rtf-recovery/1',
              'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'historical_commit': '71164b1e610f31f38733f2b64540e858b38708c6',
              'runtime_fingerprint': next((r['runtime_fingerprint'] for r in rows), None),
              'slots_completed': len(rows), 'slots_expected': 4,
              'historical': h_all, 'current': c_all,
              'ratio_current_over_historical': {
                  'wall': c_all['sum_client_wall_s']/h_all['sum_client_wall_s'] if h_all['sum_client_wall_s'] else None,
                  'rtf': c_all['RTF_sum_wall_over_sum_audio']/h_all['RTF_sum_wall_over_sum_audio'] if h_all['RTF_sum_wall_over_sum_audio'] else None,
                  'ar_rtf': c_all['ar_rtf']/h_all['ar_rtf'] if h_all['ar_rtf'] else None,
                  'nar_rtf': c_all['nar_rtf']/h_all['nar_rtf'] if h_all['nar_rtf'] else None,
                  'vae_rtf': c_all['vae_rtf']/h_all['vae_rtf'] if h_all['vae_rtf'] else None},
              'numerical_audio_hash_match': {r['slot_id']: {'flac': r['flac_match'], 'pcm24': r['pcm24_match']} for r in rows},
              'gpu_telemetry': tele,
              'records': rows}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir/'PERFORMANCE_SUMMARY.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    with (a.out_dir/'RTF_RECOVERY_RAW.csv').open('w', newline='') as f:
        cols = ['slot_id','seed','hist_wall_s','new_wall_s','wall_delta_s','wall_delta_pct','hist_audio_s','new_audio_s','hist_rtf','new_rtf','rtf_delta_pct','hist_abc_s','new_abc_s','hist_semantic_s','new_semantic_s','hist_ar_s','new_ar_s','hist_nar_s','new_nar_s','hist_vae_s','new_vae_s','hist_abc_tokens','abc_tokens','hist_semantic_tokens','semantic_tokens','hist_abc_tps','abc_tps','hist_semantic_tps','semantic_tps','attention','execution','sampler','nar_fast','flac_match','pcm24_match','peak_vram_bytes']
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow(r)
    with (a.out_dir/'PERFORMANCE_BREAKDOWN.csv').open('w', newline='') as f:
        cols = ['scope','n','sum_client_wall_s','sum_audio_seconds','RTF_sum_wall_over_sum_audio','realtime_speed_x','abc_s','transition_s','semantic_s','ar_total_s','nar_s','vae_total_s','ar_rtf','nar_rtf','vae_rtf']
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for scope, row in [('historical_4', h_all), ('restored_rocm101_4', c_all)]:
            r = {'scope': scope, **row}; w.writerow(r)
    print(json.dumps({'slots_completed': len(rows),
                      'historical_RTF': h_all['RTF_sum_wall_over_sum_audio'],
                      'current_RTF': c_all['RTF_sum_wall_over_sum_audio'],
                      'historical_sum_wall': h_all['sum_client_wall_s'],
                      'current_sum_wall': c_all['sum_client_wall_s'],
                      'historical_sum_audio': h_all['sum_audio_seconds'],
                      'current_sum_audio': c_all['sum_audio_seconds'],
                      'ar_rtf': [h_all['ar_rtf'], c_all['ar_rtf']],
                      'nar_rtf': [h_all['nar_rtf'], c_all['nar_rtf']],
                      'vae_rtf': [h_all['vae_rtf'], c_all['vae_rtf']],
                      'hashes': {r['slot_id']: [r['flac_match'], r['pcm24_match']] for r in rows}}, indent=2))
if __name__ == '__main__': main()
