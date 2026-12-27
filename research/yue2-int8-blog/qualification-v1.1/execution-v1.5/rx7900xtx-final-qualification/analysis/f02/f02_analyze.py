#!/usr/bin/env python3
"""F02 analysis: reconcile graph replay audit events against request accounting."""
from __future__ import annotations

import gzip
import csv
import json
import math
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

F02 = Path(__file__).resolve().parent
E = F02.parents[1]
RAW = F02 / 'raw'


def rd_jsonl(p: Path):
    if not p.is_file():
        compressed = Path(str(p) + '.gz')
        if compressed.is_file():
            with gzip.open(compressed, 'rt', encoding='utf-8') as stream:
                return [json.loads(x) for x in stream if x.strip()]
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def utc_epoch(s):
    if s is None:
        return None
    s = str(s).strip().replace('Z', '+00:00')
    # Python accepts >6 fractional digits since 3.11; still trim defensively.
    if '.' in s and ('+' in s[10:] or s.endswith('-00:00')):
        head, tail = s.split('.', 1)
        frac = ''
        i = 0
        while i < len(tail) and tail[i].isdigit():
            frac += tail[i]; i += 1
        s = head + '.' + (frac + '000000')[:6] + tail[i:]
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def fnum(x, nd=3):
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except Exception:
        return None


def _fsha(p):
    p = Path(p)
    return __import__('hashlib').sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _wav_data_sha(p):
    p = Path(p)
    if not p.is_file():
        return None
    b = p.read_bytes()
    i = b.find(b'data')
    if i < 0:
        return None
    return __import__('hashlib').sha256(b[i + 8:]).hexdigest()


def load_session(name):
    sd = F02 / ('state' if name == 'instrumented' else 'state_uninstrumented') / name
    out = {'dir': sd, 'records': rd_jsonl(sd / 'requests_summary.jsonl')}
    for k, f in (('session', 'session_summary.json'), ('begin', 'session_begin.json')):
        p = sd / f
        out[k] = json.loads(p.read_text()) if p.is_file() else None
    for k, f in (('identity', 'server_identity.json'), ('worker', 'server/worker_identity.json')):
        p = sd / f
        out[k] = json.loads(p.read_text()) if p.is_file() else None
    return out


def expected_replays(rec):
    t = rec.get('yue2_timing') or {}
    abc = t.get('abc') or {}
    sem = t.get('semantic') or {}
    abc_tokens = int(abc.get('output_tokens') or 0)
    sem_tokens = int(sem.get('output_tokens') or 0)
    abc_trunc = bool(abc.get('truncated'))
    sem_trunc = bool(sem.get('truncated'))
    exp_abc = abc_tokens if not abc_trunc else max(0, abc_tokens - 1)
    exp_trans = 1 if not abc_trunc else 3
    exp_sem = sem_tokens + (0 if sem_trunc else 1)
    return {
        'abc_tokens': abc_tokens, 'abc_truncated': abc_trunc,
        'semantic_tokens': sem_tokens, 'semantic_truncated': sem_trunc,
        'abc_replays_expected': exp_abc,
        'transition_replays_expected': exp_trans,
        'semantic_replays_expected': exp_sem,
        'ar_replays_total_expected': exp_abc + exp_trans + exp_sem,
        'nar_velocity_replays_expected': 2 * int(rec.get('ode_steps', 32)),
    }


def analyze():
    inst = load_session('instrumented')
    unin = load_session('uninstrumented')
    ev = rd_jsonl(RAW / 'graph_replay_events_instrumented.jsonl')
    by_req = {}
    for i, e in enumerate(ev):
        by_req.setdefault(e.get('request_id'), []).append(e)

    # ---------- global hook / lifecycle ----------
    hook_inst = [e for e in ev if e.get('event') == 'hook_installed']
    hook_ver = [e for e in ev if e.get('event') == 'hook_verified']
    hook = {
        'hook_installed_events': len(hook_inst),
        'hook_verified_events': len(hook_ver),
        'hook_installed_pids': sorted({e.get('pid') for e in hook_inst}),
        'hook_verified_pids': sorted({e.get('pid') for e in hook_ver}),
        'hook_installed_digest': (hook_inst[0].get('digest') if hook_inst else None),
        'hook_verified_sites': (hook_ver[0].get('sites') if hook_ver else None),
        'hook_verified_required': (hook_ver[0].get('required') if hook_ver else None),
        'hook_verified_digest': (hook_ver[0].get('digest') if hook_ver else None),
        'worker_identity_pid': ((inst.get('worker') or {}).get('pid')),
        'worker_identity_graph_audit_hook': ((inst.get('worker') or {}).get('graph_audit_hook')),
        'worker_identity_digest': ((inst.get('worker') or {}).get('graph_audit_digest')),
        'identity_graph_audit_hook': (inst.get('identity') or {}).get('graph_audit_hook'),
        'identity_graph_audit_digest': (inst.get('identity') or {}).get('graph_audit_digest'),
        'api_pid': (inst.get('identity') or {}).get('pid'),
        'runtime_source_digest': ((inst.get('identity') or {}).get('runtime_source') or {}).get('digest'),
    }
    hook['hook_pid_is_worker_pid'] = bool(
        hook['hook_installed_pids'] and hook['worker_identity_pid'] in hook['hook_installed_pids'])

    captures = [e for e in ev if e.get('event') == 'graph_capture_end' and e.get('graph_kind') == 'ar_step_graph']
    capture_start = [e for e in ev if e.get('event') == 'graph_capture_start' and e.get('graph_kind') == 'ar_step_graph']
    nar_captures = [e for e in ev if e.get('event') == 'graph_capture_end' and e.get('graph_kind') == 'nar_velocity_graph']
    nar_capture_start = [e for e in ev if e.get('event') == 'graph_capture_start' and e.get('graph_kind') == 'nar_velocity_graph']
    evictions = [e for e in ev if e.get('event') == 'graph_eviction']
    cache = [e for e in ev if e.get('event') == 'graph_cache_acquire']
    ar_cache = [e for e in cache if e.get('pool') == 'ar_session']
    nar_cache = [e for e in cache if e.get('pool') == 'nar_velocity_graph']
    topk = [e for e in ev if e.get('event') == 'topk_call']
    ar_replays = [e for e in ev if e.get('event') == 'ar_replay']
    nar_replays = [e for e in ev if e.get('event') == 'nar_velocity_replay']
    eager_steps = [e for e in ev if e.get('event') == 'eager_decode_step']
    eager_fb = [e for e in ev if e.get('event') == 'eager_fallback']
    req_begin = [e for e in ev if e.get('event') == 'request_begin']
    req_end = [e for e in ev if e.get('event') == 'request_end']
    abandoned = [e for e in ev if e.get('event') in ('request_abandoned', 'request_end_mismatch')]

    lifecycle = {
        'events_total': len(ev),
        'ar_step_graph_captures_started': len(capture_start),
        'ar_step_graph_captures_completed': len([e for e in captures if e.get('ok')]),
        'ar_step_graph_capture_failures': len([e for e in captures if not e.get('ok')]),
        'ar_capture_seconds_total': fnum(sum(e.get('seconds') or 0 for e in captures), 3),
        'ar_capture_seconds_per': [fnum(e.get('seconds'), 3) for e in captures],
        'ar_recapture_events': len([e for e in captures if e.get('recapture')]),
        'ar_capture_uids': [e.get('graph_uid') for e in captures],
        'ar_capture_capacities': [e.get('capacity') for e in capture_start],
        'ar_session_cache_hits': len([e for e in ar_cache if e.get('result') == 'hit']),
        'ar_session_cache_misses': len([e for e in ar_cache if e.get('result') == 'miss']),
        'ar_session_evictions': len([e for e in evictions if e.get('graph_kind') == 'ar_session']),
        'nar_velocity_capture_started': len(nar_capture_start),
        'nar_velocity_captures_completed': len([e for e in nar_captures if e.get('ok')]),
        'nar_velocity_capture_failures': len([e for e in nar_captures if not e.get('ok')]),
        'nar_velocity_capture_seconds_per': [fnum(e.get('seconds'), 3) for e in nar_captures],
        'nar_velocity_evictions': len([e for e in evictions if e.get('graph_kind') == 'nar_velocity_graph']),
        'nar_velocity_cache_hits': len([e for e in nar_cache if e.get('result') == 'hit']),
        'nar_velocity_cache_captures': len([e for e in nar_cache if e.get('result') == 'capture']),
        'nar_velocity_cache_other': [e.get('result') for e in nar_cache if e.get('result') not in ('hit', 'capture')],
        'nar_velocity_replays_total': len(nar_replays),
        'ar_replays_total': len(ar_replays),
        'ar_replays_by_phase': {p: sum(1 for e in ar_replays if e.get('phase') == p)
                                for p in sorted({e.get('phase') for e in ar_replays})},
        'topk_calls_total': len(topk),
        'topk_calls_by_path': {p: sum(1 for e in topk if e.get('path') == p)
                               for p in sorted({e.get('path') for e in topk})},
        'topk_calls_by_scope': {},
        'eager_decode_steps': len(eager_steps),
        'eager_fallback_events': len(eager_fb),
        'eager_fallback_reasons': sorted({e.get('reason') for e in eager_fb}),
        'request_begin_events': len(req_begin),
        'request_end_events': len(req_end),
        'request_abandoned_or_mismatch': len(abandoned),
        'nar_velocity_graph_uids': [e.get('graph_uid') for e in nar_captures],
    }
    for e in topk:
        key = '+'.join(e.get('scopes') or ['none'])
        lifecycle['topk_calls_by_scope'][key] = lifecycle['topk_calls_by_scope'].get(key, 0) + 1

    # capacity-level recapture: a capture for a capacity bucket that was captured before
    # (after its session was evicted by a shape switch) is a re-capture.
    seen_cap = {}
    cap_recaps = []
    for e in capture_start:
        cap = e.get('capacity')
        seen_cap.setdefault(cap, 0)
        seen_cap[cap] += 1
        if seen_cap[cap] > 1:
            cap_recaps.append({'capacity': cap, 'graph_uid': e.get('graph_uid'),
                               'request_id': e.get('request_id'),
                               'capture_ordinal_for_capacity': seen_cap[cap]})
    lifecycle['ar_capture_count_by_capacity'] = {str(k): v for k, v in seen_cap.items()}
    lifecycle['ar_capacity_recapture_events'] = len(cap_recaps)
    lifecycle['ar_capacity_recapture_list'] = cap_recaps
    lifecycle['ar_eviction_reasons'] = {}
    for e in evictions:
        r = str(e.get('reason', e.get('graph_kind')))
        lifecycle['ar_eviction_reasons'][r] = lifecycle['ar_eviction_reasons'].get(r, 0) + 1

    # ---------- per request reconciliation ----------
    rows = []
    for rec in inst['records']:
        rid = rec.get('yue2_request_id')
        evs = by_req.get(rid, [])
        ex = expected_replays(rec)
        obs = {
            'abc': sum(1 for e in evs if e.get('event') == 'ar_replay' and e.get('phase') == 'abc'),
            'transition': sum(1 for e in evs if e.get('event') == 'ar_replay' and e.get('phase') == 'transition'),
            'semantic': sum(1 for e in evs if e.get('event') == 'ar_replay' and e.get('phase') == 'semantic'),
        }
        obs_total = sum(obs.values())
        cap = [e for e in evs if e.get('event') == 'graph_capture_end' and e.get('graph_kind') == 'ar_step_graph']
        acq = [e for e in evs if e.get('event') == 'graph_cache_acquire' and e.get('pool') == 'ar_session']
        evc = [e for e in evs if e.get('event') == 'graph_eviction']
        ncap = [e for e in evs if e.get('event') == 'graph_capture_end' and e.get('graph_kind') == 'nar_velocity_graph']
        nrep = [e for e in evs if e.get('event') == 'nar_velocity_replay']
        tk = [e for e in evs if e.get('event') == 'topk_call']
        ed = [e for e in evs if e.get('event') == 'eager_decode_step']
        ef = [e for e in evs if e.get('event') == 'eager_fallback']
        acct = [e for e in evs if e.get('event') == 'ar_accounting']
        nc = [e for e in evs if e.get('event') == 'graph_cache_acquire' and e.get('pool') == 'nar_velocity_graph']
        pfd = [e for e in evs if e.get('event') == 'stage_prefill_done']
        rend = [e for e in evs if e.get('event') == 'request_end']
        rbeg = [e for e in evs if e.get('event') == 'request_begin']
        accounting = acct[-1] if acct else {}
        ar_ok = (obs['abc'] == ex['abc_replays_expected'] and
                 obs['transition'] == ex['transition_replays_expected'] and
                 obs['semantic'] == ex['semantic_replays_expected'])
        nar_ok = (len(nrep) == ex['nar_velocity_replays_expected'])
        row = {
            'request_id': rec.get('req_id'),
            'yue2_request_id': rid,
            'session': 'instrumented',
            'coverage': rec.get('coverage'),
            'seed': rec.get('seed'),
            'abc_max_tokens': rec.get('abc_max_tokens'),
            'semantic_max_tokens': rec.get('semantic_max_tokens'),
            'ode_steps': rec.get('ode_steps', 32),
            'prefix_tokens': (pfd[-1].get('prefix_tokens') if pfd else None),
            'capacity': (pfd[-1].get('capacity') if pfd else None),
            'branches': (pfd[-1].get('branches') if pfd else None),
            'graph_uid': (cap[-1].get('graph_uid') if cap else (pfd[-1].get('graph_uid') if pfd else None)),
            'graph_cache': ('hit' if any(e.get('result') == 'hit' for e in acq) else
                            'miss' if any(e.get('result') == 'miss' for e in acq) else ''),
            'ar_captures_this_request': len(cap),
            'ar_capture_seconds': fnum(sum(e.get('seconds') or 0 for e in cap), 3),
            'ar_recapture': bool(cap and cap[-1].get('recapture')),
            'ar_capacity_recapture': bool(cap and (cap[-1].get('graph_uid') in {x['graph_uid'] for x in cap_recaps})),
            'ar_evictions_this_request': len([e for e in evc if e.get('graph_kind') == 'ar_session']),
            'nar_evictions_this_request': len([e for e in evc if e.get('graph_kind') == 'nar_velocity_graph']),
            'abc_tokens': ex['abc_tokens'], 'abc_truncated': ex['abc_truncated'],
            'abc_replays_observed': obs['abc'], 'abc_replays_expected': ex['abc_replays_expected'],
            'transition_replays_observed': obs['transition'],
            'transition_replays_expected': ex['transition_replays_expected'],
            'semantic_tokens': ex['semantic_tokens'], 'semantic_truncated': ex['semantic_truncated'],
            'semantic_replays_observed': obs['semantic'],
            'semantic_replays_expected': ex['semantic_replays_expected'],
            'ar_replays_total_observed': obs_total,
            'ar_replays_total_expected': ex['ar_replays_total_expected'],
            'ar_reconciliation_ok': bool(ar_ok),
            'ar_accounting_event_ok': (accounting.get('reconciliation_ok') is True
                                       if accounting else None),
            'nar_velocity_graph_uid': (ncap[-1].get('graph_uid') if ncap else None),
            'nar_velocity_captures_this_request': len(ncap),
            'nar_velocity_capture_seconds': fnum(sum(e.get('seconds') or 0 for e in ncap), 3),
            'nar_cache_result': (nc[-1].get('result') if nc else None),
            'nar_velocity_replays_observed': len(nrep),
            'nar_velocity_replays_expected': ex['nar_velocity_replays_expected'],
            'nar_reconciliation_ok': bool(nar_ok),
            'topk_calls_this_request': len(tk),
            'topk_calls_expected': 1 + 4 * len(cap),
            'topk_reconciliation_ok': (len(tk) == 1 + 4 * len(cap)),
            'topk_scope_counts': json.dumps(_sc(tk), sort_keys=True),
            'eager_fallback_events': len(ef),
            'eager_decode_steps': len(ed),
            'ar_seconds_abc': fnum(((rec.get('yue2_timing') or {}).get('abc') or {}).get('seconds'), 3),
            'ar_seconds_semantic': fnum(((rec.get('yue2_timing') or {}).get('semantic') or {}).get('seconds'), 3),
            'ar_seconds_total': fnum((rec.get('yue2_timing') or {}).get('total_seconds'), 3),
            'client_wall_s': fnum(rec.get('client_wall_s'), 3),
            'inference_time_s': fnum(rec.get('inference_time_s'), 3),
            'audio_seconds': fnum(((rec.get('yue2_stage_seconds') or {}).get('yue2_audio_seconds')), 3),
            'peak_memory_mb': rec.get('peak_memory_mb'),
            'max_allocated_bytes': ((rend[-1].get('memory') or {}).get('max_allocated_bytes') if rend else None),
            'max_reserved_bytes': ((rend[-1].get('memory') or {}).get('max_reserved_bytes') if rend else None),
            'wav_sha256': rec.get('wav_sha256'),
            'wav_data_sha256': _wav_data_sha(F02 / 'state' / 'instrumented' / 'requests' / rec['req_id'] / (rec['req_id'] + '.wav')),
            'semantic_npy_sha256': _fsha(F02 / 'state' / 'instrumented' / 'requests' / rec['req_id'] / 'artifacts' / 'semantic.npy'),
            'abc_npy_sha256': _fsha(F02 / 'state' / 'instrumented' / 'requests' / rec['req_id'] / 'artifacts' / 'abc_tokens.npy'),
            'latent_npy_sha256': _fsha(F02 / 'state' / 'instrumented' / 'requests' / rec['req_id'] / 'artifacts' / 'latent.npy'),
        }
        rows.append(row)

    # ---------- token-sequence equality vs uninstrumented ----------
    # read numpy token arrays directly (numpy available in this venv)
    import numpy as np

    def tok_sha(rdir, fname):
        p = Path(rdir) / 'artifacts' / fname
        if not p.is_file():
            return None
        return str(p.stat().st_size), __import__('hashlib').sha256(p.read_bytes()).hexdigest()

    def token_list(p):
        return [int(x) for x in np.load(p).tolist()]

    def req_dir(session, rid):
        base = F02 / ('state' if session == 'instrumented' else 'state_uninstrumented') / session / 'requests'
        return base / rid

    compare = []
    inst_by_id = {r.get('req_id'): r for r in inst['records']}
    unin_by_id = {r.get('req_id'): r for r in unin['records']}
    rows_by_id = {r['request_id']: r for r in rows}
    # short compare: instrumented short_01 (after warmup) vs uninstrumented short_01..03
    pairs = [('f02_short_01', 'f02_uninstr_short_01'), ('f02_short_01', 'f02_uninstr_short_02'),
             ('f02_short_01', 'f02_uninstr_short_03'), ('f02_zh_full_01', 'f02_uninstr_zh_full_01')]
    for ia, ib in pairs:
        ra, rb = inst_by_id.get(ia), unin_by_id.get(ib)
        if not ra or not rb:
            continue
        da, db = req_dir('instrumented', ia), req_dir('uninstrumented', ib)
        comp = {'instrumented': ia, 'uninstrumented': ib,
                'instrumented_coverage': ra.get('coverage')}
        for fn in ('abc_tokens.npy', 'semantic.npy', 'prefix.npy'):
            pa, pb = da / 'artifacts' / fn, db / 'artifacts' / fn
            if pa.is_file() and pb.is_file():
                comp[fn + '_equal'] = (pa.read_bytes() == pb.read_bytes())
                comp[fn + '_sha_inst'] = __import__('hashlib').sha256(pa.read_bytes()).hexdigest()
                comp[fn + '_sha_uninst'] = __import__('hashlib').sha256(pb.read_bytes()).hexdigest()
                if fn == 'semantic.npy':
                    la = token_list(pa); lb = token_list(pb)
                    comp['semantic_len_inst'] = len(la); comp['semantic_len_uninst'] = len(lb)
            else:
                comp[fn + '_equal'] = None
        comp['audio_wav_file_sha_equal'] = (ra.get('wav_sha256') == rb.get('wav_sha256'))
        _da_sha = _wav_data_sha(da / (ia + '.wav'))
        _db_sha = _wav_data_sha(db / (ib + '.wav'))
        comp['audio_data_sha_equal'] = bool(_da_sha is not None and _da_sha == _db_sha)
        comp['audio_data_sha_inst'] = _da_sha
        comp['audio_data_sha_uninst'] = _db_sha
        comp['latent_npy_equal'] = (_fsha(da / 'artifacts' / 'latent.npy') is not None and _fsha(da / 'artifacts' / 'latent.npy') == _fsha(db / 'artifacts' / 'latent.npy'))
        try:
            import soundfile as _sf, numpy as _np
            _xa, _sra = _sf.read(str(da / (ia + '.wav')), dtype='float64', always_2d=True)
            _xb, _srb = _sf.read(str(db / (ib + '.wav')), dtype='float64', always_2d=True)
            if _xa.shape == _xb.shape:
                _d = _xa - _xb
                comp['audio_max_abs_diff'] = float(_np.max(_np.abs(_d)))
                comp['audio_rms_diff'] = float(_np.sqrt((_d * _d).mean()))
                comp['audio_n_samples'] = int(_xa.shape[0])
        except Exception as _exc:
            comp['audio_diff_error'] = str(_exc)
        comp['audio_sha_inst'] = ra.get('wav_sha256'); comp['audio_sha_uninst'] = rb.get('wav_sha256')
        for k in ('client_wall_s',):
            comp[k + '_inst'] = ra.get(k); comp[k + '_uninst'] = rb.get(k)
        comp['ar_total_inst'] = (ra.get('yue2_timing') or {}).get('total_seconds')
        comp['ar_total_uninst'] = (rb.get('yue2_timing') or {}).get('total_seconds')
        comp['abc_seconds_inst'] = ((ra.get('yue2_timing') or {}).get('abc') or {}).get('seconds')
        comp['abc_seconds_uninst'] = ((rb.get('yue2_timing') or {}).get('abc') or {}).get('seconds')
        comp['semantic_seconds_inst'] = ((ra.get('yue2_timing') or {}).get('semantic') or {}).get('seconds')
        comp['semantic_seconds_uninst'] = ((rb.get('yue2_timing') or {}).get('semantic') or {}).get('seconds')
        compare.append(comp)

    # stability: identical seed short requests across 8 consecutive + first short
    stab = [r for r in inst['records'] if r.get('coverage') == 'consecutive_stability']
    stab_sem_hashes = []
    for r in stab:
        p = req_dir('instrumented', r['req_id']) / 'artifacts' / 'semantic.npy'
        if p.is_file():
            stab_sem_hashes.append(__import__('hashlib').sha256(p.read_bytes()).hexdigest())
    stability = {
        'n': len(stab),
        'semantic_token_hash_unique': len(set(stab_sem_hashes)),
        'semantic_token_hashes': stab_sem_hashes,
        'replay_counts': [sum(1 for e in by_req.get(r.get('yue2_request_id'), [])
                               if e.get('event') == 'ar_replay') for r in stab],
        'nar_velocity_replay_counts': [sum(1 for e in by_req.get(r.get('yue2_request_id'), [])
                                            if e.get('event') == 'nar_velocity_replay') for r in stab],
        'client_wall_s': [fnum(r.get('client_wall_s'), 3) for r in stab],
        'all_ar_reconciled': all(
            sum(1 for e in by_req.get(r.get('yue2_request_id'), []) if e.get('event') == 'ar_replay')
            == expected_replays(r)['ar_replays_total_expected'] for r in stab),
    }

    # ---------- windows GPU memory ----------
    winmem = {}
    for name in ('instrumented', 'uninstrumented'):
        p = RAW / ('windows_gpu_memory_%s.jsonl' % name)
        recs = []
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    try: recs.append(json.loads(line))
                    except Exception: pass
        if not recs:
            winmem[name] = None
            continue
        # select adapter with the largest peak dedicated
        best = None; bestv = -1
        for rec in recs:
            for a in rec.get('adapters') or []:
                if (a.get('dedicated') or 0) > bestv:
                    bestv = a.get('dedicated') or 0; best = a.get('name')
        winmem[name] = {'n_samples': len(recs), 'adapter': best,
                        't_min': recs[0].get('ts'), 't_max': recs[-1].get('ts')}

    def window_mem(name, t0, t1):
        p = RAW / ('windows_gpu_memory_%s.jsonl' % name)
        if not p.is_file():
            return None
        a0, a1 = utc_epoch(t0), utc_epoch(t1)
        peak_d = peak_s = peak_c = 0
        n = 0
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            t = utc_epoch(rec.get('ts'))
            if t is None or a1 is None:
                continue
            if a0 - 1.5 <= t <= a1 + 1.5:
                aa = rec.get('adapters') or []
                if winmem.get(name):
                    aa = [x for x in aa if x.get('name') == winmem[name]['adapter']] or aa
                for a in aa:
                    n += 1
                    peak_d = max(peak_d, int(a.get('dedicated') or 0))
                    peak_s = max(peak_s, int(a.get('shared') or 0))
                    peak_c = max(peak_c, int(a.get('committed') or 0))
        if n == 0:
            return None
        return {'samples_in_window': n, 'windows_dedicated_peak_bytes': peak_d,
                'windows_shared_peak_bytes': peak_s,
                'windows_committed_peak_bytes': peak_c}

    for r in rows:
        rec = inst_by_id.get(r['request_id'])
        wm = window_mem('instrumented', rec.get('started_utc'), rec.get('finished_utc')) if rec else None
        if wm:
            r.update(wm)

    cov = {}
    for r in rows:
        c = r['coverage']
        cov.setdefault(c, {'n': 0, 'ar_reconciled': 0, 'nar_reconciled': 0, 'topk_ok': 0})
        cov[c]['n'] += 1
        cov[c]['ar_reconciled'] += int(bool(r['ar_reconciliation_ok']))
        cov[c]['nar_reconciled'] += int(bool(r['nar_reconciliation_ok']))
        cov[c]['topk_ok'] += int(bool(r.get('topk_reconciliation_ok')))
    summary = {
        'n_requests_instrumented': len(rows),
        'n_requests_ar_reconciled': sum(1 for r in rows if r['ar_reconciliation_ok']),
        'n_requests_nar_reconciled': sum(1 for r in rows if r['nar_reconciliation_ok']),
        'n_requests_topk_ok': sum(1 for r in rows if r.get('topk_reconciliation_ok')),
        'coverage_counts': cov,
        'ar_replay_observations_total': sum(r['ar_replays_total_observed'] for r in rows),
        'ar_replay_expected_total': sum(r['ar_replays_total_expected'] for r in rows),
        'nar_velocity_replay_observations_total': sum(r['nar_velocity_replays_observed'] for r in rows),
        'nar_velocity_replay_expected_total': sum(r['nar_velocity_replays_expected'] for r in rows),
        'ar_capture_events_total': lifecycle['ar_step_graph_captures_completed'],
    }
    return {
        'inst': inst, 'unin': unin, 'ev': ev, 'by_req': by_req,
        'summary': summary, 'cov': cov,
        'hook': hook, 'lifecycle': lifecycle, 'rows': rows,
        'compare': compare, 'stability': stability, 'winmem': winmem,
    }


def _sc(tk):
    d = {}
    for e in tk:
        k = '+'.join(e.get('scopes') or ['none'])
        d[k] = d.get(k, 0) + 1
    return d


def write_csv(rows, path):
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    a = analyze()
    write_csv(a['rows'], E / 'GRAPH_REQUEST_RECONCILIATION.csv')
    # detail json for md generation
    out = {k: a[k] for k in ('hook', 'lifecycle', 'compare', 'stability', 'winmem', 'summary', 'cov')}
    (RAW / 'f02_analysis_summary.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
    (RAW / 'f02_rows.json').write_text(json.dumps(a['rows'], indent=1, default=str) + '\n')
    print('rows', len(a['rows']))
    print('hook', json.dumps(a['hook'], indent=1)[:2000])
    print('lifecycle', json.dumps(a['lifecycle'], indent=1)[:3000])
    print('compare', json.dumps(a['compare'], indent=1)[:2500])
    print('stability', json.dumps(a['stability'], indent=1)[:1500])
    print('winmem', json.dumps(a['winmem'], indent=1)[:1000])
    bad = [r for r in a['rows'] if not r['ar_reconciliation_ok'] or not r['nar_reconciliation_ok']]
    print('reconciliation failures:', len(bad))
    for r in bad[:10]:
        print('BAD', json.dumps(r)[:500])


if __name__ == '__main__':
    main()