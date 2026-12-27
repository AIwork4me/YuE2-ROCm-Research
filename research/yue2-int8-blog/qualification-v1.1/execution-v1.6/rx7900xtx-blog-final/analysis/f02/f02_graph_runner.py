#!/usr/bin/env python3
"""F02 HIP graph audit runner (YuE2 INT8 1.5).

Runs two server sessions over the frozen v1.4 B configuration:
  * instrumented   : SGLANG_YUE2_GRAPH_AUDIT_LOG set -> source audit hook active
  * uninstrumented : audit env unset -> same patched source, hook is a no-op

Requests: fixed short, full zh, full en, long song, 4-request shape switch,
8 consecutive fixed-short, small DeepSelect trace probe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

F02 = Path(__file__).resolve().parent
E = F02.parents[1]
D = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only')
QROOT = D.parents[1]
STATE14 = Path('/home/rocm/yue2-int8-blog-1.4/state-v14')
V15OPS = Path('/mnt/c/Users/Rocm/Desktop/YuE2/v15ops')
WS_V15OPS = 'C:\\Users\\Rocm\\Desktop\\YuE2\\v15ops'
PS = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
SAMPLER_PS1 = r'C:\Users\Rocm\Desktop\YuE2\gpu_mem_sampler.ps1'
PORT = 30115
VAE_SHA = 'b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044'

sys.path.insert(0, str(D / 'scripts'))
import run_mechanism as rm  # noqa: E402


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def load_prompt(kind: str) -> dict:
    if kind == 'upstream':
        return rm.parse_prompt(STATE14 / 'inputs' / 'upstream_song.json')
    if kind == 'zh_full':
        return rm.parse_prompt(QROOT / 'protocol' / 'prompts' / 'prompt_full_zh.txt')
    if kind == 'en_full':
        return rm.parse_prompt(QROOT / 'protocol' / 'prompts' / 'prompt_full_en.txt')
    if kind == 'manifest_164':
        rows = [json.loads(x) for x in
                (STATE14 / 'inputs' / 'reproduction_manifest.jsonl').read_text().splitlines() if x.strip()]
        r = rows[164]
        return {'style': r['style'], 'lyrics': r['lyrics']}
    raise KeyError(kind)


def build_plan(session: str) -> list[dict]:
    """Ordered request plan for one server session."""
    if session == 'instrumented':
        def r(req_id, coverage, prompt, seed, abc, sem, profile=False):
            return dict(req_id=req_id, coverage=coverage, prompt=prompt, seed=seed,
                        abc_max_tokens=abc, semantic_max_tokens=sem, ode_steps=32,
                        profile=profile)
        plan = [
            r('f02_warmup', 'warmup', 'upstream', 999001, 128, 1024),
            r('f02_short_01', 'fixed_short', 'upstream', 831001, 128, 1024),
            r('f02_zh_full_01', 'full_chinese_song', 'zh_full', 831001, 4096, 9000),
            r('f02_en_full_01', 'full_english_song', 'en_full', 831001, 4096, 9000),
            r('f02_long_01', 'long_song', 'manifest_164', 831183, 4096, 9000),
            r('f02_shape_01', 'shape_switch', 'upstream', 831001, 128, 1024),
            r('f02_shape_02', 'shape_switch', 'upstream', 831001, 128, 2048),
            r('f02_shape_03', 'shape_switch', 'upstream', 831001, 128, 512),
            r('f02_shape_04', 'shape_switch', 'upstream', 831001, 128, 1024),
        ]
        for i in range(1, 9):
            plan.append(r('f02_stab_%02d' % i, 'consecutive_stability', 'upstream', 831001, 128, 1024))
        plan.append(r('f02_trace_capture', 'deepelect_trace_probe_capture', 'upstream', 831001, 8, 16))
        plan.append(r('f02_trace_01', 'deepelect_trace_probe', 'upstream', 831001, 8, 16, profile=True))
        return plan
    if session == 'uninstrumented':
        def r(req_id, coverage, prompt, seed, abc, sem):
            return dict(req_id=req_id, coverage=coverage, prompt=prompt, seed=seed,
                        abc_max_tokens=abc, semantic_max_tokens=sem, ode_steps=32,
                        profile=False)
        return [
            r('f02_uninstr_warmup', 'warmup', 'upstream', 999001, 128, 1024),
            r('f02_uninstr_short_01', 'uninstrumented_compare', 'upstream', 831001, 128, 1024),
            r('f02_uninstr_short_02', 'uninstrumented_compare', 'upstream', 831001, 128, 1024),
            r('f02_uninstr_short_03', 'uninstrumented_compare', 'upstream', 831001, 128, 1024),
            r('f02_uninstr_zh_full_01', 'uninstrumented_compare', 'zh_full', 831001, 4096, 9000),
        ]
    raise KeyError(session)


def start_win_sampler(session: str):
    wsl_out = V15OPS / ('f02_windows_memory_%s.jsonl' % session)
    win_out = WS_V15OPS + '\\' + wsl_out.name
    if wsl_out.exists():
        wsl_out.unlink()
    try:
        p = subprocess.Popen(
            [PS, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', SAMPLER_PS1,
             '-Out', win_out, '-IntervalMs', '1000'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return p, wsl_out
    except Exception as exc:  # sampler is optional
        print('WARN windows sampler failed to start:', repr(exc), flush=True)
        return None, wsl_out


def stop_proc(p):
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=15)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def run_session(session: str, args) -> dict:
    outdir = F02 / ('state' if session == 'instrumented' else 'state_uninstrumented') / session
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'requests').mkdir(exist_ok=True)
    raw = F02 / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    audit_log = raw / ('graph_replay_events_%s.jsonl' % session)
    if session == 'instrumented' and audit_log.exists():
        audit_log.unlink()
    profile_req = None
    profile_out = None
    if session == 'instrumented':
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG'] = str(audit_log)
        # worker inherits env at spawn: arm the profiler for the trace probe request now
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_PROFILE_REQ'] = 'f02_trace_01.wav'
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_PROFILE_OUT'] = str(outdir / 'profile_f02_trace_01.json')
    else:
        os.environ.pop('SGLANG_YUE2_GRAPH_AUDIT_LOG', None)
        os.environ.pop('SGLANG_YUE2_GRAPH_AUDIT_PROFILE_REQ', None)
        os.environ.pop('SGLANG_YUE2_GRAPH_AUDIT_PROFILE_OUT', None)

    plan = build_plan(session)
    if getattr(args, 'only', None):
        wanted = [x.strip() for x in args.only.split(',') if x.strip()]
        plan = [s for s in plan if s['req_id'] in wanted]
        missing = [x for x in wanted if x not in {s['req_id'] for s in plan}]
        if missing:
            raise SystemExit('unknown --only ids: %s' % missing)
    (outdir / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    server_dir = outdir / 'server'
    server_dir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / 'server.log'
    if log_path.exists():
        log_path.unlink()

    sampler, sampler_wsl = start_win_sampler(session)
    proc = None
    records = []
    identity = None
    started = utcnow()
    t_session = time.perf_counter()
    err = None
    try:
        t0 = time.perf_counter()
        proc, identity = rm.start_server('B', Path(os.environ['SGLANG_YUE2_VAE_DIR']),
                                         server_dir, log_path, args.port, dict(os.environ))
        server_ready_s = time.perf_counter() - t0
        print('[server ready] %s %.1fs pid=%s' % (session, server_ready_s, proc.pid), flush=True)
        (outdir / 'server_identity.json').write_text(json.dumps(identity, indent=2) + '\n')
        ident_sha = sha256_file(outdir / 'server_identity.json')
        ident_errs = rm.identity_checks(identity, 'B', VAE_SHA)
        worker_file = server_dir / ('worker_identity_%d.json' % args.port)
        if worker_file.is_file():
            shutil.copy2(worker_file, server_dir / 'worker_identity.json')
        rec0 = {
            'session': session, 'started_utc': started, 'server_ready_s': server_ready_s,
            'server_pid': proc.pid, 'identity_sha256': ident_sha,
            'identity_checks_errors': ident_errs,
            'graph_audit_hook': identity.get('graph_audit_hook'),
            'graph_audit_digest': identity.get('graph_audit_digest'),
            'runtime_source_digest': (identity.get('runtime_source') or {}).get('digest'),
            'worker_pid': (identity.get('worker_runtime') or {}).get('pid'),
            'audit_log_path': str(audit_log),
        }
        if identity.get('graph_audit'):
            rec0['graph_audit_identity'] = identity['graph_audit']
        (outdir / 'session_begin.json').write_text(json.dumps(rec0, indent=1) + '\n')
        print('[identity] errs=%s hook=%s digest=%s' % (
            ident_errs, identity.get('graph_audit_hook'), identity.get('graph_audit_digest')), flush=True)
        if ident_errs:
            raise SystemExit('identity checks failed: %s' % ident_errs)

        for spec in plan:
            req_id = spec['req_id']
            rdir = outdir / 'requests' / req_id
            rdir.mkdir(parents=True, exist_ok=True)
            prompt = load_prompt(spec['prompt'])
            payload = {
                'style': prompt['style'], 'lyrics': prompt['lyrics'],
                'cot': 'full', 'cfg_scale': 1.0, 'abc': None,
                'seed': int(spec['seed']), 'ode_steps': int(spec['ode_steps']),
                'abc_max_tokens': int(spec['abc_max_tokens']),
                'semantic_max_tokens': int(spec['semantic_max_tokens']),
                'vae_core_frames': 1024, 'vae_halo_frames': 16,
                'output_path': str(rdir), 'output_file_name': req_id + '.wav',
                'artifacts_dir': str(rdir / 'artifacts'),
                'id': req_id,
            }
            (rdir / 'request_payload.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
            rec = {'session': session, 'req_id': req_id, 'coverage': spec['coverage'],
                   'seed': spec['seed'], 'abc_max_tokens': spec['abc_max_tokens'],
                   'semantic_max_tokens': spec['semantic_max_tokens'],
                   'started_utc': utcnow()}
            t1 = time.perf_counter()
            try:
                status, resp = rm.http_json('http://127.0.0.1:%d/v1/audio/generations' % args.port,
                                            payload, timeout=args.timeout)
                rec['http_status'] = status
            except Exception as exc:  # network/timeout: record failure, stop session
                rec['error'] = '%s: %s' % (type(exc).__name__, exc)
                rec['client_wall_s'] = round(time.perf_counter() - t1, 6)
                rec['finished_utc'] = utcnow()
                records.append(rec)
                append_jsonl(outdir / 'requests_summary.jsonl', rec)
                print('REQUEST FAILED', json.dumps(rec)[:500], flush=True)
                err = rec['error']
                break
            rec['client_wall_s'] = round(time.perf_counter() - t1, 6)
            rec['finished_utc'] = utcnow()
            (rdir / 'response.json').write_text(json.dumps(resp, indent=2, ensure_ascii=False) + '\n')
            wav = rdir / (req_id + '.wav')
            rec['wav_exists'] = wav.is_file()
            rec['wav_bytes'] = wav.stat().st_size if wav.is_file() else None
            rec['wav_sha256'] = sha256_file(wav) if wav.is_file() else None
            if isinstance(resp, dict):
                rec['response_id'] = resp.get('id')
                rec['yue2_request_id'] = resp.get('yue2_request_id')
                rec['inference_time_s'] = resp.get('inference_time_s')
                rec['peak_memory_mb'] = resp.get('peak_memory_mb')
                rec['yue2_nar_fast'] = resp.get('yue2_nar_fast')
                rec['yue2_stage_seconds'] = resp.get('yue2_stage_seconds')
                rec['yue2_timing'] = resp.get('yue2_timing')
                rec['yue2_graph_audit'] = resp.get('yue2_graph_audit')
                rec['graph_audit_hook'] = resp.get('graph_audit_hook')
                rec['graph_audit_digest'] = resp.get('graph_audit_digest')
                rec['yue2_effective_request'] = resp.get('yue2_effective_request')
                rec['yue2_runtime_identity'] = resp.get('yue2_runtime_identity')
            art = rdir / 'artifacts'
            if art.is_dir():
                rec['artifact_files'] = sorted(x.name for x in art.iterdir() if x.is_file())
            records.append(rec)
            append_jsonl(outdir / 'requests_summary.jsonl', rec)
            print('REQUEST %s [%s] %.1fs tokens abc=%s sem=%s trunc=%s/%s' % (
                req_id, spec['coverage'], rec['client_wall_s'],
                (rec.get('yue2_timing') or {}).get('abc', {}).get('output_tokens'),
                (rec.get('yue2_timing') or {}).get('semantic', {}).get('output_tokens'),
                (rec.get('yue2_timing') or {}).get('abc', {}).get('truncated'),
                (rec.get('yue2_timing') or {}).get('semantic', {}).get('truncated')), flush=True)
            if rec.get('http_status') != 200 or not rec.get('wav_exists'):
                err = 'request failed: %s' % json.dumps({k: rec.get(k) for k in
                    ('http_status', 'wav_exists', 'error')})[:500]
                print('REQUEST FAILED:', err, flush=True)
                break
            time.sleep(0.5)
    except BaseException as exc:
        err = '%s: %s' % (type(exc).__name__, exc)
        print('SESSION ERROR', err, flush=True)
        raise
    finally:
        if proc is not None:
            rm.stop_process(proc)
            print('[server stopped]', flush=True)
        stop_proc(sampler)
        if sampler_wsl.is_file():
            shutil.copy2(sampler_wsl, raw / ('windows_gpu_memory_%s.jsonl' % session))
        summary = {'session': session, 'started_utc': started,
                   'ended_utc': utcnow(), 'seconds': round(time.perf_counter() - t_session, 3),
                   'error': err, 'requests': len(records),
                   'audit_log': str(audit_log),
                   'audit_log_exists': audit_log.is_file(),
                   'audit_log_bytes': audit_log.stat().st_size if audit_log.is_file() else 0,
                   'audit_log_sha256': sha256_file(audit_log) if audit_log.is_file() else None}
        (outdir / 'session_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', choices=['instrumented', 'uninstrumented', 'both'], default='both')
    ap.add_argument('--port', type=int, default=PORT)
    ap.add_argument('--timeout', type=float, default=3600)
    ap.add_argument('--skip-instrumented', action='store_true')
    ap.add_argument('--only', default='', help='comma-separated req_id filter (smoke)')
    a = ap.parse_args()
    sessions = ['instrumented', 'uninstrumented'] if a.session == 'both' else [a.session]
    for s in sessions:
        print('==== SESSION', s, '====', flush=True)
        sm = run_session(s, a)
        if sm.get('error'):
            print('SESSION FAILED', s, sm.get('error'), flush=True)
            return 1
        time.sleep(3)
    print('ALL SESSIONS DONE', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())