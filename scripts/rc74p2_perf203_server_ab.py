#!/usr/bin/env python3
"""RC7.4-PERF.2 PERF2-03 — Server A/B driver (B3 frozen vs D1 graph-safe step graph).

Launches the sglang server under a given env profile, sends preregistered
requests, records plan.json / response / server markers per request.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_ENV = dict(
    ROCR_VISIBLE_DEVICES='0',
    SGLANG_YUE2_VAE_DIR='/data/yue2/models/YuE2-Vae-legacy',
    FLASHINFER_DISABLE_VERSION_CHECK='1',
    SGLANG_YUE2_FAST_SAMPLER='0',
    SGLANG_YUE2_FUSED_DECODE='0',
    SGLANG_YUE2_FAST_NAR='0',
    SGLANG_YUE2_FA3='0',
    SGLANG_YUE2_BATCHED_AR='0',
    SGLANG_YUE2_SESSION='1',
    SGLANG_YUE2_GRAPH_POOL='1',
    MIOPEN_FIND_MODE='2',
    SGLANG_YUE2_JIT_GEMV='1',
    TORCH_EXTENSIONS_DIR='/data/yue2/rc71/jit-cache/torch-ext',
    CPATH='/opt/rocm/include',
    YUE2_WORKSPACE='/data/yue2',
)
VENV = '/data/yue2/environments/generation-rc7'
MODEL = '/data/yue2/models/YuE2-3B'

ARMS = {
    "B3": {},  # frozen baseline env, exactly as rc74x_perf01
    "D1": {"SGLANG_YUE2_STEP_GRAPH": "1"},  # graph-safe sampling (torch topk backend auto)
    "D2": {"SGLANG_YUE2_JIT_GEMV_ROWS1": "1", "SGLANG_YUE2_FUSED_GEMV": "1"},
    "D2p": {"SGLANG_YUE2_JIT_GEMV_ROWS1": "1", "SGLANG_YUE2_FUSED_GEMV": "1",
            "SGLANG_YUE2_STEP_GRAPH": "0"},
    "B4": {"SGLANG_YUE2_JIT_GEMV_ROWS1": "1", "SGLANG_YUE2_FUSED_GEMV": "1",
           "SGLANG_YUE2_STEP_GRAPH": "1"},
}


def wait_health(port, deadline_s=600):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError('server health timeout')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--requests', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--port', type=int, default=31011)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--keep-server', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    requests = json.loads(args.requests.read_text())
    env = dict(BASE_ENV, **ARMS[args.arm])
    # pass through operator-provided SGLANG_YUE2_* diagnostics (STEP_LOG etc.)
    for k, v in os.environ.items():
        if k.startswith("SGLANG_YUE2_") and k not in env:
            env[k] = v
    env.update(VENV=VENV, VIRTUAL_ENV=VENV,
               PATH=f'{VENV}/bin:' + os.environ['PATH'])
    # NOTE: SGLANG_YUE2_STEP_GRAPH default is 1 in code; B3 forces 0 to stay frozen.
    if args.arm == 'B3':
        env['SGLANG_YUE2_STEP_GRAPH'] = '0'
        env['SGLANG_YUE2_JIT_GEMV_ROWS1'] = '0'  # frozen rows=4 GEMV kernel

    log_path = out / f'server_{args.arm}.log'
    log = open(log_path, 'ab')
    cmd = [f'{VENV}/bin/python', f'{VENV}/bin/sglang', 'serve',
           '--model-path', MODEL, '--host', '127.0.0.1', '--port', str(args.port),
           '--num-gpus', '1', '--ulysses-degree', '1', '--ring-degree', '1',
           '--warmup-mode', 'off']
    t_launch = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    print(f'[{args.arm}] server pid={proc.pid}', flush=True)
    try:
        boot = wait_health(args.port)
        print(f'[{args.arm}] healthy after {boot:.0f}s', flush=True)
        time.sleep(5)
        receipts = []
        for repeat in range(args.repeats):
            for i, req in enumerate(requests):
                rdir = out / f'rep{repeat}' / f'req{i}'
                rdir.mkdir(parents=True, exist_ok=True)
                req = dict(req)
                req.update(output_path=str(rdir), artifacts_dir=str(rdir / 'candidate_0'),
                           output_file_name='song.wav')
                (rdir / 'request.json').write_text(json.dumps(req, indent=1))
                t0 = time.time()
                body = json.dumps(req).encode()
                r = urllib.request.Request(
                    f'http://127.0.0.1:{args.port}/v1/audio/generations', data=body,
                    headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(r, timeout=1800) as resp:
                    payload = json.loads(resp.read())
                t1 = time.time()
                plan = rdir / 'candidate_0' / 'plan.json'
                plan_data = json.loads(plan.read_text()) if plan.exists() else None
                audio = rdir / 'song.wav'
                receipts.append({
                    'repeat': repeat, 'req_index': i, 'id': req.get('id'),
                    'request_seconds': t1 - t0,
                    'plan_exists': plan_data is not None,
                    'audio_bytes': audio.stat().st_size if audio.exists() else 0,
                    'timing': (plan_data or {}).get('timing'),
                })
                print(f'[{args.arm}] rep{repeat} req{i} ({req.get("id")}) '
                      f'{t1-t0:.1f}s audio={audio.stat().st_size if audio.exists() else 0}',
                      flush=True)
        (out / f'receipts_{args.arm}.json').write_text(json.dumps({
            'arm': args.arm, 'env': {k: v for k, v in ARMS[args.arm].items()},
            'base_env': BASE_ENV, 'server_launch': t_launch,
            'boot_seconds': boot, 'receipts': receipts}, indent=1) + '\n')
    finally:
        if not args.keep_server:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except Exception:
                pass
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
    print(f'[{args.arm}] done', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
