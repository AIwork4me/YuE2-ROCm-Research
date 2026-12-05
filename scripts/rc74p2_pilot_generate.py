#!/usr/bin/env python3
"""RC7.4-PERF.2 IQ-04 — pilot generation on the B4 (D2) runtime + song-bundle
preparation for the five-metric evaluation.

Generates the 8 preregistered pilot songs (4 prompts x 2 candidate seeds,
frozen in pilot_requests_8.json BEFORE any B4 evaluation), converts each to
the WSB song-bundle layout (audio.flac + result.json inside the song dir),
and writes evaluation_inputs.jsonl for wsb_eval shard-mode scoring.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

PILOT = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf")
OUT = PILOT / "pilot_b4"
REQS = json.loads((PILOT / "pilot_requests_8.json").read_text())

PROMPT_INDEX = {"pilot_en_s": 0, "pilot_zh_s": 1, "pilot_en_l": 2, "pilot_zh_l": 3}
CAND = {"c0": 0, "c1": 1}
LANG = {"pilot_en": "en", "pilot_zh": "zh"}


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
    OUT.mkdir(parents=True, exist_ok=True)
    port = 31031
    env = dict(os.environ)
    env.update(dict(
        ROCR_VISIBLE_DEVICES='0',
        SGLANG_YUE2_VAE_DIR='/data/yue2/models/YuE2-Vae-legacy',
        FLASHINFER_DISABLE_VERSION_CHECK='1',
        SGLANG_YUE2_FAST_SAMPLER='0',
        SGLANG_YUE2_STEP_GRAPH='1',
        SGLANG_YUE2_FUSED_DECODE='0',
        SGLANG_YUE2_FAST_NAR='0',
        SGLANG_YUE2_FA3='0',
        SGLANG_YUE2_BATCHED_AR='0',
        SGLANG_YUE2_SESSION='1',
        SGLANG_YUE2_GRAPH_POOL='1',
        MIOPEN_FIND_MODE='2',
        SGLANG_YUE2_JIT_GEMV='1',
        SGLANG_YUE2_JIT_GEMV_ROWS1='1',
        SGLANG_YUE2_FUSED_GEMV='1',
        TORCH_EXTENSIONS_DIR='/data/yue2/rc71/jit-cache/torch-ext',
        CPATH='/opt/rocm/include',
        YUE2_WORKSPACE='/data/yue2',
    ))
    VENV = '/data/yue2/environments/generation-rc7'
    env.update(VENV=VENV, VIRTUAL_ENV=VENV,
               PATH=f'{VENV}/bin:' + os.environ['PATH'])
    log = open(OUT / 'server.log', 'ab')
    cmd = [f'{VENV}/bin/python', f'{VENV}/bin/sglang', 'serve',
           '--model-path', '/data/yue2/models/YuE2-3B', '--host', '127.0.0.1',
           '--port', str(port), '--num-gpus', '1', '--ulysses-degree', '1',
           '--ring-degree', '1', '--warmup-mode', 'off']
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    print(f'[pilot] server pid={proc.pid}', flush=True)
    try:
        boot = wait_health(port)
        print(f'[pilot] healthy after {boot:.0f}s', flush=True)
        time.sleep(5)
        rows = []
        for i, req in enumerate(REQS):
            ident = f"b4pilot_{i:02d}_{req['id']}"
            rdir = OUT / f'song_{ident}'
            rdir.mkdir(parents=True, exist_ok=True)
            r = dict(req)
            r.update(output_path=str(rdir), artifacts_dir=str(rdir / 'candidate_0'),
                     output_file_name='song.wav')
            (rdir / 'request.json').write_text(json.dumps(r, indent=1))
            t0 = time.time()
            body = json.dumps(r).encode()
            rq = urllib.request.Request(
                f'http://127.0.0.1:{port}/v1/audio/generations', data=body,
                headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(rq, timeout=1800) as resp:
                payload = json.loads(resp.read())
            t1 = time.time()
            wav = rdir / 'song.wav'
            # WSB song-bundle layout: audio.flac + result.json inside song dir
            flac = rdir / 'audio.flac'
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(wav),
                            '-c:a', 'flac', str(flac)], check=True)
            # bundle: copy candidate_0 metadata files into the song dir root
            for f in ('plan.json', 'result.json', 'config.json', 'request.json',
                      'semantic.npy', 'abc_tokens.npy', 'prefix.npy'):
                src = rdir / 'candidate_0' / f
                if src.exists() and not (rdir / f).exists():
                    (rdir / f).write_bytes(src.read_bytes())
            plan = json.loads((rdir / 'candidate_0' / 'plan.json').read_text())
            t = plan['timing']
            with wave.open(str(wav)) as w:
                dur = w.getnframes() / w.getframerate()
            base = req['id'].rsplit('_', 1)[0]
            rows.append({
                'id': ident, 'prompt_index': PROMPT_INDEX[base],
                'candidate_index': CAND[req['id'].rsplit('_', 1)[1]],
                'seed': req['seed'], 'lang': LANG[base[:9]],
                'path': str(rdir),
                'request_seconds': t1 - t0,
                'audio_seconds': round(dur, 2),
                'abc_eos': t['abc'].get('eos'),
                'semantic_eos': t['semantic'].get('eos'),
                'ode_steps': t.get('nar', {}).get('ode_steps_executed'),
                'sampler': t['semantic'].get('sampler'),
            })
            print(f'[pilot] {ident}: {t1-t0:.1f}s audio {dur:.1f}s '
                  f'abc_eos={t["abc"].get("eos")} sem_eos={t["semantic"].get("eos")}',
                  flush=True)
        (OUT / 'evaluation_inputs.jsonl').write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n")
        (OUT / 'generation_receipts.json').write_text(
            json.dumps(rows, indent=1) + "\n")
    finally:
        try:
            os.killpg(proc.pid, 15)
        except Exception:
            pass
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, 9)
            except Exception:
                pass
    print('[pilot] generation done', flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
