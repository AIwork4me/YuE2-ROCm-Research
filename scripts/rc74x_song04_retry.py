#!/usr/bin/env python3
"""RC7.4-X SONG-04 stage 2: bounded regeneration (D4) on missed slots.

Reads stage-1 receipts, finds slots whose LAST accepted attempt missed the
band (or truncated), and issues retries (seed+100, seed+200) one wave at a
time, up to the pre-registered caps. Accepts the LAST attempt per slot.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path('/data/yue2/wt/rc74x-song')
WS = Path('/data/yue2')
OUT = Path('/data/yue2/overnight/rc74-x/song04_ab')
PORT = 31004
VENV = WS / 'environments/generation-rc7'
SRC = WS / 'upstream/sglang-rc7'
WAVE = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def slot_state():
    plan = json.loads((OUT / 'experiment_plan.json').read_text())
    # collect all attempts so far
    attempts = {}
    for rid_dir in sorted(OUT.glob('t*_a*_s*')):
        cand = rid_dir / 'candidate_0'
        rj = cand / 'result.json'
        if not rj.is_file():
            continue
        try:
            d = json.loads(rj.read_text())
        except Exception:
            continue
        slot = rid_dir.name.rsplit('_a', 1)[0]
        attempt = int(rid_dir.name.split('_a')[1].split('_')[0])
        attempts.setdefault(slot, []).append((attempt, d))
    state = {}
    for slot in plan['slots']:
        s = slot['slot']
        atts = sorted(attempts.get(s, []))
        if not atts:
            state[s] = dict(slot, attempts=0, last=None)
            continue
        last_a, last_d = atts[-1]
        sem = last_d.get('timing', {}).get('semantic', {})
        b = {'semantic_tokens': sem.get('output_tokens'), 'semantic_eos': sem.get('eos')}
        dur = last_d.get('audio_seconds')
        if dur is None:
            pj = cand.parent  # noqa
        state[s] = dict(slot, attempts=len(atts), last_attempt=last_a,
                        last_duration=dur, last_tokens=b.get('semantic_tokens'),
                        last_eos=b.get('semantic_eos'))
    return plan, state


def main() -> int:
    plan, state = slot_state()
    targets = {t['target']: t for t in plan['targets']}
    reqs = []
    for s, st in state.items():
        t = targets[st['target']]
        if st['attempts'] >= 1 + WAVE:
            continue
        if st['attempts'] == 0:
            continue
        dur, tol = st['last_duration'], st['tol']
        hit = dur is not None and abs(dur - st['target']) <= tol and st['last_eos']
        if hit:
            continue
        if st['attempts'] >= 1 + t['max_total_requests'] // 4 + 1:
            continue
        next_attempt = st['last_attempt'] + 1
        seed = st['seed'] + 100 * next_attempt
        rid = f"{s}_a{next_attempt}_s{seed}"
        rdir = OUT / rid
        reqs.append({
            'style': st['style'], 'lyrics': st['lyrics'], 'seed': seed,
            'output_path': str(rdir), 'output_file_name': 'song.wav',
            'artifacts_dir': str(rdir / 'candidate_0'), 'id': f'rc74x_s04_{rid}',
            'cot': 'full', 'ode_steps': 32, 'semantic_max_tokens': 9000,
            'abc_max_tokens': 4096, 'vae_core_frames': 1024,
            'vae_halo_frames': 16,
        })
        print(f"[song04-d4] retry {rid}: last {dur}s missed [{st['target']}±{tol}]", flush=True)
    if not reqs:
        print('[song04-d4] no retries needed')
        return 0
    (OUT / f'requests_retry{WAVE}.json').write_text(json.dumps(reqs, indent=1))
    env = {
        'YUE2_WORKSPACE': str(WS), 'YUE2_VENV': str(VENV),
        'YUE2_SGLANG_SRC': str(SRC), 'YUE2_REPO': str(REPO),
        'RWS_PORT': str(PORT), 'RWS_HOST': '127.0.0.1',
        'HOST': '127.0.0.1', 'PORT': str(PORT),
        'YUE2_SERVE_SCRIPT': str(REPO / 'scripts/serve_yue2_gfx1100.sh'),
        'MODEL_PATH': str(WS / 'models/YuE2-3B'),
        'VAE_PATH': str(WS / 'models/YuE2-Vae-legacy'),
        'MIOPEN_FIND_MODE': '2', 'SGLANG_YUE2_JIT_GEMV': '1',
        'TORCH_EXTENSIONS_DIR': str(WS / 'rc71/jit-cache/torch-ext'),
        'CPATH': '/opt/rocm/include',
    }
    inner = [sys.executable, str(REPO / 'scripts/rc71_request_exec.py'),
             '--port', str(PORT), '--requests', str(OUT / f'requests_retry{WAVE}.json'),
             '--receipt-dir', str(OUT / 'receipts'),
             '--runtime-identity', str(OUT / 'runtime_identity.json'),
             '--arm', f'B3-song04-d4-w{WAVE}', '--timeout-s', '5400',
             '--finalize-python', f'{VENV}/bin/python',
             '--model-dir', str(WS / 'models/YuE2-3B'),
             '--vae-dir', str(WS / 'models/YuE2-Vae-legacy')]
    cmd = ['bash', str(REPO / 'scripts/campaign_ops/run_with_server.sh'),
           '--log-dir', str(OUT / f'lifecycle_retry{WAVE}'), '--port', str(PORT), '--', *inner]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / f'lifecycle_retry{WAVE}_stdout.txt').write_text(
        f'rc={proc.returncode}\n{proc.stdout[-15000:]}\n{proc.stderr[-6000:]}')
    print(f'[song04-d4] wave {WAVE} rc={proc.returncode} wall={time.time()-t0:.0f}s', flush=True)
    return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
