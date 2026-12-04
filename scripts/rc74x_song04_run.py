#!/usr/bin/env python3
"""RC7.4-X SONG-04 execution: bounded-regeneration A/B on one server boot.

Sends D0 first-attempts for the pre-registered roster; on a MISS (outside
band or truncated), retries with seed+100 / seed+200 (D4 bounded
re-planning at driver level). Accepts the LAST attempt per slot; records
every attempt + costs. Natural dual EOS required for HIT.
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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUT / 'experiment_plan.json').read_text())
    reqs = []
    for slot in plan['slots']:
        for attempt, seed in enumerate([slot['seed'], slot['seed'] + 100, slot['seed'] + 200]):
            rid = f"{slot['slot']}_a{attempt}_s{seed}"
            rdir = OUT / rid
            reqs.append({
                'rid': rid, 'slot': slot['slot'], 'attempt': attempt, 'seed': seed,
                'target': slot['target'], 'tol': slot['tol'],
                'request': {
                    'style': slot['style'], 'lyrics': slot['lyrics'], 'seed': seed,
                    'output_path': str(rdir), 'output_file_name': 'song.wav',
                    'artifacts_dir': str(rdir / 'candidate_0'), 'id': f'rc74x_s04_{rid}',
                    'cot': 'full', 'ode_steps': 32, 'semantic_max_tokens': 9000,
                    'abc_max_tokens': 4096, 'vae_core_frames': 1024,
                    'vae_halo_frames': 16,
                },
            })
    # Stage 1: first attempts only (D0)
    stage1 = [r for r in reqs if r['attempt'] == 0]
    (OUT / 'requests_stage1.json').write_text(json.dumps([r['request'] for r in stage1], indent=1))

    ident = {
        'schema': 'rc74x-song04-runtime/1',
        'upstream_commit': subprocess.check_output(
            ['git', '-C', str(SRC), 'rev-parse', 'HEAD'], text=True).strip(),
        'venv': str(VENV), 'arm': 'B3 (frozen)',
        'env': {'MIOPEN_FIND_MODE': '2', 'SGLANG_YUE2_JIT_GEMV': '1',
                'TORCH_EXTENSIONS_DIR': str(WS / 'rc71/jit-cache/torch-ext'),
                'CPATH': '/opt/rocm/include'},
    }
    (OUT / 'runtime_identity.json').write_text(json.dumps(ident, indent=1))

    env = {
        'YUE2_WORKSPACE': str(WS), 'YUE2_VENV': str(VENV),
        'YUE2_SGLANG_SRC': str(SRC), 'YUE2_REPO': str(REPO),
        'RWS_PORT': str(PORT), 'RWS_HOST': '127.0.0.1',
        'HOST': '127.0.0.1', 'PORT': str(PORT),
        'YUE2_SERVE_SCRIPT': str(REPO / 'scripts/serve_yue2_gfx1100.sh'),
        'MODEL_PATH': str(WS / 'models/YuE2-3B'),
        'VAE_PATH': str(WS / 'models/YuE2-Vae-legacy'),
        **ident['env'],
    }
    inner = [sys.executable, str(REPO / 'scripts/rc71_request_exec.py'),
             '--port', str(PORT), '--requests', str(OUT / 'requests_stage1.json'),
             '--receipt-dir', str(OUT / 'receipts'),
             '--runtime-identity', str(OUT / 'runtime_identity.json'),
             '--arm', 'B3-song04-d0', '--timeout-s', '5400',
             '--finalize-python', f'{VENV}/bin/python',
             '--model-dir', str(WS / 'models/YuE2-3B'),
             '--vae-dir', str(WS / 'models/YuE2-Vae-legacy')]
    cmd = ['bash', str(REPO / 'scripts/campaign_ops/run_with_server.sh'),
           '--log-dir', str(OUT / 'lifecycle'), '--port', str(PORT), '--', *inner]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (OUT / 'lifecycle_stdout.txt').write_text(
        f'rc={proc.returncode}\n{proc.stdout[-20000:]}\n{proc.stderr[-8000:]}')
    print(f'[song04] D0 stage rc={proc.returncode} wall={time.time()-t0:.0f}s', flush=True)
    return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
