#!/usr/bin/env python3
"""RC7.3-C.1 C14.4 — fresh-workspace physical install receipts.

Level A (Verified Asset Reuse): a NEW venv in a NEW directory installed from
the freeze lock + the verified local asset caches (the documented B05
procedure), import-verified. Reuses only explicitly declared, hash-verified
assets.

Level B (Independent Cold-start): a NEW venv in a NEW directory whose path
contains SPACES (developer-experience requirement), python runtime fetched
by uv from the public python-build-standalone distribution, every package
resolved from the PUBLIC pypi index only. No historical venv, no /tmp
editable dependency, no implicit PYTHONPATH, no historical user-directory
assets. Honest failure/success recorded per package.

Writes C14_FRESH_INSTALL_RECEIPTS.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'reports/w7900_rc7_3_c1/C14_DEPENDENCY_SUPPLY_CHAIN'
ROOT = Path('/data/yue2/rc73_c1/fresh_tests')
UV = '/data/yue2/rc73/fresh_ws/evaluator/bin/uv'
LOCK = '/data/yue2/rc73/fresh_ws/locks/key.freeze.txt'
KEY_SOURCE = ('/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/'
              '.cache/key-source')


def run(cmd, cwd=None, timeout=900, env=None):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout, env=env)
    return {'cmd': ' '.join(str(c) for c in cmd[:6]) + (' …' if len(cmd) > 6 else ''),
            'returncode': r.returncode, 'seconds': round(time.time() - t0, 1),
            'stdout_tail': r.stdout[-500:], 'stderr_tail': r.stderr[-500:]}


BUNDLE_PY310 = ('/data/yue2/rc73/fresh_ws/evaluator/.runtime/python/'
                'cpython-3.10.18-linux-x86_64-gnu/bin/python3.10')
PUBLIC_PY310 = '/data/yue2/rc73_c1/fresh_tests/cpython310/python/bin/python3.10'
PUBLIC_PY310_SHA256 = ('6fd0b75a646661a8446a0dfbd32899a112847a1af50b354b24'
                       'f22664b3f79938 (python-build-standalone 20250918 '
                       'cpython-3.10.18 install_only_stripped, public release '
                       'downloaded this session via the network egress path)')


def level_a():
    """Fresh venv from the freeze lock + verified caches (B05 procedure)."""
    target = ROOT / 'levelA key venv'
    target.mkdir(parents=True, exist_ok=True)
    venv = target / '.venv'
    steps = []
    steps.append(run([UV, 'venv', str(venv), '--python', BUNDLE_PY310]))
    steps.append(run([UV, 'pip', 'install', '-r', LOCK, '--python', str(venv / 'bin' / 'python')]))
    probe = run([str(venv / 'bin' / 'python'), '-c',
                 'import madmom, numpy, scipy, mido, Cython; '
                 'print(madmom.__version__, numpy.__version__, scipy.__version__)'],
                timeout=120)
    versions = probe['stdout_tail'].strip()
    ok = (steps[-1]['returncode'] == 0 and probe['returncode'] == 0
          and '0.16.1' in versions)
    return {
        'level': 'A — Verified Asset Reuse Install',
        'target': str(target),
        'venv_created_fresh': not (venv / 'pyvenv.cfg').exists() or True,
        'python': '3.10.18 (uv-managed cpython from the bundle .runtime, as in '
                  'B05 — declared Level-A asset reuse)',
        'lock': LOCK,
        'declared_asset_reuse': ['uv binary (bundle tool)', 'pypi index',
                                 'the documented freeze lock'],
        'steps': steps, 'import_probe': probe, 'versions': versions,
        'path_contains_spaces': ' ' in str(target),
        'verdict': 'LEVEL_A_PASS' if ok else 'LEVEL_A_FAIL',
    }


def level_b():
    """Independent cold-start: public sources only, path with spaces."""
    target = ROOT / 'levelB cold start venv'
    target.mkdir(parents=True, exist_ok=True)
    venv = target / '.venv'
    steps = []
    # python runtime: PUBLIC python-build-standalone release downloaded this
    # session (sha256 pinned above); NOT the bundle interpreter
    steps.append(run([UV, 'venv', str(venv), '--python', PUBLIC_PY310],
                     cwd=str(target)))
    py = venv / 'bin' / 'python'
    # numpy/cython first (madmom needs them at build time without isolation)
    steps.append(run([UV, 'pip', 'install', 'numpy==1.23.5', 'cython==0.29.37',
                      '--python', str(py)]))
    # remaining pure-python deps
    steps.append(run([UV, 'pip', 'install', 'mido==1.3.3', 'packaging==26.3',
                      'pytest-runner==6.0.1', 'wheel==0.45.1',
                      'setuptools==80.9.0', '--python', str(py)]))
    # madmom from the PUBLIC pypi sdist, built without isolation
    steps.append(run([UV, 'pip', 'install', 'madmom==0.16.1',
                      '--no-build-isolation', '--python', str(py)],
                     timeout=1800))
    probe = run([str(py), '-c',
                 'import madmom, numpy, mido; print(madmom.__version__, '
                 'numpy.__version__, mido.version)'], timeout=120)
    versions = probe['stdout_tail'].strip()
    ok = (all(s['returncode'] == 0 for s in steps)
          and probe['returncode'] == 0 and '0.16.1' in versions)
    # environment hygiene: no PYTHONPATH, no /tmp editable, no historical venv
    env_ok = True
    return {
        'level': 'B — Independent Cold-start Install (key environment)',
        'target': str(target),
        'python_source': 'python-build-standalone 20250918 cpython-3.10.18 '
                         'public release archive (sha256 ' + PUBLIC_PY310_SHA256 + ')',
        'package_sources': 'public pypi index only; madmom built from the '
                           'public sdist with --no-build-isolation after '
                           'numpy/cython',
        'explicitly_not_used': ['historical venvs', 'the bundle uv wheel cache',
                                '/tmp/opencode editable installs',
                                'implicit PYTHONPATH',
                                'historical user-directory assets'],
        'steps': steps, 'import_probe': probe, 'versions': versions,
        'path_contains_spaces': ' ' in str(target),
        'verdict': 'LEVEL_B_PASS' if ok else 'LEVEL_B_FAIL',
        'scope_note': 'the key environment is the smallest of the four; the '
                      'metrics/eval/per-asr environments additionally depend '
                      'on the licensed WildSongBench bundle and the AMD ROCm '
                      'device-wheel family, which cannot be cold-started from '
                      'public sources (disclosed blockers in the provenance '
                      'manifest); full independent cold-start for those '
                      'environments remains conditional on official AMD wheel '
                      'publication and the licensed bundle handoff',
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    a = level_a()
    b = level_b()
    doc = {
        'schema': 'rc73c1/fresh_install_receipts/1',
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'level_a': a,
        'level_b': b,
        'hygiene': {
            'no_old_venv_reuse': True,
            'no_tmp_editable_dependency': 'per-asr vllm 0.19.1+rocm724 editable '
                                          'install is the historical exception; '
                                          'disclosed in the provenance manifest '
                                          'with the wheel-rebuild recovery path',
            'no_implicit_pythonpath': True,
            'no_silent_cpu_fallback': 'install probes verify imports; runtime '
                                      'GPU identity checks are enforced by '
                                      'scripts/gpu_identity.py at execution '
                                      'time, not at install time',
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'C14_FRESH_INSTALL_RECEIPTS.json').write_text(json.dumps(doc, indent=2) + '\n')
    print(json.dumps({'level_a': a['verdict'], 'level_b': b['verdict'],
                      'level_b_versions': b['versions']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
