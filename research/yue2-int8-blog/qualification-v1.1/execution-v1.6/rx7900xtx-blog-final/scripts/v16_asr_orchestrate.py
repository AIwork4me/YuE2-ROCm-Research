#!/usr/bin/env python3
"""F05 v1.6 ASR condition orchestrator.

Runs a pre-registered manifest of v16_asr_probe.py conditions, each in a fresh
subprocess with a fully specified environment (built from activate_rocm101.sh +
env_v14.sh base, then probe_e1 / full_v14_worker profiles and per-condition overrides).

Files:
  manifest: F/analysis/f05_v16/manifests/<stage>.json
  specs:    F/analysis/f05_v16/specs/<condition>.json
  results:  F/analysis/f05_v16/results/<condition>.json (+ .npz, .env.json)
  logs:     F/analysis/f05_v16/logs/<condition>.log
  summary:  F/analysis/f05_v16/stage_summaries/<stage>.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

F = Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
AN = F / 'analysis' / 'f05_v16'
RES = AN / 'results'
SPECS = AN / 'specs'
LOGS = AN / 'logs'
ENVROOT = AN / 'env'
SUMS = AN / 'stage_summaries'
PROBE = F / 'scripts' / 'v16_asr_probe.py'
EVAL_ROOT = Path('/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm')
METRICS_PY = str(EVAL_ROOT / '.venvs/metrics/bin/python')
ACT = '/home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh'
ENV14 = '/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/env_v14.sh'
BASE_ENV_FILE = ENVROOT / 'base_env.json'


def utcnow():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def ensure_base_env(force=False):
    if BASE_ENV_FILE.exists() and not force:
        return json.loads(BASE_ENV_FILE.read_text())
    ENVROOT.mkdir(parents=True, exist_ok=True)
    helper = ENVROOT / 'dump_base_env.sh'
    helper.write_text(
        '#!/usr/bin/env bash\n'
        'set -e\n'
        'source ' + ACT + ' >/dev/null 2>&1\n'
        'source ' + ENV14 + ' >/dev/null 2>&1\n'
        'exec "$YUE2_PYTHON" -c "import json,os,sys; json.dump(dict(os.environ), open(sys.argv[1],\'w\'))" "$1"\n')
    os.chmod(helper, 0o755)
    p = subprocess.run(['bash', str(helper), str(BASE_ENV_FILE)], capture_output=True, text=True)
    if p.returncode != 0 or not BASE_ENV_FILE.exists():
        raise SystemExit('base env dump failed rc=%s %s %s' % (p.returncode, p.stdout[-2000:], p.stderr[-2000:]))
    return json.loads(BASE_ENV_FILE.read_text())


def mkdirs(paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def probe_e1_env(base):
    """v1.5 E1 probe environment (f06_common_env.sh), v1.6-owned cache paths."""
    e = dict(base)
    for k in ['LD_LIBRARY_PATH', 'PYTHONHOME', 'ROCM_PATH', 'HIP_PATH', 'HIP_CLANG_PATH']:
        e.pop(k, None)
    e['WSB_ROCM_TORCH_OVERRIDE'] = '1'
    e['HF_HUB_OFFLINE'] = '1'
    e['TRANSFORMERS_OFFLINE'] = '1'
    e['TOKENIZERS_PARALLELISM'] = 'false'
    e['PYTHONDONTWRITEBYTECODE'] = '1'
    e['PYTHONNOUSERSITE'] = '1'
    e['PYTHONPATH'] = str(EVAL_ROOT / 'src') + os.pathsep + str(EVAL_ROOT / 'vendor')
    hf = ENVROOT / 'probe' / 'hf_home'
    hf.mkdir(parents=True, exist_ok=True)
    e['HF_HOME'] = str(hf)
    return e


def full_worker_env(base):
    """v1.5 D1/D2 full v1.4 worker environment (f06_diag_env.sh), v1.6-owned cache paths."""
    e = probe_e1_env(base)
    e['OMP_NUM_THREADS'] = '8'
    e['FLASH_ATTENTION_TRITON_AMD_ENABLE'] = 'TRUE'
    e['WSB_ROCM_TORCH_OVERRIDE'] = '1'
    wc = ENVROOT / 'full_worker'
    dirs = {'HF_HOME': 'huggingface', 'XDG_CACHE_HOME': 'xdg', 'NUMBA_CACHE_DIR': 'numba',
            'TORCHINDUCTOR_CACHE_DIR': 'inductor', 'TRITON_CACHE_DIR': 'triton',
            'TORCH_EXTENSIONS_DIR': 'extensions', 'VLLM_CACHE_ROOT': 'vllm',
            'CUDA_CACHE_PATH': 'cuda', 'YUE2_EVAL_CACHE': 'eval'}
    mkdirs([str(wc / v) for v in dirs.values()])
    for k, v in dirs.items():
        e[k] = str(wc / v)
    e['HF_HUB_OFFLINE'] = '1'
    e['TRANSFORMERS_OFFLINE'] = '1'
    e['HF_HUB_DISABLE_TELEMETRY'] = '1'
    e['VLLM_NO_USAGE_STATS'] = '1'
    e['DO_NOT_TRACK'] = '1'
    e['TOKENIZERS_PARALLELISM'] = 'false'
    e['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    e['PYTHONDONTWRITEBYTECODE'] = '1'
    e['PYTHONNOUSERSITE'] = '1'
    e['PYTHONPATH'] = str(EVAL_ROOT / 'src') + os.pathsep + str(EVAL_ROOT / 'vendor')
    e['PATH'] = str(EVAL_ROOT / 'bin') + os.pathsep + e.get('PATH', '/usr/bin:/bin')
    e['MOT_BUNDLE'] = str(EVAL_ROOT)
    e['VLLM_HOST_IP'] = '127.0.0.1'
    e['GLOO_SOCKET_IFNAME'] = 'lo'
    e['NCCL_SOCKET_IFNAME'] = 'lo'
    return e


def build_env(cond, base):
    prof = cond.get('env_profile', 'probe_e1')
    if prof == 'probe_e1':
        e = probe_e1_env(base)
    elif prof == 'full_v14_worker':
        e = full_worker_env(base)
    else:
        raise SystemExit('unknown env_profile %r' % prof)
    e['WSB_ROCM_ASR_BATCH'] = str(int(cond['inner']))
    for k, v in (cond.get('env_set') or {}).items():
        e[str(k)] = str(v)
    for k in (cond.get('env_unset') or []):
        e.pop(k, None)
    # make any env path directories referenced by HF/CACHE vars
    for k in ('HF_HOME', 'XDG_CACHE_HOME', 'NUMBA_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR',
              'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'VLLM_CACHE_ROOT', 'CUDA_CACHE_PATH',
              'YUE2_EVAL_CACHE', 'MIOPEN_USER_DB_PATH', 'MIOPEN_CUSTOM_CACHE_DIR'):
        v = e.get(k)
        if v and (str(v).startswith(str(ENVROOT)) or k.startswith('MIOPEN')):
            Path(v).mkdir(parents=True, exist_ok=True)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--only', nargs='*')
    args = ap.parse_args()

    for d in (RES, SPECS, LOGS, SUMS, ENVROOT):
        d.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    stage = manifest['stage']
    base = ensure_base_env()
    (ENVROOT / ('env_%s_%s.json' % (stage, 'probe_e1'))).write_text(json.dumps(probe_e1_env(base), indent=1) + '\n')
    (ENVROOT / ('env_%s_%s.json' % (stage, 'full_v14_worker'))).write_text(json.dumps(full_worker_env(base), indent=1) + '\n')

    summary = {'schema': 'yue2-v16-f05-stage-summary/1', 'stage': stage,
               'started_utc': utcnow(), 'manifest': str(args.manifest),
               'conditions': []}
    spath = SUMS / (stage + '.json')
    if spath.exists() and not args.force:
        try:
            summary = json.loads(spath.read_text())
            summary['conditions'] = [c for c in summary.get('conditions', [])]
        except Exception:
            pass

    def write_summary():
        spath.write_text(json.dumps(summary, indent=1) + '\n')

    for cond in manifest['conditions']:
        cid = cond['id']
        if args.only and cid not in args.only:
            continue
        outp = RES / (cid + '.json')
        logp = LOGS / (cid + '.log')
        if outp.exists() and not args.force:
            try:
                st = json.loads(outp.read_text()).get('status')
            except Exception:
                st = 'UNREADABLE'
            if st == 'COMPLETE':
                print('SKIP complete', cid, flush=True)
                continue

        spec = {'condition': cid, 'phase': cond.get('phase', cid), 'stage': stage,
                'groups': cond['groups'], 'expected_wsb_rocm_asr_batch': cond['inner'],
                'deterministic': bool(cond.get('deterministic', False)),
                'capture_margins': bool(cond.get('capture_margins', True)),
                'empty_cache': bool(cond.get('empty_cache', False)),
                'notes': cond.get('notes', '')}
        specp = SPECS / (cid + '.json')
        specp.write_text(json.dumps(spec, indent=1) + '\n')

        env = build_env(cond, base)
        (ENVROOT / ('condition_%s.json' % cid)).write_text(json.dumps(env, indent=1) + '\n')

        print('START', cid, 'inner', cond['inner'], 'env', cond.get('env_profile'), flush=True)
        t0 = time.time()
        logp.parent.mkdir(parents=True, exist_ok=True)
        with open(logp, 'ab') as lf:
            lf.write(('\n===== V16 F05 CONDITION %s start=%s =====\n' % (cid, utcnow())).encode())
            lf.flush()
            p = subprocess.run([METRICS_PY, str(PROBE), '--spec', str(specp), '--out', str(outp)],
                               env=env, stdout=lf, stderr=subprocess.STDOUT)
        wall = round(time.time() - t0, 1)
        st = None
        if outp.exists():
            try:
                st = json.loads(outp.read_text()).get('status')
            except Exception as e:
                st = 'UNREADABLE:%s' % e
        rec = {'id': cid, 'inner': cond['inner'], 'env_profile': cond.get('env_profile'),
               'rc': p.returncode, 'wall_s': wall, 'status': st, 'end_utc': utcnow(),
               'out': str(outp), 'log': str(logp)}
        summary['conditions'].append(rec)
        summary['updated_utc'] = utcnow()
        write_summary()
        print('END', cid, 'rc', p.returncode, 'wall', wall, 'status', st, flush=True)

    summary['finished_utc'] = utcnow()
    write_summary()
    print('STAGE DONE', stage, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
