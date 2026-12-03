#!/usr/bin/env python3
"""RC7.3-B — explicit evaluator profiles: corrected vs legacy Q3O selection.

The historical README five-metric command (rc71_eval_orchestrate.py) drives the
LEGACY 30-second-truncated Q3O judge (rc5_q3o_judge.py, arm identity
e1f61650...). The corrected full-audio arm (rc72_q3o_rescore.py, identity
fb0dc1c4...) is a separate command. This tool makes the selection EXPLICIT and
fail-closed: it prints/executes the exact command for a named profile, binds
output roots per profile, and refuses to mix arms in one output directory.

Profiles:
  inputs     build evaluation_inputs.jsonl from a campaign
  per        Qwen3-ASR vLLM x4 repeats (per-asr venv) + official scorer
  select     official best-of-2 selection (192)
  metrics    SongBench + MuLan + AllMusicCaps (metrics/eval venvs)
  q3o-legacy LEGACY 30 s-truncated Q3O judge (reproducibility of RC7.1 numbers)
  q3o-corrected  CORRECTED full-audio Q3O judge (the RC7.2 fix, vLLM parity)
  all-legacy full workflow, legacy Q3O
  all-corrected  full workflow, corrected Q3O  (the default recommended)

No cross-arm receipt reuse: each Q3O profile writes to its own out-root
(<out>/q3o for legacy; <out>/q3o_corrected for corrected) and the rescore
adapter binds a distinct identity_sha256 in every receipt.

Usage:
  python3 scripts/rc73_eval_profile.py --profile q3o-corrected \
      --repo /data/yue2/rc73/fresh_ws/repo \
      --evaluator-root /data/yue2/rc73/fresh_ws/evaluator \
      --campaign <campaign_dir> --out <eval_out_dir> [--per-venv ...] [--exec]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = '/data/yue2/rc73/fresh_ws/repo'
DEFAULT_EVALUATOR = '/data/yue2/rc73/fresh_ws/evaluator'
DEFAULT_PER_VENV = '/data/yue2/rc73/fresh_ws/venvs/per-asr/bin/python'
LEGACY_ID = 'e1f616505045e7d8c8ffc010034bc0caab8bef21df726cc0fb7ce1cc9c442286'
CORRECTED_ID = 'fb0dc1c44453350e754d1330ac9046309e8590f00bb91b8da1e19ddad38c9e3d'


def build_commands(a) -> list[dict]:
    repo = Path(a.repo)
    ev = Path(a.evaluator_root)
    camp = Path(a.campaign)
    out = Path(a.out)
    py_metrics = str(Path(a.evaluator_root).parent / 'venvs' / 'metrics' / 'bin' / 'python')
    per = [str(a.per_venv), str(repo / 'scripts/rc71_run_per.py')]
    orchestrate = [sys.executable, str(repo / 'scripts/rc71_eval_orchestrate.py')]

    def per_stage():
        return per + ['--campaign', str(camp), '--out', str(out),
                      '--evaluator-root', str(ev)]

    def metrics_stage():
        return [sys.executable, str(repo / 'scripts/rc71_run_metrics.py'),
                '--campaign', str(camp), '--out', str(out),
                '--evaluator-root', str(ev)]

    def select_stage():
        return [sys.executable, str(repo / 'scripts/rc71_select_192.py'),
                '--eval', str(out)]

    def q3o_legacy():
        return [sys.executable, str(repo / 'scripts/rc71_run_q3o.py'),
                '--campaign', str(camp), '--out', str(out),
                '--evaluator-root', str(ev)]

    def q3o_corrected():
        return [py_metrics, str(repo / 'scripts/rc72_q3o_rescore.py'),
                '--evaluator-root', str(ev),
                '--rows', str(out / 'q3o_rows.jsonl'),
                '--out', str(out / 'q3o_corrected')]

    stages = {
        'inputs': [orchestrate + ['--campaign', str(camp), '--out', str(out),
                                  '--evaluator-root', str(ev), '--stage', 'inputs'],
                   {'identity': 'campaign-inputs'}],
        'per': [per_stage(), {'identity': 'qwen3-asr-vllm-rocm (per-asr venv)'}],
        'select': [select_stage(), {'identity': 'official selection.YuE2 key'}],
        'metrics': [metrics_stage(), {'identity': 'wsb_eval songbench/mulan/amc (metrics+eval venvs)'}],
        'q3o-legacy': [q3o_legacy(), {'identity': f'Q3O_RC71_LEGACY {LEGACY_ID[:16]}…'}],
        'q3o-corrected': [q3o_corrected(), {'identity': f'Q3O_RC72_CORRECTED {CORRECTED_ID[:16]}…'}],
    }
    if a.profile == 'all-legacy':
        return [stages['inputs'], stages['per'], stages['select'], stages['metrics'],
                stages['q3o-legacy']]
    if a.profile == 'all-corrected':
        return [stages['inputs'], stages['per'], stages['select'], stages['metrics'],
                stages['q3o-corrected']]
    if a.profile in stages:
        return [stages[a.profile]]
    raise SystemExit(f'unknown profile: {a.profile}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', required=True,
                    choices=['inputs', 'per', 'select', 'metrics', 'q3o-legacy',
                             'q3o-corrected', 'all-legacy', 'all-corrected'])
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--evaluator-root', default=DEFAULT_EVALUATOR)
    ap.add_argument('--per-venv', default=DEFAULT_PER_VENV)
    ap.add_argument('--campaign', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--exec', dest='execute', action='store_true')
    a = ap.parse_args()
    if a.profile in ('per', 'select', 'metrics', 'q3o-legacy', 'q3o-corrected',
                     'all-legacy', 'all-corrected') and not (a.campaign and a.out):
        ap.error('--campaign and --out are required for this profile')
    steps = build_commands(a)
    for cmd, ident in steps:
        print(f"[{a.profile}] {ident['identity']}")
        print('  ' + ' '.join(cmd))
    if a.execute:
        for cmd, ident in steps:
            print(f"[exec] {ident['identity']}", flush=True)
            r = subprocess.run(cmd)
            if r.returncode:
                print(f'[exec] FAILED rc={r.returncode}: {cmd}')
                return r.returncode
    return 0


if __name__ == '__main__':
    sys.exit(main())
