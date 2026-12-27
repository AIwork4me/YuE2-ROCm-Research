#!/usr/bin/env python3
"""Fail-loud tests for the F02 graph audit hook (CPU only)."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, '/home/rocm/yue2-int8-blog-1.4/src/sglang/python')


def run(mode):
    import sglang.srt.models.yue2.graph_audit as ga
    out = {'mode': mode}
    if mode == 'badpath':
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG'] = '/proc/f02_no_such_dir/x.jsonl'
        try:
            ga.ensure_installed()
            out['raised'] = False
        except Exception as exc:
            out['raised'] = True
            out['error_type'] = type(exc).__name__
            out['error'] = str(exc)[:300]
    elif mode == 'missingsite':
        d = tempfile.mkdtemp(prefix='f02_audit_')
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG'] = os.path.join(d, 'events.jsonl')
        ga.ensure_installed()
        ga._SITES.discard('cuda_graph.capture')
        try:
            ga.assert_ready()
            out['raised'] = False
        except Exception as exc:
            out['raised'] = True
            out['error_type'] = type(exc).__name__
            out['error'] = str(exc)[:300]
    elif mode == 'badidentity':
        d = tempfile.mkdtemp(prefix='f02_audit_')
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG'] = os.path.join(d, 'events.jsonl')
        ga.ensure_installed()
        p = os.path.join(d, 'worker_identity.json')
        Path(p).write_text(json.dumps({'graph_audit_hook': False, 'graph_audit_digest': 'x'}))
        try:
            ga.assert_identity_file(p)
            out['raised'] = False
        except Exception as exc:
            out['raised'] = True
            out['error_type'] = type(exc).__name__
            out['error'] = str(exc)[:300]
    elif mode == 'happy':
        d = tempfile.mkdtemp(prefix='f02_audit_')
        os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG'] = os.path.join(d, 'events.jsonl')
        ga.ensure_installed()
        ga.register_sites(ga.REQUIRED_SITES)
        ga.assert_ready()
        ga.begin_request('hook_happy_test', seed=1)
        ga.emit('demo_event', value=42)
        ga.end_request()
        lines = Path(os.environ['SGLANG_YUE2_GRAPH_AUDIT_LOG']).read_text().splitlines()
        out['n_lines'] = len(lines)
        out['events'] = [json.loads(x).get('event') for x in lines]
        out['digest'] = ga.digest_info()['digest']
    elif mode == 'disabled':
        os.environ.pop('SGLANG_YUE2_GRAPH_AUDIT_LOG', None)
        out['enabled'] = ga.enabled()
        out['ensure_installed'] = ga.ensure_installed()
        ga.assert_ready()
        ga.begin_request('x')
    print(json.dumps(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode')
    a = ap.parse_args()
    run(a.mode)
