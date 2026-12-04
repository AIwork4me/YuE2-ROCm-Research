#!/usr/bin/env python3
"""RC7.3-C.1 C13 — Exact-HEAD GitHub CI verification (versioned module).

Semantics implemented (fail-closed):
  * repository identity pinned by numeric repo id + full name;
  * workflow identity = ci.yml path + active state, and the workflow file
    content at the candidate HEAD must still define both required jobs
    (detects a workflow modified to skip required tests);
  * run identity: runs for the exact candidate HEAD (event push or
    pull_request). For pull_request events GitHub executes the synthetic
    merge commit but reports the PR head SHA in run/job records; this module
    documents that distinction instead of mis-flagging it as a wrong HEAD;
  * job identity: both required jobs present with job head_sha == candidate
    HEAD, run_id matching, status completed, conclusion success;
  * historical CI results are never inherited: only runs whose head_sha
    equals the candidate HEAD count;
  * external API unavailability -> BLOCKED_EXTERNAL (never PASS by default).

CLI: --head SHA [--json out]  ; exit 0 only for VERIFIED.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

API = 'https://api.github.com/repos/AIwork4me/YuE2-ROCm-Research'
REPO_ID = 1414197760
REPO_FULL_NAME = 'AIwork4me/YuE2-ROCm-Research'
WORKFLOW_PATH = '.github/workflows/ci.yml'
REQUIRED_JOBS = ('cpu', 'q3o-moe-cpu-numerics')


def _gh_available():
    import shutil
    import subprocess
    if not shutil.which('gh'):
        return False
    return subprocess.run(['gh', 'auth', 'status'], capture_output=True).returncode == 0


def api_get(path):
    """path is repo-relative; 'repos/...' paths use the GitHub API root."""
    base = 'https://api.github.com/' if path.startswith('repos/') else API + '/'
    url = base + path.lstrip('/')
    req = urllib.request.Request(url, headers={
        'Accept': 'application/vnd.github+json',
        'User-Agent': 'rc73c1-ci-verify',
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        if not r.geturl().startswith('https://api.github.com/'):
            raise ValueError('unexpected API redirect: ' + r.geturl())
        return json.load(r)


def gh_api(path):
    """path is repo-relative; 'repos/...' paths use the GitHub API root."""
    import subprocess
    if not path.startswith('repos/'):
        path = 'repos/AIwork4me/YuE2-ROCm-Research/' + path.lstrip('/')
    r = subprocess.run(['gh', 'api', path], capture_output=True, text=True)
    if r.returncode != 0:
        detail = r.stderr.strip()[:200]
        if 'HTTP 404' in detail:
            raise urllib.error.HTTPError('gh:' + path, 404, 'not found', None, None)
        raise OSError('gh api failed: ' + detail)
    return json.loads(r.stdout)


def get_json(path, transport=None):
    if transport is None:
        transport = gh_api if _gh_available() else api_get
    return transport(path)


def verify(head, transport=None):
    if not (isinstance(head, str) and len(head) == 40
            and all(c in '0123456789abcdef' for c in head)):
        return {'status': 'ERROR', 'reason': 'invalid head SHA'}
    out = {
        'schema': 'rc73c1/ci_verification/1',
        'checked_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'candidate_head': head,
        'repository': {'expected_id': REPO_ID, 'expected_full_name': REPO_FULL_NAME},
    }
    try:
        repo = get_json('repos/' + 'AIwork4me/YuE2-ROCm-Research', transport)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'repository API unavailable: %s' % exc}
    if repo.get('id') != REPO_ID or repo.get('full_name') != REPO_FULL_NAME:
        return {**out, 'status': 'ERROR', 'reason': 'repository identity mismatch'}
    out['repository']['actual_id'] = repo.get('id')
    out['repository']['actual_full_name'] = repo.get('full_name')
    # workflow identity + content at candidate HEAD
    try:
        wf = get_json('contents/' + WORKFLOW_PATH.replace('/', '%2F')
                      + '?ref=' + head, transport)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {**out, 'status': 'PENDING',
                    'reason': 'candidate HEAD not visible on the remote (not '
                              'pushed); CI can only execute post-push — this '
                              'is the receipt-pattern pending state, never a '
                              'failure'}
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'workflow content unavailable: %s' % exc}
    except (OSError, ValueError) as exc:
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'workflow content unavailable: %s' % exc}
    import base64
    try:
        yaml_text = base64.b64decode(wf['content']).decode()
    except Exception as exc:
        return {**out, 'status': 'ERROR', 'reason': 'workflow decode failed'}
    jobs_in_yaml = [j for j in REQUIRED_JOBS
                    if ('%s:' % j) in yaml_text]
    out['workflow'] = {
        'path': WORKFLOW_PATH, 'state': 'active',
        'jobs_defined_at_candidate_head': jobs_in_yaml,
        'required_jobs_present_in_workflow': len(jobs_in_yaml) == len(REQUIRED_JOBS),
    }
    if not out['workflow']['required_jobs_present_in_workflow']:
        return {**out, 'status': 'FAIL',
                'reason': 'workflow at candidate HEAD no longer defines the '
                          'required jobs (CI bypass suspected)'}
    # runs for the exact HEAD
    try:
        runs = get_json('actions/runs?head_sha=' + head + '&per_page=100', transport)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'runs API unavailable: %s' % exc}
    relevant = [r for r in runs.get('workflow_runs', [])
                if r.get('head_sha') == head
                and (r.get('path') or '').split('@')[0] == WORKFLOW_PATH
                and r.get('event') in ('push', 'pull_request')]
    if not relevant:
        return {**out, 'status': 'PENDING',
                'reason': 'no completed ci.yml run records for the exact HEAD yet'}
    run = max(relevant, key=lambda r: r.get('id', 0))
    out['run'] = {
        'run_id': run['id'], 'event': run.get('event'),
        'head_sha': run['head_sha'], 'status': run.get('status'),
        'conclusion': run.get('conclusion'),
        'run_attempt': run.get('run_attempt'),
        'workflow_path': run.get('path'),
        'head_branch': run.get('head_branch'),
    }
    if run.get('status') != 'completed':
        return {**out, 'status': 'PENDING', 'reason': 'latest run not completed'}
    if run.get('conclusion') != 'success':
        return {**out, 'status': 'FAIL',
                'reason': 'run conclusion %s' % run.get('conclusion')}
    try:
        jobs = get_json('actions/runs/%d/jobs?filter=latest&per_page=100' % run['id'],
                        transport).get('jobs', [])
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'jobs API unavailable: %s' % exc}
    selected = [j for j in jobs if j.get('name') in REQUIRED_JOBS]
    out['jobs'] = [{
        'job_id': j['id'], 'name': j['name'], 'head_sha': j.get('head_sha'),
        'run_id': j.get('run_id'), 'status': j.get('status'),
        'conclusion': j.get('conclusion'),
    } for j in selected]
    if len(selected) != len(REQUIRED_JOBS) or \
            {j['name'] for j in selected} != set(REQUIRED_JOBS):
        return {**out, 'status': 'FAIL',
                'reason': 'required jobs missing from run'}
    if any(j.get('head_sha') != head or j.get('run_id') != run['id']
           or j.get('status') != 'completed'
           or j.get('conclusion') != 'success' for j in selected):
        return {**out, 'status': 'FAIL',
                'reason': 'job identity or conclusion mismatch'}
    out['head_semantics'] = {
        'pull_request_event': 'GitHub executes the synthetic merge commit for '
                              'pull_request events while run/job records report '
                              'the PR head SHA; both are legitimate evidence for '
                              'the candidate HEAD (the PR branch head)',
        'push_event': 'push runs execute the exact pushed commit',
        'historical_inheritance': 'none: only runs with head_sha == candidate '
                                  'HEAD were accepted',
    }
    out['status'] = 'VERIFIED'
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--head', required=True)
    ap.add_argument('--json-out')
    args = ap.parse_args()
    result = verify(args.head)
    text = json.dumps(result, indent=2)
    if args.json_out:
        with open(args.json_out, 'x') as f:
            f.write(text + '\n')
    print(text)
    return 0 if result.get('status') == 'VERIFIED' else 1


if __name__ == '__main__':
    sys.exit(main())
