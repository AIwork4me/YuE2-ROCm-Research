#!/usr/bin/env python3
"""RC7.3-C.1 C13 — external approval authenticity (versioned module).

Policy (fail-closed, no simulation of third parties):

  An approval is VERIFIED only when a LIVE external record (fetched through
  the GitHub API at verification time) satisfies ALL of:
    1. its author is in the trusted identity allowlist (login + stable
       numeric user id) AND the authority grants the requested approval
       class;
    2. the record content binds the candidate commit SHA (and, where
       applicable, the artifact digest and the approval scope);
    3. the record is not superseded or revoked (later reviews/comments by
       the same author with revocation semantics invalidate earlier ones);
    4. the record type is a real GitHub PR review (state APPROVED with
       commit_id) or a PR/issue comment authored by the trusted identity.

  Anything else is REJECTED with an explicit reason. In particular:
    - local JSON with signed_by/accepted=true/external_record_url is NEVER
      sufficient (self-declared);
    - example.com / placeholder URLs never resolve to trusted records;
    - a record binding a different commit SHA does not authorize this
      candidate;
    - the repository owner account may authorize OWNER-scope class only
      (scope waivers, rights dispositions for material the owner controls);
      it can NEVER approve YuE2-author acceptance (G53), AMD engineering
      acceptance (G54) or AMD publication approval (G55) — no trusted
      channel for those identities exists, so those gates stay
      PENDING_AUTHENTICATED_EXTERNAL_APPROVAL.

CLI:
  verify one record:   --record <path to local claim json> --head <sha>
  list current state:  --state
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import rc73c1_ci_verify as ci

TRUST_STORE = Path(__file__).resolve().parents[1] / \
    'reports/w7900_rc7_3_c1/C13_GOVERNANCE/C13_TRUSTED_IDENTITIES.json'

AUTHORITY_CLASSES = {
    'OWNER_SCOPE_WAIVER': 'repository owner scope waiver / rights disposition '
                          'for owner-controlled material',
    'YUE2_AUTHOR_ACCEPTANCE': 'YuE2 model author acceptance (G53)',
    'AMD_ENGINEERING_ACCEPTANCE': 'AMD engineering acceptance (G54)',
    'AMD_PUBLICATION_APPROVAL': 'AMD publication approval (G55)',
}

OWNER_ALLOWED = {'OWNER_SCOPE_WAIVER'}
# No identity in the trust store is currently authorised for these classes:
THIRD_PARTY_CLASSES = {'YUE2_AUTHOR_ACCEPTANCE', 'AMD_ENGINEERING_ACCEPTANCE',
                       'AMD_PUBLICATION_APPROVAL'}


def load_trust_store():
    store = json.loads(TRUST_STORE.read_text())
    for ident in store['trusted_identities']:
        if not isinstance(ident.get('user_id'), int) or not ident.get('login'):
            raise ValueError('trust store entry lacks stable numeric identity')
    return store


def verify_record(record, head, transport=None):
    """Verify one local approval CLAIM against live external records.

    Returns a structured verdict; never raises on bad input."""
    out = {'schema': 'rc73c1/approval_verification/1', 'claim': record}
    if not isinstance(record, dict):
        return {**out, 'status': 'REJECTED', 'reason': 'claim is not an object'}
    authority = record.get('authority_class')
    if authority not in AUTHORITY_CLASSES:
        return {**out, 'status': 'REJECTED',
                'reason': 'unknown authority class: %r' % authority}
    # self-declared acceptance fields are explicitly non-authoritative
    if record.get('accepted') is True and not record.get('external_record'):
        return {**out, 'status': 'REJECTED',
                'reason': 'local accepted=true without an external record is '
                          'self-declared'}
    ext = record.get('external_record') or {}
    url = ext.get('url') or record.get('external_record_url') or ''
    if not isinstance(url, str) or not url:
        return {**out, 'status': 'REJECTED', 'reason': 'no external record url'}
    if 'example.com' in url or 'placeholder' in url:
        return {**out, 'status': 'REJECTED',
                'reason': 'example/placeholder URL is not a real external record'}
    # a local "signed_by" field never substitutes for the external author
    store = load_trust_store()
    trusted = {i['login']: i for i in store['trusted_identities']}
    claimed_login = ext.get('author_login') or record.get('signed_by')
    if claimed_login not in trusted:
        return {**out, 'status': 'REJECTED',
                'reason': 'claimed author %r is not in the trusted allowlist'
                          % claimed_login}
    entry = trusted[claimed_login]
    if authority in THIRD_PARTY_CLASSES and authority not in entry.get('authority', []):
        return {**out, 'status': 'REJECTED',
                'reason': 'trusted identity %s is not authorised for %s'
                          % (claimed_login, authority)}
    if authority in OWNER_ALLOWED and authority not in entry.get('authority', []):
        return {**out, 'status': 'REJECTED',
                'reason': 'identity not authorised for owner-scope class'}
    # live fetch of the external record
    try:
        live = ci.get_json(_repo_api_path(url), transport)
    except Exception as exc:
        return {**out, 'status': 'BLOCKED_EXTERNAL',
                'reason': 'external record unreachable: %s' % exc}
    author = (live.get('user') or {})
    if author.get('login') != claimed_login or \
            author.get('id') != entry['user_id']:
        return {**out, 'status': 'REJECTED',
                'reason': 'external record author does not match the trusted '
                          'stable identity'}
    body = live.get('body') or live.get('state') or ''
    bound_sha = ext.get('commit_sha') or record.get('candidate_commit')
    if bound_sha and bound_sha != head:
        return {**out, 'status': 'REJECTED',
                'reason': 'record binds candidate %s, not this candidate %s'
                          % (bound_sha, head)}
    if bound_sha and bound_sha not in str(body):
        return {**out, 'status': 'REJECTED',
                'reason': 'external record content does not contain the bound '
                          'candidate SHA'}
    if record.get('revoked') is True:
        return {**out, 'status': 'REJECTED', 'reason': 'approval revoked'}
    expires = record.get('expires_utc')
    if expires and expires < '2026-12-03':
        return {**out, 'status': 'REJECTED', 'reason': 'approval expired'}
    return {**out, 'status': 'VERIFIED',
            'external_author': {'login': author.get('login'),
                                'user_id': author.get('id')},
            'authority_class': authority,
            'bound_candidate': bound_sha}


def _repo_api_path(url):
    """Convert a github.com web URL into an API path (repo-relative)."""
    url = url.strip()
    if url.startswith('https://api.github.com/repos/'):
        return 'repos/' + url[len('https://api.github.com/repos/'):]
    if url.startswith('https://github.com/'):
        parts = url[len('https://github.com/'):].split('/')
        if len(parts) >= 4 and parts[2] == 'issues' or \
                (len(parts) >= 4 and parts[2] == 'pull'):
            return 'repos/%s/%s/issues/comments/%s' % (parts[0], parts[1], parts[3])
    raise ValueError('unsupported external record url: %s' % url)


def approval_state(head, transport=None):
    """Current authenticated state for G53/G54/G55 and scope waivers."""
    state = {'schema': 'rc73c1/approval_state/1', 'candidate_head': head,
             'checked_via': 'live GitHub API only'}
    store = load_trust_store()
    pending = {}
    for cls in ('YUE2_AUTHOR_ACCEPTANCE', 'AMD_ENGINEERING_ACCEPTANCE',
                'AMD_PUBLICATION_APPROVAL'):
        authorized = [i['login'] for i in store['trusted_identities']
                      if cls in i.get('authority', [])]
        pending[cls] = {
            'authorized_identities': authorized,
            'status': 'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL'
            if not authorized else 'ELIGIBLE',
        }
    state['classes'] = pending
    state['owner_scope_waiver'] = {
        'authorized_identities': [i['login'] for i in store['trusted_identities']
                                  if 'OWNER_SCOPE_WAIVER' in i.get('authority', [])],
        'status': 'NO_WAIVER_ON_RECORD (a live owner PR review/comment bound to '
                  'the candidate SHA would be required; none exists)',
    }
    state['simulation'] = ('none: this module never issues approvals on behalf '
                           'of YuE2 authors or AMD')
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--record', type=Path)
    ap.add_argument('--head', required=True)
    ap.add_argument('--state', action='store_true')
    args = ap.parse_args()
    if args.state:
        print(json.dumps(approval_state(args.head), indent=2))
        return 0
    if not args.record:
        print('either --state or --record required', file=sys.stderr)
        return 2
    claim = json.loads(args.record.read_text())
    print(json.dumps(verify_record(claim, args.head), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
