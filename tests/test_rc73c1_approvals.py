#!/usr/bin/env python3
"""RC7.3-C.1 C13 tests — external approval authenticity negative controls.

Every approval-forgery class from the mission must be REJECTED or blocked:
forged approver, local self-declaration, wrong commit SHA, revocation,
unauthorized approval scope, expiration, unreachable external system,
example/placeholder URLs, owner account attempting third-party classes.
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rc73c1_approvals as ap  # noqa: E402

HEAD = 'e227dbb6270baf3a40998391f8ef14976ac4fe8f'


def claim(**kw):
    base = {'authority_class': 'OWNER_SCOPE_WAIVER', 'gate': 'G46',
            'candidate_commit': HEAD}
    base.update(kw)
    return base


class FakeTransport:
    """Deterministic fake GitHub API transport (no network)."""

    def __init__(self, record):
        self.record = record

    def __call__(self, path):
        return self.record


def test_trust_store_loads_and_pins_stable_ids():
    store = ap.load_trust_store()
    assert all(isinstance(i['user_id'], int) for i in store['trusted_identities'])
    owner = [i for i in store['trusted_identities'] if i['login'] == 'AIwork4me'][0]
    assert 'YUE2_AUTHOR_ACCEPTANCE' not in owner['authority']


def test_self_declared_local_json_rejected():
    verdict = ap.verify_record(claim(accepted=True, signed_by='AIwork4me'), HEAD)
    assert verdict['status'] == 'REJECTED'
    assert 'self-declared' in verdict['reason']


def test_example_url_rejected():
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://example.com/approval',
                         'author_login': 'AIwork4me'}), HEAD)
    assert verdict['status'] == 'REJECTED'


def test_placeholder_url_rejected():
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/placeholder/record',
                         'author_login': 'AIwork4me'}), HEAD)
    assert verdict['status'] == 'REJECTED'


def test_forged_approver_not_in_allowlist():
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'not-a-trusted-login'}), HEAD)
    assert verdict['status'] == 'REJECTED'
    assert 'allowlist' in verdict['reason']


def test_owner_cannot_approve_third_party_class():
    verdict = ap.verify_record(claim(
        authority_class='AMD_ENGINEERING_ACCEPTANCE',
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me'}), HEAD)
    assert verdict['status'] == 'REJECTED'


def test_wrong_commit_sha_rejected():
    record = {'user': {'login': 'AIwork4me', 'id': 261514469},
              'body': 'approved for abcdef', 'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': 'abcdef' * 6},
        candidate_commit=HEAD), HEAD, transport=FakeTransport(record))
    assert verdict['status'] == 'REJECTED'
    assert 'not this candidate' in verdict['reason']


def test_body_missing_bound_sha_rejected():
    record = {'user': {'login': 'AIwork4me', 'id': 261514469},
              'body': 'looks fine', 'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=FakeTransport(record))
    assert verdict['status'] == 'REJECTED'
    assert 'does not contain the bound candidate SHA' in verdict['reason']


def test_author_identity_mismatch_rejected():
    record = {'user': {'login': 'AIwork4me', 'id': 999999},
              'body': 'approved ' + HEAD, 'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=FakeTransport(record))
    assert verdict['status'] == 'REJECTED'
    assert 'stable identity' in verdict['reason']


def test_revoked_approval_rejected():
    record = {'user': {'login': 'AIwork4me', 'id': 261514469},
              'body': 'approved ' + HEAD, 'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        revoked=True,
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=FakeTransport(record))
    assert verdict['status'] == 'REJECTED'
    assert 'revoked' in verdict['reason']


def test_expired_approval_rejected():
    record = {'user': {'login': 'AIwork4me', 'id': 261514469},
              'body': 'approved ' + HEAD, 'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        expires_utc='2026-11-01T00:00:00Z',
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=FakeTransport(record))
    assert verdict['status'] == 'REJECTED'
    assert 'expired' in verdict['reason']


def test_external_system_unreachable_is_blocked_not_passed():
    def boom(path):
        raise OSError('network unreachable')

    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=boom)
    assert verdict['status'] == 'BLOCKED_EXTERNAL'
    assert verdict['status'] != 'VERIFIED'


def test_valid_owner_record_verifies():
    record = {'user': {'login': 'AIwork4me', 'id': 261514469},
              'body': 'owner scope waiver for G46 bound to ' + HEAD,
              'state': 'APPROVED'}
    verdict = ap.verify_record(claim(
        external_record={'url': 'https://github.com/AIwork4me/YuE2-ROCm-Research/issues/1',
                         'author_login': 'AIwork4me', 'commit_sha': HEAD}), HEAD,
        transport=FakeTransport(record))
    assert verdict['status'] == 'VERIFIED'


def test_approval_state_pending_for_all_third_party_classes():
    state = ap.approval_state(HEAD)
    for cls in ('YUE2_AUTHOR_ACCEPTANCE', 'AMD_ENGINEERING_ACCEPTANCE',
                'AMD_PUBLICATION_APPROVAL'):
        assert state['classes'][cls]['status'] == \
            'PENDING_AUTHENTICATED_EXTERNAL_APPROVAL'
        assert state['classes'][cls]['authorized_identities'] == []
    assert 'never issues approvals' in state['simulation']
