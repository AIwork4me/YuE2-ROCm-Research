#!/usr/bin/env python3
"""RC7.3-B versioned successor of scripts/rc73_verify_frozen.py (v1).

Read-only CPU verification of every entry in the pinned RC7.2 freeze manifest
with full-hash contract. Differences from v1, all discovered by root-cause
analysis of v1's 10 non-verified entries on the original evidence host
(reports/w7900_rc7_3_b/B01_EVIDENCE_INTEGRITY_REPORT.md):

1. In-tree symlinks: the RC7.2 freeze manifest recorded, for 9 entries that are
   symlinks in the evidence tree, the *target* content size and SHA256 (the
   freeze tool hashed through symlinks). v1 refuses any symlink, which makes
   those 9 entries permanent 'error' rows even when the resolved target content
   is byte-identical to the pinned values. v2 verifies the resolved target
   content against the pinned size+SHA256 and reports status
   'verified_symlink' with the resolved path, plus the raw link target. The
   link identity itself is not recorded by the historical manifest and is
   therefore disclosed as a residual limitation, never silently assumed.
2. NFS metadata race false positives: on the evidence NFS server a read can
   update server-side ctime (atime-touch side effect) while the client's
   attribute cache still serves the pre-read ctime, so v1's
   st_ctime_ns-strict identity check flags 'file changed during verification'
   on arbitrary entries per run. v2 keeps the mandatory identity
   (st_dev, st_ino, st_size, st_mtime_ns) as the race guard, records
   ctime-only drift as a disclosed advisory event, and treats the pinned
   SHA256 as authoritative for content.
3. Bounded retry (3 attempts) for transient OSError during read/stat, each
   retry disclosed.
4. Reports unique physical file count (deduplicated by st_dev, st_ino) in
   addition to the allocated manifest entry count, so overlap and symlink
   aliasing are visible.

Keeps v1 guarantees: pinned manifest Git blob identity and pinned entry count
checked before anything is read; schema validation; duplicate JSON key
detection; unsafe relative-path rejection; regular-file requirement for
non-symlink entries; root-map for reviewed relocation; no writes to evidence;
report on stdout, redirect only outside protected roots. Exit 0 only when
every allocated entry is verified (regular or symlink); exit 1 for any
modified/missing/error; exit 2 for invalid manifest/configuration.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import time

PINNED_BLOB = '2b97224aee8748c324780cce70d6e5530b5eaef8'
PINNED_COUNT = 83390
MAX_RETRIES = 3
MANDATORY_ID = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def blob_id(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
        after = os.fstat(stream.fileno())
    return h, opened, after


def verify_entry(root, rel, meta, stats):
    """Verify one manifest entry. Returns (status, detail, physical_key)."""
    parts = PurePosixPath(rel)
    if parts.is_absolute() or '..' in parts.parts or '\\' in rel or ':' in rel:
        raise ValueError('unsafe relative path')
    if not re.fullmatch('[0-9a-f]{64}', meta.get('sha256', '')):
        raise ValueError('invalid frozen digest')
    size = meta.get('size')
    if type(size) is not int or size < 0:
        raise ValueError('invalid frozen size')
    path = root.joinpath(*parts.parts)
    lmode = os.lstat(path).st_mode
    if stat.S_ISLNK(lmode):
        raw_target = os.readlink(path)
        resolved = path.resolve(strict=True)
        tstat = resolved.stat()
        if not stat.S_ISREG(tstat.st_mode):
            raise ValueError('symlink target is not a regular file')
        digest, opened, after = hash_file(resolved)
        identity = {MANDATORY_ID(s) for s in (tstat, opened, after, resolved.stat())}
        if len(identity) != 1:
            raise ValueError('symlink target changed during verification')
        ok = tstat.st_size == size and digest.hexdigest() == meta['sha256']
        status = 'verified_symlink' if ok else 'modified'
        inside = str(resolved).startswith(str(root.resolve()) + os.sep)
        detail = {'link_target': raw_target, 'resolved': str(resolved),
                  'resolved_inside_root': inside}
        return status, detail, (tstat.st_dev, tstat.st_ino)
    if path.resolve(strict=True) != path.absolute():
        raise ValueError('symlink or noncanonical path')
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('not a regular file')
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            digest, opened, after = hash_file(path)
            final = path.stat()
            mandatory = {MANDATORY_ID(s) for s in (before, opened, after, final)}
            if len(mandatory) != 1:
                raise ValueError('file changed during verification')
            ctimes = {s.st_ctime_ns for s in (before, opened, after, final)}
            if len(ctimes) != 1:
                stats['ctime_drift_events'].append(
                    {'path': rel, 'before_ctime_ns': before.st_ctime_ns,
                     'final_ctime_ns': final.st_ctime_ns})
            ok = before.st_size == size and digest.hexdigest() == meta['sha256']
            return ('verified' if ok else 'modified'), None, (before.st_dev, before.st_ino)
        except OSError as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                stats['retries'].append({'path': rel, 'attempt': attempt,
                                         'error': f'{type(exc).__name__}: {exc}'})
                time.sleep(1.0 + attempt)
                before = path.stat()
            else:
                raise
    raise last_error


def check(manifest_path, expected_blob, expected_count, root_map):
    raw = Path(manifest_path).read_bytes()
    if blob_id(raw) != expected_blob:
        raise ValueError('manifest Git blob identity mismatch')
    manifest = json.loads(raw, object_pairs_hook=unique_object)
    if manifest.get('schema') != 'rc72/frozen_evidence_manifest/1':
        raise ValueError('unsupported manifest schema')
    if manifest.get('total_files') != expected_count or expected_count <= 0:
        raise ValueError('manifest total differs from independently pinned count')
    roots = manifest['roots']
    names = [r['root'] for r in roots]
    if len(set(names)) != len(names) or set(root_map) - set(names):
        raise ValueError('duplicate or unknown root')
    if sum(len(r['file_manifest']) for r in roots) != expected_count:
        raise ValueError('entry count mismatch or freeze errors')
    counts = dict(allocated=expected_count, verified=0, verified_symlink=0,
                  modified=0, missing=0, error=0)
    stats = {'ctime_drift_events': [], 'retries': []}
    findings = []
    physical = set()
    for i, row in enumerate(roots):
        entries = row['file_manifest']
        if row.get('exists') is not True or row.get('files') != len(entries):
            raise ValueError('incomplete frozen root')
        root = Path(root_map.get(row['root'], row['root']))
        if not root.is_absolute():
            raise ValueError('root must be absolute')
        for j, (rel, meta) in enumerate(entries.items()):
            code = 'error'
            detail = None
            try:
                code, detail, key = verify_entry(root, rel, meta, stats)
                if key is not None:
                    physical.add(key)
            except FileNotFoundError:
                code = 'missing'
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                code = 'error'
                detail = {'error': f'{type(exc).__name__}: {exc}'}
            if code == 'verified':
                counts['verified'] += 1
            elif code == 'verified_symlink':
                counts['verified_symlink'] += 1
            else:
                counts[code] += 1
            if code not in ('verified', 'verified_symlink'):
                findings.append({'root_index': i, 'entry_index': j, 'status': code})
            elif detail is not None:
                findings.append({'root_index': i, 'entry_index': j,
                                 'status': code, 'detail': detail})
    verified_total = counts['verified'] + counts['verified_symlink']
    return {'schema': 'rc73/full_frozen_verification/2',
            'manifest_git_blob': expected_blob,
            'expected_entries': expected_count,
            'counts': counts,
            'verified_total': verified_total,
            'unique_physical_files': len(physical),
            'symlink_entries': [f for f in findings if f['status'] == 'verified_symlink'],
            'ctime_drift_events': stats['ctime_drift_events'],
            'transient_retries': stats['retries'],
            'other_findings': [f for f in findings
                               if f['status'] not in ('verified', 'verified_symlink')],
            'scope': 'every frozen manifest entry verified by full SHA256 re-hash; '
                     'in-tree symlink entries verified at resolved target per the '
                     'original manifest semantics and disclosed; not an inventory '
                     'of new files',
            'verdict': 'PASS' if verified_total == expected_count
                       and counts['modified'] == 0 and counts['missing'] == 0
                       and counts['error'] == 0 else 'FAIL'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root-map', type=Path)
    args = parser.parse_args()
    try:
        mapping = json.loads(args.root_map.read_text(),
                              object_pairs_hook=unique_object) if args.root_map else {}
        result = check(args.manifest, PINNED_BLOB, PINNED_COUNT, mapping)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(json.dumps({'verdict': 'ERROR', 'error_type': type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
