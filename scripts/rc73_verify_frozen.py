#!/usr/bin/env python3
"""Read-only CPU verification of every entry in a pinned RC7.2 freeze manifest.

Run on an authorized, quiescent copy of the protected roots. No GPU imports,
no new baseline, no writes to evidence. The expected Git blob ID must come
from an independently selected historical commit, not from the input itself.
Optional root map JSON maps original absolute roots to relocated absolute roots.
Report goes to stdout; redirect only to a location outside protected roots.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys

PINNED_BLOB = '2b97224aee8748c324780cce70d6e5530b5eaef8'
PINNED_COUNT = 83390


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def blob_id(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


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
    counts = dict(verified=0, modified=0, missing=0, error=0)
    findings = []
    for i, row in enumerate(roots):
        entries = row['file_manifest']
        if row.get('exists') is not True or row.get('files') != len(entries):
            raise ValueError('incomplete frozen root')
        root = Path(root_map.get(row['root'], row['root']))
        if not root.is_absolute():
            raise ValueError('root must be absolute')
        for j, (rel, meta) in enumerate(entries.items()):
            code = 'error'
            try:
                parts = PurePosixPath(rel)
                if parts.is_absolute() or '..' in parts.parts or '\\' in rel or ':' in rel:
                    raise ValueError('unsafe relative path')
                if not re.fullmatch('[0-9a-f]{64}', meta.get('sha256', '')):
                    raise ValueError('invalid frozen digest')
                size = meta.get('size')
                if type(size) is not int or size < 0:
                    raise ValueError('invalid frozen size')
                path = root.joinpath(*parts.parts)
                # Refuse symlink traversal (including a relocated root).
                if path.resolve(strict=True) != path.absolute():
                    raise ValueError('symlink or noncanonical path')
                before = path.stat()
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError('not a regular file')
                h = hashlib.sha256()
                with path.open('rb') as stream:
                    opened = os.fstat(stream.fileno())
                    for block in iter(lambda: stream.read(1 << 22), b''):
                        h.update(block)
                    after = os.fstat(stream.fileno())
                identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                if len({identity(s) for s in (before, opened, after, path.stat())}) != 1:
                    raise ValueError('file changed during verification')
                code = 'verified' if before.st_size == size and h.hexdigest() == meta['sha256'] else 'modified'
            except FileNotFoundError:
                code = 'missing'
            except (OSError, ValueError, TypeError, AttributeError):
                code = 'error'
            counts[code] += 1
            if code != 'verified':
                findings.append({'root_index': i, 'entry_index': j, 'status': code})
    return {'schema': 'rc73/full_frozen_verification/1', 'manifest_git_blob': expected_blob,
            'expected_entries': expected_count, 'counts': counts, 'findings': findings,
            'scope': 'every frozen manifest entry; not an inventory of new files',
            'verdict': 'PASS' if counts['verified'] == expected_count else 'FAIL'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root-map', type=Path)
    args = parser.parse_args()
    try:
        mapping = json.loads(args.root_map.read_text(), object_pairs_hook=unique_object) if args.root_map else {}
        result = check(args.manifest, PINNED_BLOB, PINNED_COUNT, mapping)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(json.dumps({'verdict': 'ERROR', 'error_type': type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
