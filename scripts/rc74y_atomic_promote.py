#!/usr/bin/env python3
"""Capability-based no-clobber publication for worker slots.

Facts established on the campaign target (NFSv4.1, Linux 6.8):
  * advisory flock works across processes;
  * renameat2(RENAME_NOREPLACE) is NOT implemented by the NFS client
    (EINVAL), so single-syscall atomic rename is unavailable;
  * mkdir(2) is atomic and exclusive on the same mount;
  * hardlink(2) and fsync work.

`promote` therefore selects one of two receipted primitives:

  ATOMIC_RENAME_NOREPLACE   - one renameat2 syscall (local filesystems).
  TWO_PHASE_COMMIT_NFS      - under the slot lease: exclusive mkdir(final),
                              hardlink/copy every payload file, fsync payload
                              and parent, then publish PROMOTION_COMMIT.json
                              (fsync last). Readers/verifiers fail closed on a
                              missing/invalid commit marker. A crash leaves a
                              non-committed final which the next lease holder
                              quarantines (never deletes) before retrying.

No-clobber is preserved: mkdir fails with EEXIST and nothing is overwritten.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from rc807r_atomic_quarantine import rename_noreplace

COMMIT = "PROMOTION_COMMIT.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fsync_path(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _walk_files(root: Path):
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            yield p, p.relative_to(root)


def _two_phase(partial: Path, final: Path, slot: str) -> dict:
    os.mkdir(final)  # exclusive; EEXIST is a no-clobber failure
    files = {}
    for src, rel in _walk_files(partial):
        dst = final / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        fsync_path(dst)
        files[str(rel)] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}
    fsync_path(final)
    commit = {
        "schema": "rc74y-promotion-commit/1",
        "slot": slot,
        "primitive": "TWO_PHASE_COMMIT_NFS",
        "published_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": files,
    }
    tmp = final / (COMMIT + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(commit, indent=2, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final / COMMIT)  # within final: atomic on NFS
    fsync_path(final)
    return {"primitive": "TWO_PHASE_COMMIT_NFS", "files": len(files)}


def promote(lease) -> dict:
    parent = lease.parent
    slot = lease.slot
    partial = parent / (slot + ".partial")
    final = parent / slot
    try:
        rename_noreplace(partial, final)
        return {"primitive": "ATOMIC_RENAME_NOREPLACE", "files": None}
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
    result = _two_phase(partial, final, slot)
    # remove the empty source tree only after the commit marker is durable;
    # any leftover is evidence, so use a quarantine rename instead of delete
    try:
        q = parent / (slot + ".promoted-partial-" + str(int(time.time())))
        os.rename(partial, q)
        result["partial_quarantined"] = str(q)
    except OSError:
        pass
    return result


def verify_published(final: Path) -> dict:
    """Fail-closed reader check for the two-phase format."""
    final = Path(final)
    commit_path = final / COMMIT
    if not commit_path.is_file():
        return {"committed": False, "reason": "missing commit marker"}
    commit = json.loads(commit_path.read_text())
    if commit.get("schema") != "rc74y-promotion-commit/1":
        return {"committed": False, "reason": "unknown commit schema"}
    bad = []
    for rel, expected in commit.get("files", {}).items():
        p = final / rel
        if not p.is_file() or p.stat().st_size != expected["bytes"] or sha256_file(p) != expected["sha256"]:
            bad.append(rel)
    return {"committed": not bad, "bad": bad, "files": len(commit.get("files", {}))}
