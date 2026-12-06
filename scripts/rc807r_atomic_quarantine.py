#!/usr/bin/env python3
"""Linux research-worker safety primitive. Not yet wired into RC806 GEN_WORKER.

Contract: trusted parent directory, all workers for the same slot hold the
same advisory lease for their entire lifetime. Non-cooperating modifications
of the parent directory are outside this contract. Unsupported kernels or
filesystems fail closed; never emulate no-clobber with check-then-rename.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import re
import stat
import errno
import sys
import uuid
from pathlib import Path


def rename_noreplace(source, destination, quarantine_fallback=False):
    """RENAME_NOREPLACE where the kernel/filesystem supports it.

    quarantine_fallback is only for unique, UUID-suffixed quarantine names on
    filesystems (notably Linux NFSv4) that return EINVAL for renameat2 flags.
    It is NEVER used for slot promotion; promotion on such filesystems goes
    through the receipted two-phase commit in rc74y_atomic_promote.
    """
    source, destination = Path(source), Path(destination)
    if sys.platform != "linux":
        raise NotImplementedError("atomic Linux no-clobber primitive required")
    if source.parent.resolve() != destination.parent.resolve():
        raise ValueError("same-parent rename required")
    if source.is_symlink():
        raise ValueError("source symlink refused")
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameat2
    except AttributeError as exc:
        if not quarantine_fallback:
            raise NotImplementedError("renameat2 unavailable") from exc
        rename = None
    if rename is not None:
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        # Use a directory descriptor so both names address the same parent.
        fd = os.open(source.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if rename(fd, os.fsencode(source.name), fd, os.fsencode(destination.name), 1) != 0:
                error = ctypes.get_errno()
                if quarantine_fallback and error in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                    if os.path.lexists(destination):
                        raise FileExistsError(errno.EEXIST, "quarantine destination exists", destination)
                    os.rename(source, destination)
                    return
                raise OSError(error, os.strerror(error))
        finally:
            os.close(fd)
    else:
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, "quarantine destination exists", destination)
        os.rename(source, destination)


class SlotLease:
    def __init__(self, parent, slot):
        self.parent = Path(parent)
        self.slot = slot
        self.active = True

    def _check(self, path):
        path = Path(path)
        if not self.active or path.parent.resolve() != self.parent.resolve() or path.name not in (self.slot, self.slot + ".partial"):
            raise ValueError("path outside active slot lease")
        if path.is_symlink():
            raise ValueError("source symlink refused")
        return path

    def quarantine_existing(self, path):
        path = self._check(path)
        try:
            os.lstat(path)
        except FileNotFoundError:
            return None
        dest = path.with_name(path.name + ".quarantine-" + uuid.uuid4().hex)
        rename_noreplace(path, dest, quarantine_fallback=True)
        return dest

    def promote(self):
        src = self._check(self.parent / (self.slot + ".partial"))
        dst = self._check(self.parent / self.slot)
        rename_noreplace(src, dst)


@contextlib.contextmanager
def slot_lease(parent, slot):
    if sys.platform != "linux":
        raise NotImplementedError("Linux flock required")
    import fcntl
    parent = Path(parent)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", slot) or slot.endswith(".partial"):
        raise ValueError("invalid slot")
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("trusted parent directory required")
    lock = parent / ("." + slot + ".lease")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    lease = None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("lease is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease = SlotLease(parent, slot)
        yield lease
    finally:
        if lease is not None:
            lease.active = False
        os.close(fd)
    # Never unlink the lease inode: unlink/recreate can split the lock.
