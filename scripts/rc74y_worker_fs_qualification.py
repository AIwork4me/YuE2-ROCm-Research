#!/usr/bin/env python3
"""Real-filesystem qualification for the atomic worker lifecycle.

Exercises the exact production primitives on the target persistent filesystem:
flock lease exclusion across processes, quarantine-not-delete, renameat2
RENAME_NOREPLACE promotion, no-clobber failure, crash-partial recovery, and
posix fsync durability. Fails closed on unsupported kernels/filesystems.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from rc807r_atomic_quarantine import (  # noqa: E402
    rename_noreplace, slot_lease, SlotLease)
from rc74y_atomic_promote import promote as promote_slot, verify_published  # noqa: E402


def fs_type(path: Path) -> str:
    best = ("unknown", "unknown")
    for line in Path("/proc/mounts").read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount = parts[1].replace("\\040", " ")
        if str(path).startswith(mount) and len(mount) >= len(best[1]):
            best = (parts[2], mount)
    return best[0]


def fsync_roundtrip(root: Path) -> dict:
    p = root / "durability.bin"
    data = os.urandom(1 << 20)
    fd = os.open(p, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    back = p.read_bytes()
    return {"bytes": len(back), "sha_match": back == data}


def lease_holder(root: Path, slot: str, marker: Path):
    with slot_lease(root, slot):
        marker.write_text("held")
        time.sleep(3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    fs = fs_type(root)
    result = {"schema": "rc74y-worker-fs-qualification/1",
              "target": str(root), "filesystem": fs,
              "host": os.uname().nodename, "kernel": os.uname().release,
              "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    failures = []

    def check(name, fn):
        try:
            value = fn()
            result[name] = {"passed": True, "value": value}
        except Exception as exc:  # noqa: BLE001
            result[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(name)

    check("durability_fsync_roundtrip", lambda: fsync_roundtrip(root))

    # lease exclusion across independent processes on the target filesystem
    marker = root / "holder.marker"
    holder = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                               "--root", str(root), "--out", str(root / "holder.json"),
                               "--hold-slot", "lease_test"])
    time.sleep(1.0)
    try:
        try:
            with slot_lease(root, "lease_test"):
                result["cross_process_lease_exclusion"] = {"passed": False,
                                                           "error": "second lease acquired"}
                failures.append("cross_process_lease_exclusion")
        except BlockingIOError:
            result["cross_process_lease_exclusion"] = {"passed": True,
                                                       "value": "BlockingIOError while holder alive"}
    finally:
        holder.wait(timeout=30)
    check("lease_after_release", lambda: _acquire_after_release(root))

    # quarantine is rename-not-delete; promotion is atomic RENAME_NOREPLACE
    def lifecycle():
        parent = root / "lifecycle"
        parent.mkdir(exist_ok=True)
        for name in ("slot", "slot.partial"):
            p = parent / name
            if p.exists():
                p.rename(parent / f"{name}.old-{int(time.time()*1e6)}")
        with slot_lease(parent, "slot") as lease:
            stale = parent / "slot"
            stale.mkdir()
            q = lease.quarantine_existing(stale)
            assert q is not None and q.exists()
            partial = parent / "slot.partial"
            partial.mkdir()
            (partial / "payload").write_text("complete")
            promotion = promote_slot(lease)
            assert (parent / "slot" / "payload").read_text() == "complete"
            assert not (parent / "slot.partial").exists()
            published = verify_published(parent / "slot")
            assert published["committed"]
        return {"quarantine": str(q), "promoted": str(parent / "slot"),
                "promotion": promotion, "published": published}
    check("quarantine_then_atomic_promote", lifecycle)

    def no_clobber():
        parent = root / "noclobber"
        parent.mkdir(exist_ok=True)
        src, dst = parent / "src", parent / "dst"
        for p in (src, dst):
            if p.exists():
                p.rmdir() if p.is_dir() else p.unlink()
        src.mkdir(); dst.mkdir()
        try:
            rename_noreplace(src, dst)
        except OSError as exc:
            return {"errno": exc.errno, "destination_preserved": dst.is_dir() and src.is_dir()}
        raise AssertionError("rename_noreplace clobbered existing destination")
    check("rename_noreplace_refuses_existing", no_clobber)

    def symlink_refused():
        parent = root / "symlink"
        parent.mkdir(exist_ok=True)
        link = parent / "link"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(parent)
        try:
            rename_noreplace(link, parent / "other")
        except ValueError:
            return "symlink source refused"
        raise AssertionError("symlink source accepted")
    check("symlink_source_fail_closed", symlink_refused)

    # crash-partial recovery: a killed writer leaves slot.partial, the next
    # real run quarantines it and promotes a fresh verified bundle
    def crash_recovery():
        parent = root / "crash"
        parent.mkdir(exist_ok=True)
        partial = parent / "song.partial"
        if partial.exists():
            partial.rename(parent / f"old-{int(time.time())}")
        partial.mkdir()
        (partial / "torn").write_text("torn")
        with slot_lease(parent, "song") as lease:
            q = lease.quarantine_existing(partial)
            assert q is not None and q.exists()
            fresh = parent / "song.partial"
            fresh.mkdir()
            (fresh / "payload").write_text("verified")
            promotion = promote_slot(lease)
            assert (parent / "song" / "payload").read_text() == "verified"
            published = verify_published(parent / "song")
            assert published["committed"]
        return {"quarantined_torn_partial": str(q), "final": str(parent / "song"),
                "promotion": promotion, "published": published}
    check("crash_partial_quarantine_recovery", crash_recovery)

    result["failed_checks"] = failures
    result["passed"] = not failures
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


def _acquire_after_release(root):
    with slot_lease(root, "lease_test"):
        return "acquired"


if __name__ == "__main__":
    if "--hold-slot" in sys.argv:
        i = sys.argv.index("--hold-slot")
        slot = sys.argv[i + 1]
        root = Path(sys.argv[sys.argv.index("--root") + 1]).resolve()
        lease_holder(root, slot, root / "held.marker")
        raise SystemExit(0)
    raise SystemExit(main())
