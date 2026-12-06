#!/usr/bin/env python3
"""RC807-R.2 ER-04 — atomic GEN_WORKER lifecycle with isolated temp roots.

Every case gets a fresh tempfile root (repeatable, no shared /data path).
Covers the mandated list: normal lifecycle, real process contention, crash
recovery, symlink refusal, no-clobber, hash/verification mismatch, stale
partial, unsupported-filesystem fail-closed and negative controls.
"""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from rc807r1_gen_worker_atomic import run_slot  # noqa: E402
import rc807r_atomic_quarantine as primitive  # noqa: E402

RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append({"case": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:180] if detail else ""), flush=True)


def child(parent, slot, payload, delay=0.0, fail=False):
    code = (
        "import sys, time, json\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        f"    time.sleep({delay})\n"
        f"    (p / 'bundle.json').write_text({payload!r})\n"
        "def ver(p):\n"
        f"    if {fail!r}:\n"
        "        raise ValueError('simulated hash mismatch')\n"
        f"print(json.dumps(dict(run_slot({str(parent)!r}, {slot!r}, gen, ver))))\n"
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=120)


def main():
    root = Path(tempfile.mkdtemp(prefix="rc807r2_worker_"))
    print(f"isolated_root={root}")

    # 1. normal lifecycle
    d = root / "normal"
    d.mkdir()
    seen = {}

    def gen(p):
        seen["partial_existed"] = p.exists()
        (p / "bundle.json").write_text("OK")

    def ver(p):
        assert (p / "bundle.json").read_text() == "OK"

    out = run_slot(d, "song_ok", gen, ver)
    record("normal_lifecycle_promotes",
           out["status"] == "complete" and (d / "song_ok" / "bundle.json").read_text() == "OK"
           and seen.get("partial_existed"),
           f"status={out['status']}")

    # 2. real process contention on one slot
    d = root / "race"
    d.mkdir()
    hold = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        "    (p / 'bundle.json').write_text('A')\n"
        "    time.sleep(2.0)\n"
        f"run_slot({str(d)!r}, 'song_a', gen)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", hold])
    time.sleep(0.8)
    contender = child(d, "song_a", "B")
    holder_rc = holder.wait(timeout=60)
    record("two_process_same_slot_exclusive",
           holder_rc == 0 and contender.returncode != 0
           and (d / "song_a" / "bundle.json").read_text() == "A",
           f"holder={holder_rc} contender={contender.returncode}")

    # 3. crash recovery (SIGKILL mid-generation)
    d = root / "crash"
    d.mkdir()
    crash_code = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        "    (p / 'bundle.json').write_text('CRASHED')\n"
        "    time.sleep(30)\n"
        f"run_slot({str(d)!r}, 'song_cr', gen)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", crash_code])
    time.sleep(0.8)
    proc.kill()
    proc.wait()
    r = child(d, "song_cr", "RECOVERED")
    record("crash_recovery_quarantines_stale_partial",
           r.returncode == 0
           and (d / "song_cr" / "bundle.json").read_text() == "RECOVERED"
           and any("quarantine" in p.name for p in d.iterdir()),
           f"rc={r.returncode}")

    # 4. no-clobber: existing final preserved in quarantine
    d = root / "clobber"
    d.mkdir()
    (d / "song_c").mkdir()
    (d / "song_c" / "keep.txt").write_text("ORIGINAL")
    r = child(d, "song_c", "NEW")
    quarantines = [p for p in d.iterdir() if p.name.startswith("song_c.quarantine-")]
    record("existing_output_quarantined",
           r.returncode == 0
           and any((q / "keep.txt").read_text() == "ORIGINAL" for q in quarantines)
           and (d / "song_c" / "bundle.json").read_text() == "NEW",
           f"quarantines={[q.name for q in quarantines]}")

    # 5. dangling symlink slot refused
    d = root / "symlink"
    d.mkdir()
    os.symlink("/nonexistent/target", d / "song_s")
    r = child(d, "song_s", "S")
    record("dangling_symlink_refused", r.returncode != 0, f"rc={r.returncode}")

    # 6. verification/hash mismatch: no promotion, partial retained
    d = root / "verify"
    d.mkdir()
    r = child(d, "song_v", "V", fail=True)
    record("hash_mismatch_no_promotion",
           r.returncode != 0 and not (d / "song_v").exists()
           and (d / "song_v.partial").exists(), f"rc={r.returncode}")

    # 7. stale partial quarantined
    d = root / "stale"
    d.mkdir()
    (d / "song_p.partial").mkdir()
    (d / "song_p.partial" / "junk.bin").write_text("junk")
    r = child(d, "song_p", "FRESH")
    record("stale_partial_quarantined",
           r.returncode == 0
           and (d / "song_p" / "bundle.json").read_text() == "FRESH"
           and any(p.name.startswith("song_p.partial.quarantine-") for p in d.iterdir()))

    # 8. unsupported filesystem: renameat2 fails closed, no clobber
    d = root / "unsupported_fs"
    d.mkdir()
    import rc74y_atomic_promote as promote_mod
    real = promote_mod.rename_noreplace

    def unsupported(source, destination):
        raise OSError(errno.EOPNOTSUPP, "simulated filesystem without RENAME_NOREPLACE")

    promote_mod.rename_noreplace = unsupported
    try:
        out = run_slot(d, "song_u", lambda p: (p / "bundle.json").write_text("U"))
        committed = promote_mod.verify_published(d / "song_u")
        record("no_renameat2_capability_two_phase_commit",
               out["promotion"]["primitive"] == "TWO_PHASE_COMMIT_NFS"
               and committed["committed"] and (d / "song_u" / "bundle.json").read_text() == "U",
               "receipted two-phase commit, no silent check-then-rename")
    finally:
        promote_mod.rename_noreplace = real

    # 8b. a failure inside publication must fail closed (no final bundle)
    d = root / "promotion_failure"
    d.mkdir()
    real_two = promote_mod._two_phase

    def broken_two(partial, final, slot):
        raise OSError(errno.EIO, "simulated publication failure")

    promote_mod._two_phase = broken_two
    promote_mod.rename_noreplace = unsupported
    try:
        try:
            run_slot(d, "song_f", lambda p: (p / "bundle.json").write_text("F"))
            failed_closed = False
        except OSError as exc:
            failed_closed = exc.errno == errno.EIO
        record("publication_failure_fail_closed",
               failed_closed and not (d / "song_f").exists(),
               "no final slot on publication failure")
    finally:
        promote_mod._two_phase = real_two
        promote_mod.rename_noreplace = real

    # 9. negative controls: invalid slot names
    d = root / "invalid"
    d.mkdir()
    bad = []
    for name in ("../escape", "bad slot", ".hidden", "x.partial"):
        try:
            run_slot(d, name, lambda p: None)
            bad.append(name)
        except ValueError:
            pass
    record("invalid_slot_names_refused", not bad, f"accepted={bad}")

    # 10. lease inode persistence (never unlink/recreate the lock)
    d = root / "lease"
    d.mkdir()
    child(d, "song_l", "L1")
    inode_before = (d / ".song_l.lease").stat().st_ino
    child(d, "song_l", "L2")
    inode_after = (d / ".song_l.lease").stat().st_ino
    record("lease_inode_persists", inode_before == inode_after,
           f"{inode_before} -> {inode_after}")

    payload = {
        "schema": "rc807r2-worker-lifecycle/1",
        "platform": sys.platform,
        "isolated_root": str(root),
        "results": RESULTS,
        "all_pass": all(item["ok"] for item in RESULTS),
    }
    out_path = Path(os.environ.get(
        "RC807R2_TEST_OUT", root / "WORKER_LIFECYCLE_RESULTS.json"))
    out_path.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"results={out_path}")
    ok = payload["all_pass"]
    print("ALL_PASS" if ok else "SOME_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
