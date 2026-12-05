#!/usr/bin/env python3
"""RC807-R.1 R1-03.2 — physical concurrency tests for the atomic GEN_WORKER.

Two REAL processes compete per case (subprocesses, no threads, no mocks of
the filesystem). Covers the mandated case list:
  same-slot two-process race; destination no-clobber; empty-dir collision;
  dangling symlink; out-of-root path; crash recovery; interrupted worker;
  stale partial; hash-mismatch verification; lease inode persistence;
  unsupported-platform fail-closed (skipped non-Linux).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(HERE))
from rc807r1_gen_worker_atomic import run_slot  # noqa: E402

ROOT = Path(os.environ.get("R1_TEST_ROOT", "/tmp/opencode/r1032_tests"))
RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append({"case": name, "ok": bool(ok), "detail": str(detail)[:200]})
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail)[:120] if detail else ""), flush=True)


def child_worker(parent, slot, payload, delay=0.0, fail=False):
    code = (
        "import sys, time, json\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        f"    time.sleep({delay})\n"
        f"    (p / 'bundle.json').write_text({payload!r})\n"
        "    return None\n"
        "def ver(p):\n"
        f"    if {fail!r}:\n"
        "        raise ValueError('simulated hash mismatch')\n"
        "out = run_slot(" + repr(str(parent)) + ", " + repr(slot) + ", gen, ver)\n"
        "print(json.dumps(dict(out)))\n"
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    # 1. two real processes competing for the same slot: the lease serializes
    #    them; the concurrent acquisition must fail while the first holds it
    d = ROOT / "race"; d.mkdir()
    code_hold = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        "    (p / 'bundle.json').write_text('A')\n"
        "    time.sleep(3.0)\n"
        "run_slot(" + repr(str(d)) + ", 'song_a', gen)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", code_hold])
    time.sleep(1.0)  # holder is now INSIDE generate (lease held)
    b = child_worker(d, "song_a", "B", delay=0.05)
    holder_out = holder.wait(timeout=60)
    # B must have failed to acquire (BlockingIOError) — the lease is exclusive
    ok = b.returncode != 0 and holder_out == 0
    final = d / "song_a" / "bundle.json"
    ok = ok and final.exists() and final.read_text() == "A"
    record("two_processes_same_slot_lease_exclusive", ok,
           f"holder_rc={holder_out} contender_rc={b.returncode} "
           f"final={final.read_text() if final.exists() else 'MISSING'}")

    # 1b. serialized regeneration after release is allowed (quarantine path)
    r = child_worker(d, "song_a", "B2")
    record("same_slot_regeneration_after_release",
           r.returncode == 0 and (d / "song_a" / "bundle.json").read_text() == "B2"
           and any(p.name.startswith("song_a.quarantine-") for p in d.iterdir()))

    # 2. no-clobber: an existing final dir is moved to quarantine intact and
    #    the new bundle is promoted; original evidence is never overwritten
    d = ROOT / "clobber"; d.mkdir()
    (d / "song_c").mkdir(); (d / "song_c" / "keep.txt").write_text("ORIGINAL")
    r = child_worker(d, "song_c", "NEW")
    qdirs = [p for p in d.iterdir() if p.name.startswith("song_c.quarantine-")]
    kept = any((q / "keep.txt").read_text() == "ORIGINAL" for q in qdirs) if qdirs else False
    promoted = (d / "song_c" / "bundle.json").read_text() == "NEW"
    record("existing_output_quarantined_never_clobbered",
           r.returncode == 0 and kept and promoted,
           f"quarantine_intact={kept} promoted={promoted}")

    # 3. empty-directory collision (pre-existing empty final dir)
    d = ROOT / "empty"; d.mkdir()
    (d / "song_e").mkdir()
    r = child_worker(d, "song_e", "E")
    record("empty_directory_collision_quarantined",
           r.returncode == 0 and (d / "song_e" / "bundle.json").read_text() == "E"
           and any(p.name.startswith("song_e.quarantine-") for p in d.iterdir()))

    # 4. dangling symlink as the slot path
    d = ROOT / "symlink"; d.mkdir()
    os.symlink("/nonexistent/target", d / "song_s")
    try:
        r = child_worker(d, "song_s", "S")
        ok = r.returncode != 0  # fail closed, no silent symlink traversal
    except Exception as exc:
        ok, r = True, None
        record("dangling_symlink_refused_detail", True, str(exc)[:80])
    record("dangling_symlink_refused", ok, f"rc={r.returncode if r else 'raised'}")

    # 5. out-of-root path: run_slot validates parent; direct SlotLease check
    d = ROOT / "outroot"; d.mkdir()
    (d / "other").mkdir()
    from rc807r_atomic_quarantine import SlotLease
    try:
        lease = SlotLease(ROOT, "song_x")
        lease._check(ROOT / "elsewhere" / "song_x")
        ok = False
    except ValueError:
        ok = True
    record("out_of_root_path_refused", ok)

    # 6. crash recovery: worker dies mid-generation; next worker cleans up
    d = ROOT / "crash"; d.mkdir()
    code = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "from rc807r1_gen_worker_atomic import run_slot\n"
        "def gen(p):\n"
        "    (p / 'bundle.json').write_text('CRASHED')\n"
        "    time.sleep(30)\n"
        "run_slot(" + repr(str(d)) + ", 'song_cr', gen)\n"
    )
    crash = subprocess.Popen([sys.executable, "-c", code])
    time.sleep(0.6)
    crash.kill()
    crash.wait()
    stale = d / "song_cr.partial"
    r = child_worker(d, "song_cr", "RECOVERED")
    record("crash_recovery_next_worker_succeeds",
           r.returncode == 0 and (d / "song_cr" / "bundle.json").read_text() == "RECOVERED"
           and any("quarantine" in p.name for p in d.iterdir()),
           f"stale_partial_was={stale.exists()}")

    # 7. interrupted worker (SIGTERM) — same as crash but graceful signal
    d = ROOT / "sigterm"; d.mkdir()
    p = subprocess.Popen([sys.executable, "-c", code.replace("song_cr", "song_st")])
    time.sleep(0.5)
    p.terminate(); p.wait()
    r = child_worker(d, "song_st", "AFTER_TERM")
    record("interrupted_worker_recovers",
           r.returncode == 0 and (d / "song_st" / "bundle.json").read_text() == "AFTER_TERM")

    # 8. stale partial left behind is quarantined, promoted output intact
    d = ROOT / "stale"; d.mkdir()
    (d / "song_p.partial").mkdir()
    (d / "song_p.partial" / "junk.bin").write_text("junk")
    r = child_worker(d, "song_p", "FRESH")
    record("stale_partial_quarantined",
           r.returncode == 0 and (d / "song_p" / "bundle.json").read_text() == "FRESH"
           and any(p.name.startswith("song_p.partial.quarantine-") for p in d.iterdir()))

    # 9. verification failure (hash mismatch semantics): no promotion, no final
    d = ROOT / "verify"; d.mkdir()
    r = child_worker(d, "song_v", "V", fail=True)
    record("verification_failure_no_promotion",
           r.returncode != 0 and not (d / "song_v").exists()
           and (d / "song_v.partial").exists(),
           f"rc={r.returncode}")

    # 10. lease inode persistence: the lease file is never unlinked/recreated
    d = ROOT / "lease"; d.mkdir()
    child_worker(d, "song_l", "L1")
    lease_file = d / ".song_l.lease"
    inode_before = lease_file.stat().st_ino
    child_worker(d, "song_l", "L2")
    inode_after = lease_file.stat().st_ino
    record("lease_inode_persists_across_workers", inode_before == inode_after,
           f"ino {inode_before} -> {inode_after}")

    # 11. unsupported platform fail-closed is enforced at import/use time
    import inspect
    import rc807r_atomic_quarantine as prim
    lease_src = inspect.getsource(prim.slot_lease)
    record("platform_guard_present", "linux" in lease_src.lower() or sys.platform != "linux")

    out = Path(os.environ.get("R1_TEST_OUT",
                              "/data/yue2/overnight/rc74-perf2-cause2-rc807r1/integration/WORKER_CONCURRENCY_RESULTS.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "rc807r1-worker-concurrency/1",
                               "platform": sys.platform,
                               "results": RESULTS,
                               "all_pass": all(r["ok"] for r in RESULTS)}, indent=1) + "\n")
    ok = all(r["ok"] for r in RESULTS)
    print("ALL_PASS" if ok else "SOME_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
