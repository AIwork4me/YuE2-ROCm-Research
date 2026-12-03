"""RC806 A01: behavioral safety-contract tests for the GEN_WORKER quarantine
implementation (executed, not string-matched).

RC805 extracted the inline PR#10 quarantine branches into a
``quarantine_existing()`` helper inside GEN_WORKER. The legacy tests asserted
the OLD inline source structure (exactly one ``is_symlink`` If-node, literal
``.partial.quarantine-`` and ``shutil.move`` substrings). Those structural
assertions broke while the runtime contract stayed equivalent-or-stricter.

These tests prove the ORIGINAL safety semantics against the ACTUAL current
worker code, by extracting ``quarantine_existing`` from GEN_WORKER via AST and
executing it against real filesystem fixtures (safe synthetic data only):

  1. non-empty partial dir protection (evidence preserved, never deleted)
  2. symlink rejection (real dir symlink, dangling, outside-workspace)
  3. quarantine-name uniqueness under repeated rapid retries
  4. TOCTOU refusal when the quarantine destination already exists
  5. no-op on a missing path
  6. no rmtree / no shutil.move in the worker source (atomic rename only)
  7. runtime-composed names match the verifier glob ``*.partial.quarantine-*``
  8. original content hash preserved across quarantine

They are never evidence about official WildSongBench results.
"""
from __future__ import annotations

import ast
import hashlib
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_wsb_torch as A  # noqa: E402


def load_worker_quarantine():
    """Extract and exec the real ``quarantine_existing`` from GEN_WORKER.

    AST extraction keeps the PR#8 source-port spirit (no import of GPU-only
    modules) while testing the actual shipped implementation.
    """
    parsed = ast.parse(A.GEN_WORKER)
    funcs = [n for n in parsed.body
             if isinstance(n, ast.FunctionDef) and n.name == "quarantine_existing"]
    assert len(funcs) == 1, "GEN_WORKER must define quarantine_existing exactly once"
    module = ast.Module(body=funcs, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {"uuid": uuid, "Path": Path}
    exec(compile(module, "<worker-quarantine-existing>", "exec"), ns)
    return ns["quarantine_existing"]


def make_partial(songs: Path, ident: str, payload: bytes = b"\x00\x01\x02\xf0"):
    p = songs / f"{ident}.partial"
    p.mkdir(parents=True)
    (p / "evidence.bin").write_bytes(payload)
    return p


class TestQuarantineSafetySemantics:
    def test_nonempty_partial_dir_is_moved_not_deleted(self, tmp_path):
        quarantine = load_worker_quarantine()
        payload = b"\x00\x01\x02\xf0" * 1024
        p = make_partial(tmp_path, "wsb_000_r0_s1", payload)
        target = quarantine(p)
        assert target is not None and target.is_dir()
        assert not p.exists(), "stale partial must be moved away"
        assert (target / "evidence.bin").read_bytes() == payload
        # content hash preserved
        h = hashlib.sha256((target / "evidence.bin").read_bytes()).hexdigest()
        assert h == hashlib.sha256(payload).hexdigest()

    def test_partial_quarantine_name_matches_verifier_glob(self, tmp_path):
        """The runtime-composed name must keep matching the
        ``*.partial.quarantine-*`` glob verify_wsb_artifacts.py relies on."""
        quarantine = load_worker_quarantine()
        p = make_partial(tmp_path, "wsb_000_r0_s1")
        target = quarantine(p)
        assert target.name.startswith("wsb_000_r0_s1.partial.quarantine-")
        assert list(tmp_path.glob("*.partial.quarantine-*")) == [target]

    def test_symlinked_partial_refused(self, tmp_path):
        quarantine = load_worker_quarantine()
        real = tmp_path / "real"; real.mkdir()
        link = tmp_path / "wsb_000_r0_s1.partial"
        link.symlink_to(real, target_is_directory=True)
        with pytest.raises(RuntimeError, match="Refusing symlink"):
            quarantine(link)
        assert link.is_symlink() and real.exists(), "no move-through happened"

    def test_dangling_symlink_refused(self, tmp_path):
        quarantine = load_worker_quarantine()
        link = tmp_path / "wsb_000_r0_s1.partial"
        link.symlink_to(tmp_path / "does-not-exist")
        with pytest.raises(RuntimeError, match="Refusing symlink"):
            quarantine(link)

    def test_symlink_outside_workspace_refused(self, tmp_path):
        """A partial that aliases another area must never be renamed through."""
        quarantine = load_worker_quarantine()
        outside = tmp_path / "elsewhere"; outside.mkdir()
        (outside / "secret.bin").write_bytes(b"x")
        link = tmp_path / "wsb_000_r0_s1.partial"
        link.symlink_to(outside, target_is_directory=True)
        with pytest.raises(RuntimeError, match="Refusing symlink"):
            quarantine(link)
        assert (outside / "secret.bin").read_bytes() == b"x"

    def test_quarantine_destination_collision_refused(self, tmp_path):
        """TOCTOU hardening: an already-occupied destination name must be
        refused loudly (never overwrite existing quarantine evidence)."""
        p = make_partial(tmp_path, "wsb_000_r0_s1", b"first-attempt")
        fixed = uuid.uuid4()

        class FakeUUID:  # force deterministic collision
            hex = fixed.hex

        import types
        fake = types.SimpleNamespace(uuid4=lambda: FakeUUID())
        # re-exec with patched uuid to make target deterministic
        parsed = ast.parse(A.GEN_WORKER)
        f = [n for n in parsed.body
             if isinstance(n, ast.FunctionDef) and n.name == "quarantine_existing"][0]
        module = ast.Module(body=[f], type_ignores=[])
        ast.fix_missing_locations(module)
        ns = {"uuid": fake, "Path": Path}
        exec(compile(module, "<q>", "exec"), ns)
        collide = ns["quarantine_existing"]
        occupied = tmp_path / f"wsb_000_r0_s1.partial.quarantine-{fixed.hex}"
        occupied.mkdir()
        (occupied / "prior-evidence.bin").write_bytes(b"prior")
        with pytest.raises(RuntimeError, match="Quarantine destination already exists"):
            collide(p)
        assert (occupied / "prior-evidence.bin").read_bytes() == b"prior"
        assert (p / "evidence.bin").exists(), "source evidence untouched on refusal"

    def test_missing_path_is_a_noop(self, tmp_path):
        quarantine = load_worker_quarantine()
        assert quarantine(tmp_path / "never-existed.partial") is None

    def test_repeated_rapid_retries_produce_unique_quarantines(self, tmp_path):
        quarantine = load_worker_quarantine()
        names = []
        for i in range(8):
            p = make_partial(tmp_path, "wsb_000_r0_s1", f"attempt{i}".encode())
            t = quarantine(p)
            names.append(t.name)
        assert len(set(names)) == 8, "uuid names must be collision-free"
        assert all((tmp_path / n).is_dir() for n in names)
        # every attempt's evidence still on disk — nothing was deleted
        payloads = sorted(
            (tmp_path / n / "evidence.bin").read_text()
            for n in names)
        assert payloads == sorted(f"attempt{i}" for i in range(8))

    def test_worker_source_uses_atomic_rename_only(self):
        """No rmtree, no shutil.move: quarantine must be an atomic rename
        (same songs/ directory) — no cross-filesystem surprises, no delete."""
        assert "rmtree" not in A.GEN_WORKER
        assert "shutil.move" not in A.GEN_WORKER
        assert ".rename(" in A.GEN_WORKER
        assert "os.replace(" in A.GEN_WORKER  # atomic promotion kept

    def test_worker_main_calls_quarantine_for_both_paths(self):
        """The helper must actually be wired into main() for tmp AND out."""
        parsed = ast.parse(A.GEN_WORKER)
        main = next(n for n in parsed.body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = [ast.unparse(n) for n in ast.walk(main)
                 if isinstance(n, ast.Call)
                 and getattr(n.func, "id", "") == "quarantine_existing"]
        assert "quarantine_existing(tmp)" in calls
        assert "quarantine_existing(out)" in calls
        # symlink refusal stays explicit for both worker paths before any move
        guard = next(n for n in ast.walk(main)
                     if isinstance(n, ast.If)
                     and "is_symlink" in ast.unparse(n.test))
        assert "Refusing symlink output paths" in ast.unparse(guard.body[0])

    def test_concurrent_second_worker_preserves_first_worker_evidence(self, tmp_path):
        """Two workers racing the same candidate: the loser's in-progress
        partial is quarantined (last-writer-wins, same as the PR#10 branch) —
        but NEVER deleted, and mkdir(exist_ok=False) still holds the slot."""
        quarantine = load_worker_quarantine()
        w1 = make_partial(tmp_path, "wsb_000_r0_s1", b"worker1-partial")
        # worker2 arrives and quarantines worker1's fresh partial
        w2_target = quarantine(w1)
        assert (w2_target / "evidence.bin").read_bytes() == b"worker1-partial"
        # worker2 recreates the slot; the exist_ok=False mkdir contract holds
        w2 = tmp_path / "wsb_000_r0_s1.partial"
        w2.mkdir(parents=True, exist_ok=False)
        with pytest.raises(FileExistsError):
            w2.mkdir(parents=True, exist_ok=False)
