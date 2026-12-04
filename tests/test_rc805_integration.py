"""RC805 CPU controls; no GPU work or publication authority."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reference_cli as cli
import run_wsb_torch as worker


def args(tmp_path, profile=None, dry=True):
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("synthetic test")
    return SimpleNamespace(workspace=str(tmp_path / "ws"), profile=profile,
                           dry_run=dry, lyrics=str(lyrics), style="test",
                           seed=1, out_dir=str(tmp_path / "out"), song_id="s")


def test_profile_routes_are_distinct(tmp_path):
    a = args(tmp_path, "reference")
    _, v0, _, e0 = cli.runtime_profile(a)
    a.profile = "performance-rc7"
    _, v1, _, e1 = cli.runtime_profile(a)
    assert v0.name == "generation" and v1.name == "generation-rc7"
    assert e0["YUE2_VENV"] != e1["YUE2_VENV"]
    assert e0["YUE2_SERVE_SCRIPT"].endswith("serve_yue2_rc5.sh")
    assert e1["YUE2_SERVE_SCRIPT"].endswith("serve_yue2_gfx1100.sh")
    assert e1["MIOPEN_FIND_MODE"] == "2" and e1["SGLANG_YUE2_JIT_GEMV"] == "1"


def test_ambiguous_install_refused(tmp_path):
    a = args(tmp_path)
    p = Path(a.workspace) / "logs/rc71_runtime_identity.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    assert cli.cmd_generate(a) == cli.EXIT_REJECT
    assert not Path(a.out_dir).exists()


def test_performance_missing_environment_refused(tmp_path):
    a = args(tmp_path, "performance-rc7", False)
    assert cli.cmd_generate(a) == cli.EXIT_REJECT
    assert not Path(a.out_dir).exists()


def test_performance_campaign_never_falls_back(tmp_path):
    a = args(tmp_path, "performance-rc7")
    assert cli.cmd_benchmark(a) == cli.EXIT_REJECT
    assert cli.cmd_resume(a) == cli.EXIT_REJECT


def test_generation_dry_run_selected_server(tmp_path, monkeypatch):
    a = args(tmp_path, "performance-rc7")
    calls = []
    monkeypatch.setattr(cli, "sh", lambda cmd, dry, **kw: calls.append((cmd, dry, kw)) or 0)
    assert cli.cmd_generate(a) == cli.EXIT_OK
    assert calls[0][2]["env"]["YUE2_VENV"].endswith("generation-rc7")
    assert not Path(a.out_dir).exists()


def quarantine():
    ns = {"__name__": "worker_unit_test"}
    exec(worker.GEN_WORKER, ns)
    return ns["quarantine_existing"]


def test_partial_worker_bundle_preserved(tmp_path):
    p = tmp_path / "song.partial"
    p.mkdir()
    (p / "receipt.bin").write_bytes(b"evidence")
    q = quarantine()(p)
    assert not p.exists() and (q / "receipt.bin").read_bytes() == b"evidence"


def test_quarantine_unique(tmp_path):
    p = tmp_path / "song"
    p.mkdir()
    q1 = quarantine()(p)
    p.mkdir()
    q2 = quarantine()(p)
    assert q1 != q2 and q1.is_dir() and q2.is_dir()


def test_quarantine_symlink(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(RuntimeError, match="symlink"):
        quarantine()(link)
    assert target.is_dir() and link.is_symlink()


def test_worker_no_recursive_delete():
    assert "rmtree(" not in worker.GEN_WORKER
    assert "quarantine_existing(tmp)" in worker.GEN_WORKER
    assert "quarantine_existing(out)" in worker.GEN_WORKER

def test_failed_install_directory_requires_explicit_profile(tmp_path):
    a = args(tmp_path)
    (Path(a.workspace) / "environments/generation-rc7").mkdir(parents=True)
    assert cli.cmd_generate(a) == cli.EXIT_REJECT
    assert not Path(a.out_dir).exists()


def test_performance_receipt_mismatch_refused(tmp_path):
    a = args(tmp_path, "performance-rc7", False)
    p = Path(a.workspace) / "environments/generation-rc7/bin/python"
    p.parent.mkdir(parents=True)
    p.write_text("test only")
    rec = Path(a.workspace) / "logs/rc71_runtime_identity.json"
    rec.parent.mkdir(parents=True)
    rec.write_text('{"profile": "reference"}')
    assert cli.cmd_generate(a) == cli.EXIT_REJECT
    assert not Path(a.out_dir).exists()
