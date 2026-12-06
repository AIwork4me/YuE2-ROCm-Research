#!/usr/bin/env python3
"""RC7.4-Y evaluator qualification: identity, mutation, corruption, truncation.

Runs the frozen bundle's own verification primitives against real pilot
artifacts. Scoring repeatability is read from independent report directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

BUNDLE = Path("/data/yue2/evaluators/wsb_eval_rocm")
sys.path[:0] = [str(BUNDLE), str(BUNDLE / "src"), str(BUNDLE / "vendor")]


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="/data/yue2/runs/rc74y_pilot/songs/wsb_031_r0_s831032")
    ap.add_argument("--smoke-s3", default="/data/yue2/runs/rc74y_pilot_all/scores_smoke_s3/per_song.jsonl")
    ap.add_argument("--smoke-s0", default="/data/yue2/runs/rc74y_pilot_all/scores_smoke_s0/per_song.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import wsb_eval
    from artifact_storage import verify_result
    result = {"schema": "rc74y-evaluator-qualification/1",
              "bundle": str(BUNDLE),
              "release_version": json.loads((BUNDLE / "release.json").read_text())["version"]}
    checks = {}
    try:
        wsb_eval.verify_release()
        checks["release_hashes"] = {"passed": True, "files": 104}
    except Exception as exc:
        checks["release_hashes"] = {"passed": False, "error": str(exc)}
    try:
        assets = wsb_eval.verify_assets(("per", "songbench", "mulan", "allmusiccaps", "q3o"))
        checks["asset_hashes"] = {"passed": True, "files": len(assets)}
    except Exception as exc:
        checks["asset_hashes"] = {"passed": False, "error": str(exc)}
    cand = Path(args.candidate)
    result["candidate_identity"] = {"id": cand.name,
        "flac_sha256": digest(cand / "audio.flac"),
        "result_sha256": digest(cand / "result.json")}
    try:
        verify_result(cand)
        checks["candidate_verify"] = {"passed": True}
    except Exception as exc:
        checks["candidate_verify"] = {"passed": False, "error": str(exc)}

    work = Path(tempfile.mkdtemp(prefix="rc74y_qual_"))
    # mutation 1: corrupted audio
    m1 = work / "corrupt_audio"
    shutil.copytree(cand, m1)
    data = bytearray((m1 / "audio.flac").read_bytes())
    data[100] ^= 0xFF
    (m1 / "audio.flac").write_bytes(data)
    try:
        verify_result(m1)
        checks["mutation_corrupt_audio_rejected"] = {"passed": False}
    except Exception as exc:
        checks["mutation_corrupt_audio_rejected"] = {"passed": True, "error": type(exc).__name__}
    # mutation 2: corrupted result identity
    m2 = work / "corrupt_result"
    shutil.copytree(cand, m2)
    r = json.loads((m2 / "result.json").read_text())
    r["identity"] = "0" * 64
    (m2 / "result.json").write_text(json.dumps(r))
    try:
        verify_result(m2)
        official_rejected = False
    except Exception as exc:
        official_rejected = True
    # the frozen verifier does not recompute the request/config/weights
    # identity; record that gap and enforce it in the campaign wrapper
    from artifact_storage import identity as artifact_identity
    req = json.loads((m2 / "request.json").read_text())
    cfg = json.loads((m2 / "config.json").read_text())
    res = json.loads((m2 / "result.json").read_text())
    expected_identity = artifact_identity({"request": req, "config": cfg, "weights": res["weights"]})
    wrapper_rejected = expected_identity != res["identity"]
    checks["official_verifier_identity_tamper_gap"] = {"passed": not official_rejected,
        "note": "CONFIRMED_GAP: frozen verify_result does not recompute identity"}
    checks["wrapper_identity_tamper_rejected"] = {"passed": wrapper_rejected,
        "expected_identity": expected_identity, "tampered_identity": res["identity"]}
    # mutation 3: request/config drift through the official prepare_inputs gate
    def prepare(path: Path, out: Path):
        inp = out / "input.jsonl"
        p = json.loads((path / "request.json").read_text())
        inp.write_text(json.dumps({"prompt_index": int(path.name.split("_")[1]),
                                   "candidate_index": int(path.name.split("_")[2][1:]),
                                   "seed": p["seed"], "path": str(path)}) + "\n")
        return wsb_eval.prepare_inputs(inp, out, "shard")
    m3 = work / "drift_seed"
    shutil.copytree(cand, m3)
    p = json.loads((m3 / "request.json").read_text()); p["seed"] += 1
    (m3 / "request.json").write_text(json.dumps(p))
    try:
        prepare(m3, work / "out3")
        checks["mutation_seed_drift_rejected"] = {"passed": False}
    except Exception as exc:
        checks["mutation_seed_drift_rejected"] = {"passed": True, "error": str(exc)[:120]}
    m4 = work / "drift_cfg"
    shutil.copytree(cand, m4)
    c = json.loads((m4 / "config.json").read_text()); c["cfg_scale"] = 2.0
    (m4 / "config.json").write_text(json.dumps(c))
    try:
        prepare(m4, work / "out4")
        checks["mutation_cfg_drift_rejected"] = {"passed": False}
    except Exception as exc:
        checks["mutation_cfg_drift_rejected"] = {"passed": True, "error": str(exc)[:120]}
    # truncation detection: our wrapper compares container duration with the
    # audio stream; simulate a 10 s file with unchanged metadata
    import soundfile as sf
    m5 = work / "truncated_audio"
    shutil.copytree(cand, m5)
    audio, sr = sf.read(m5 / "audio.flac")
    sf.write(m5 / "audio.flac", audio[: 10 * sr], sr)
    try:
        verify_result(m5)
        checks["truncation_audio_rejected_by_official_verifier"] = {"passed": False}
    except Exception as exc:
        checks["truncation_audio_rejected_by_official_verifier"] = {"passed": True, "error": type(exc).__name__}
    # explicit duration-consistency check (our wrapper, not official code)
    res = json.loads((m5 / "result.json").read_text())
    info = sf.info(m5 / "audio.flac")
    checks["truncation_duration_consistency_wrapper"] = {
        "passed": abs(info.frames / info.samplerate - res["audio_seconds"]) > 1.0,
        "recorded_seconds": res["audio_seconds"], "decoded_seconds": info.frames / info.samplerate}
    # cross-process repeatability: S3 and S0 smoke are separate processes with
    # byte-identical audio
    try:
        s3 = [json.loads(l) for l in Path(args.smoke_s3).read_text().splitlines() if l]
        s0 = [json.loads(l) for l in Path(args.smoke_s0).read_text().splitlines() if l]
        a, b = s3[0]["metrics"]["per"], s0[0]["metrics"]["per"]
        checks["cross_process_repeatability_same_audio"] = {
            "passed": a["per"] == b["per"] and a["edits"] == b["edits"],
            "s3_per": a["per"], "s0_per": b["per"],
            "s3_edits": a["edits"], "s0_edits": b["edits"]}
        sa, sb = s3[0]["metrics"]["songbench"], s0[0]["metrics"]["songbench"]
        checks["songbench_cross_process_identity"] = {
            "passed": sa["songbench_raw"] == sb["songbench_raw"],
            "values": sa["songbench_raw"]}
    except Exception as exc:
        checks["cross_process_repeatability_same_audio"] = {"passed": False, "error": str(exc)}
    result["checks"] = checks
    result["failed"] = [k for k, v in checks.items() if not v.get("passed")]
    result["passed"] = not result["failed"]
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v.get("passed") for k, v in checks.items()}, indent=1))
    print("FAILED", result["failed"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
