"""Validate a raw song independently from the baseline runner."""

from copy import deepcopy
import wave

import pytest

from scripts.yr_perf_1_4.audit_song import audit, file_sha256


@pytest.fixture
def observation(tmp_path):
    wav = tmp_path / "song.wav"
    with wave.open(str(wav), "wb") as output:
        output.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x01\0\x02\0" * 3776)
    log = tmp_path / "engine.log"
    log.write_text(
        "  Device 0: AMD Radeon(TM) 8060S Graphics, gfx1151 (0x1151), VMM: no, Wave Size: 32, VRAM: 80065 MiB\n"
        "[Load] LM backend: ROCm0\n[Load] KV backend: ROCm0\n"
        "[Load] NAR backend: ROCm0\n[Load] VAE backend: ROCm0\n"
        "[AR] Score song 0: end token at step 3\n[AR] Score song 0: 3 tokens\n"
        "[AR] Semantic song 0: end token at step 2\n[AR] Semantic song 0: 2 tokens\n"
        "[NAR] Song 0: 2 frames (0.1 s), prefix 4, 1 chunk of 9, 1 variation\n"
        + "".join(f"[NAR] Step {i}/32, 20 ms\n" for i in range(1, 33))
        + "[NAR] Solved: T_lat=2, 1 variations, 32 steps (midpoint, 64 evaluations), 640 ms (20.0 ms/step)\n"
        + "[VAE] Tiled decode done: 1 tiles -> T_audio=3776 (0.08s @ 48kHz), 200 ms\n"
        + "[Pipeline] Done: 1 tracks, 0.1 s of audio in 1.8 s (0.0x realtime)\n"
    )
    tokens = tmp_path / "tokens.csv"
    tokens.write_text("10,20\n")
    receipt = {
        "run_id": tmp_path.name, "attempt_id": tmp_path.name, "roster_slot_id": "A1-en",
        "status": "OUTPUT_OBSERVED", "experiment_id": "AD_HOC", "source_commit": "engine-commit", "return_code": 0,
        "binary_hash": "exe-hash", "model_hash": "model-hash", "vae_hash": "vae-hash",
        "input_hash": "request-hash", "audio_sha256": file_sha256(wav),
        "audio_frames": 3776, "audio_seconds": 3776 / 48000, "rtf": 96000 / 3776,
        "client_generation_seconds": 2.0, "thermals": "fresh_process",
        "pipeline": {"Score": {"tokens": 3, "natural_eos": True, "truncated": False,
                               "attempts": 1, "per_attempt_tokens": [3]},
                     "Semantic": {"tokens": 2, "natural_eos": True, "truncated": False,
                                  "attempts": 1, "per_attempt_tokens": [2]},
                     "nar_step_callbacks": [[[i, 32, 20] for i in range(1, 33)]],
                     "executed_32_steps_each_chunk": True,
                     "backends_logged": [[stage, "ROCm0"] for stage in ("KV", "LM", "NAR", "VAE")],
                     "device_enumeration_gfx1151": True},
    }
    expected = {"source_commit": "engine-commit", "binary_hash": "exe-hash",
                "model_hash": "model-hash", "vae_hash": "vae-hash", "input_hash": "request-hash",
                "abc_tokens": 3, "semantic_tokens": 2,
                "slot": "A1-en", "timing": "T-COLD"}
    return tmp_path, receipt, expected


def test_recomputes_duration_rtf_and_workload(observation):
    path, receipt, expected = observation
    actual = audit(path, receipt, expected)
    assert actual["rtf"] == pytest.approx(25.423728813559322)
    assert actual["audio_frames"] == 3776
    assert actual["nar_steps_observed"] == 32
    assert actual["velocity_evaluations_accepted"] == 64
    assert actual["status"] == "BASELINE_OBSERVED"


@pytest.mark.parametrize(("field", "value"), [
    ("audio_seconds", 1.1), ("audio_frames", 3775), ("audio_sha256", "historical-wav"),
    ("rtf", 0.3), ("source_commit", "other-commit"), ("binary_hash", "other-arm"),
    ("roster_slot_id", "C-Q8-en"), ("thermals", "warm_process"),
    ("experiment_id", "WP05-graph-off"),
    ("client_generation_seconds", float("nan")), ("velocity_evaluations_observed", 64),
])
def test_rejects_changed_receipt_fields(observation, field, value):
    path, original, expected = observation
    receipt = deepcopy(original)
    receipt[field] = value
    with pytest.raises(ValueError):
        audit(path, receipt, expected)


@pytest.mark.parametrize(("old", "new"), [
    ("[NAR] Step 16/32, 20 ms\n", ""), ("64 evaluations", "63 evaluations"),
    ("Step 16/32, 20 ms", "Step 16/32, 99999 ms"), ("gfx1151", "gfx1100"),
    ("gfx1151", "gfx1100\ngfx1151"),
    ("[Load] VAE backend: ROCm0", "[Load] VAE backend: ROCm0-fallback"),
    ("[Load] VAE backend: ROCm0", "[Load] VAE backend: CPU"),
    ("[AR] Semantic song 0: 2 tokens", "[AR] Semantic song 0: 1 tokens"),
    ("[AR] Score song 0: end token at step 3\n", ""),
    ("T_audio=3776", "T_audio=3775"),
])
def test_rejects_mutated_raw_log(observation, old, new):
    path, receipt, expected = observation
    log = path / "engine.log"
    log.write_text(log.read_text().replace(old, new))
    with pytest.raises(ValueError):
        audit(path, receipt, expected)


def test_rejects_shortened_wav_payload(observation):
    path, receipt, expected = observation
    wav = path / "song.wav"
    wav.write_bytes(wav.read_bytes()[:-4])
    receipt["audio_sha256"] = file_sha256(wav)
    with pytest.raises(ValueError, match="PCM payload"):
        audit(path, receipt, expected)





def test_rejects_impossible_process_time_even_when_rtf_agrees(observation):
    path, receipt, expected = observation
    receipt["client_generation_seconds"] = 1.2
    receipt["rtf"] = 57600 / 3776
    with pytest.raises(ValueError, match="phase"):
        audit(path, receipt, expected)


def test_rejects_explicit_cpu_backend_claim(observation):
    path, receipt, expected = observation
    receipt["pipeline"]["backends_logged"] = [["LM", "CPU"]]
    with pytest.raises(ValueError, match="backend"):
        audit(path, receipt, expected)
