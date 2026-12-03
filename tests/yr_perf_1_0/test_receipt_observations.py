from pathlib import Path
import sys
import wave

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "yr_perf_1_0"))

from audit_observations import validate_observations


def write_wav(path, payload=b"\xf4\xff\x00\x01" * (250 * 1920 - 64)):
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        out.writeframes(payload)


def log_text(steps=32):
    return (
        "  Device 0: AMD Radeon(TM) 8060S Graphics, gfx1151 (0x1151)\n"
        "[Load] LM backend: ROCm0\n[Load] NAR backend: ROCm0\n[Load] VAE backend: ROCm0\n"
        "[AR] Score song 0: 91 tokens prefilled, 200 ms\n"
        "[AR] Score song 0: end token at step 91\n[AR] Score song 0: 91 tokens\n"
        "[AR] Semantic song 0: end token at step 250\n[AR] Semantic song 0: 250 tokens\n"
        + "".join(f"[NAR] Step {i}/32, 10 ms\n" for i in range(1, steps + 1))
        + "[NAR] Solved: T_lat=250, 1 variations, 32 steps (midpoint, 64 evaluations), 320 ms\n"
    )


def test_pristine_observations(tmp_path):
    audio = tmp_path / "song.wav"
    write_wav(audio)
    observations = validate_observations(log_text(), audio)
    assert observations["violations"] == []
    assert observations["frames"] == 479_936
    assert observations["actual_steps_per_chunk"] == [32]


def test_windows_log_line_endings(tmp_path):
    audio = tmp_path / "song.wav"
    write_wav(audio)
    result = validate_observations(log_text().replace("\n", "\r\n"), audio)
    assert result["violations"] == []


@pytest.mark.parametrize(("mutation", "code"), [
    (lambda log: log.replace("gfx1151", "gfx1100"), "WRONG_ARCH"),
    (lambda log: log.replace("[Load] NAR backend: ROCm0", "[Load] NAR backend: CPU"), "NON_HIP_STAGE"),
    (lambda log: log.replace("[Load] VAE backend: ROCm0", "[Load] VAE backend: Vulkan0"), "NON_HIP_STAGE"),
    (lambda log: log_text(16), "ODE_STEP_SEQUENCE"),
    (lambda log: "\n".join(line for line in log.splitlines() if "[AR] Score" not in line), "ABC_MISSING"),
    (lambda log: log.replace("250 tokens", "250 tokens (truncated)"), "SEMANTIC_TRUNCATED"),
    (lambda log: log.replace("[AR] Semantic song 0: end token at step 250\n", ""), "SEMANTIC_EOS_MISSING"),
    (lambda log: log.replace("[AR] Score song 0: 91 tokens", "[AR] Score song 0: 91 tokens\n[AR] Score song 0: 92 tokens"), "ABC_EOS_MISSING"),
    (lambda log: log.replace("midpoint, 64 evaluations", "midpoint, 32 evaluations"), "ODE_SOLVER_EVALUATIONS"),
])
def test_mutated_trace(tmp_path, mutation, code):
    audio = tmp_path / "song.wav"
    write_wav(audio)
    pristine = log_text()
    edited = mutation(pristine)
    assert pristine != edited
    assert code in validate_observations(edited, audio)["violations"]
    assert validate_observations(pristine, audio)["violations"] == []


def test_truncated_audio(tmp_path):
    audio = tmp_path / "song.wav"
    write_wav(audio)
    pristine = audio.read_bytes()
    edited = tmp_path / "truncated.wav"
    edited.write_bytes(pristine[:-4])
    assert "PCM_LENGTH" in validate_observations(log_text(), edited)["violations"]
    assert audio.read_bytes() == pristine


def test_valid_but_unrelated_wav(tmp_path):
    audio = tmp_path / "wrong-length.wav"
    write_wav(audio, b"\xf4\xff\x00\x01" * 48_000)
    assert "PCM_FRAME_COUNT_MISMATCH" in validate_observations(log_text(), audio)["violations"]
