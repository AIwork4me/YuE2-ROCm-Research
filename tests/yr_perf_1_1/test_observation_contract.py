import array
from pathlib import Path
import struct
import sys

import pytest


scripts = Path(__file__).resolve().parents[2] / "scripts/yr_perf_1_1"
sys.path.insert(0, str(scripts))
from compare_vae import errors, read_wave
from summarize_profile import paired_checks, parse
from summarize_operators import operators


def wav(values, audio_format=3):
    pcm = struct.pack(f"<{len(values)}f", *values)
    fmt = struct.pack("<HHIIHH", audio_format, 2, 48000, 384000, 8, 32)
    chunks = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(chunks)) + chunks


def test_pcm_mutations(tmp_path):
    path = tmp_path / "test.wav"
    original = wav([0.25, -0.25, 0.5, -0.5])
    path.write_bytes(original)
    assert list(read_wave(path)) == [0.25, -0.25, 0.5, -0.5]
    for malformed in (original[:-1], wav([float("nan"), 0]), wav([0.25, -0.25], audio_format=1)):
        path.write_bytes(malformed)
        with pytest.raises(ValueError):
            read_wave(path)


def test_pcm_comparison_keeps_signed_zero_bit_difference():
    result = errors(array.array("f", [0.0, 0.5]), array.array("f", [-0.0, 0.5]))
    assert result["different_values"] == 0
    assert result["bitwise_equal"] is False


def test_no_missing_or_extra_velocity_rows():
    log = "[YR11-NAR] 1872,1,2775,5,0.5,0.3,0.1,555,0.2\n"
    workload = {"velocity_evaluations_per_chunk": [64]}
    paired_checks(parse(log * 64), workload)
    for count in (32, 63, 65):
        with pytest.raises(ValueError, match="evaluation count"):
            paired_checks(parse(log * count), workload)


def test_serial_operator_requires_completed_graph():
    row = "[YR11-OP]\tnar_velocity\t64\tMUL_MAT\t1\tMMQ\tq8_0\tf32\t2048\t4096\t1874\t4096\t1874\t1\t2\t0"
    assert list(operators(row + "\n[YR11-HIP-GRAPH] nar_velocity,eager,1303,64,1872,3,0"))[0]["route"] == "MMQ"
    with pytest.raises(ValueError, match="Incomplete"):
        list(operators(row))



def test_mixed_records_and_required_modes():
    rows = parse("[YR11-OP]\tanything\n[YR11-BF16-HEAD] other")
    assert not any(rows.values())
    with pytest.raises(ValueError, match="Missing required host"):
        paired_checks(rows, {}, "host-device")
