"""Recompute VAE PCM and first-convolution comparisons for the frozen 525-frame case."""

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def read_wave(path):
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF header")
    if struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        raise ValueError("Incorrect RIFF size")
    offset = 12
    fields = {}
    while offset + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        if start + size > len(data):
            raise ValueError("Truncated WAV chunk")
        if tag in (b"fmt ", b"data"):
            if tag in fields:
                raise ValueError("Duplicate WAV chunk")
            fields[tag] = data[start : start + size]
        offset = start + size + (size % 2)
    expected_format = (3, 2, 48000, 384000, 8, 32)
    fmt = fields.get(b"fmt ", b"")
    if offset != len(data) or len(fmt) < 16 or struct.unpack("<HHIIHH", fmt[:16]) != expected_format:
        raise ValueError("Expected 48 kHz stereo FLOAT32 WAV")
    values = array.array("f")
    values.frombytes(fields.get(b"data", b""))
    if sys.byteorder != "little":
        values.byteswap()
    if not values or len(values) % 2 or any(not math.isfinite(x) for x in values):
        raise ValueError("Bad FLOAT32 samples")
    return values


def errors(left, right):
    if len(left) != len(right) or not len(left):
        raise ValueError("Mismatched sample or tensor counts")
    if any(not math.isfinite(v) for v in left) or any(not math.isfinite(v) for v in right):
        raise ValueError("Nonfinite tensor values")
    max_abs = 0.0
    total_squared = 0.0
    first = None
    count = 0
    for index, (x, y) in enumerate(zip(left, right, strict=True)):
        delta = abs(x - y)
        if delta:
            if first is None:
                first = index
            count += 1
            total_squared += delta * delta
            max_abs = max(max_abs, delta)
    return {"elements": len(left), "different_values": count, "first_different_element": first,
            "bitwise_equal": left.tobytes() == right.tobytes(),
            "max_abs": max_abs, "rmse": math.sqrt(total_squared / len(left))}


def wave_compare(left, right):
    a, b = read_wave(left), read_wave(right)
    result = errors(a, b)
    first = result["first_different_element"]
    result.update(
        frames=len(a) // 2, first_different_frame=None if first is None else first // 2,
        sha256_left=hashlib.sha256(left.read_bytes()).hexdigest(),
        sha256_right=hashlib.sha256(right.read_bytes()).hexdigest(),
    )
    return result


def extract_frames(file, frame_count, frame_start, frame_end, width, *, time_major=False, dtype="f"):
    values = array.array(dtype)
    values.frombytes(file.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    if len(values) != frame_count * width or not 0 <= frame_start < frame_end <= frame_count:
        raise ValueError("Invalid tap shape or alignment interval")
    if time_major:
        return values[frame_start * width : frame_end * width]
    result = array.array(dtype)
    for channel in range(width):
        offset = channel * frame_count
        result.extend(values[offset + frame_start : offset + frame_end])
    return result


def tap_compare(tap_dir, first_global, end_global):
    offset, short_length, full_length = 496, 29, 525
    results = {}
    taps = [
        ("im2col_raw_f16_bits", 448, True, "H"),
        ("mul_mat", 2048, False, "f"),
        ("cont", 2048, False, "f"),
        ("bias_add", 2048, False, "f"),
    ]
    if (tap_dir / "vae-525-0-6.bin").exists():
        taps += [
            ("first_snake", 2048, False, "f"),
            ("first_transpose_input", 2048, True, "f"),
            ("first_transpose_mul_mat", 12288, True, "f"),
        ]
    for index, (name, width, time_major, dtype) in enumerate(taps):
        full = tap_dir / f"vae-525-0-{index}.bin"
        short = tap_dir / f"vae-29-496-{index}.bin"
        a = extract_frames(full, full_length, first_global, end_global, width, time_major=time_major, dtype=dtype)
        b = extract_frames(short, short_length, first_global - offset, end_global - offset, width,
                           time_major=time_major, dtype=dtype)
        result = errors(a, b)
        if index == 0:
            # Integer comparison preserves float16 bit identity. Differences
            # in the raw encodings have no real-valued error interpretation.
            del result["max_abs"], result["rmse"]
        results[name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Directory with the untapped seven controls")
    parser.add_argument("taps", type=Path, help="Parent of the four instrumented runs")
    args = parser.parse_args()
    comparisons = {
        "native_default": ("ROCm0-512-16-default", "ROCm0-1024-16-default"),
        "native_f32_blas": ("ROCm0-512-16-f32", "ROCm0-1024-16-f32"),
        "native_full_context_crop": ("ROCm0-512-512-default", "ROCm0-1024-16-default"),
        "cpu_control": ("CPU-512-16-default", "CPU-1024-16-default"),
    }
    pcm = {
        label: wave_compare(args.baseline / f"{a}.wav", args.baseline / f"{b}.wav")
        for label, (a, b) in comparisons.items()
    }
    taps = {}
    for precision in ("default", "f32"):
        tiled = args.taps / f"vae-tap-512-16-{precision}"
        whole = args.taps / f"vae-tap-1024-16-{precision}"
        taps[precision] = {
            "input_padding_boundary_frames_496_to_498": tap_compare(tiled, 496, 499),
            "common_context_frames_499_to_524": tap_compare(tiled, 499, 525),
            "emitted_core_frames_512_to_524": tap_compare(tiled, 512, 525),
            "whole_window_im2col_sha_matches": (
                (tiled / "vae-525-0-0.bin").read_bytes() == (whole / "vae-525-0-0.bin").read_bytes()
            ),
            "tapped_vs_untapped_tiled": wave_compare(tiled / "out.wav", args.baseline / f"ROCm0-512-16-{precision}.wav"),
            "tapped_vs_untapped_whole": wave_compare(whole / "out.wav", args.baseline / f"ROCm0-1024-16-{precision}.wav"),
        }
    print(json.dumps({"pcm": pcm, "tap": taps}, indent=2))


if __name__ == "__main__":
    main()
