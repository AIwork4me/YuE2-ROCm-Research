"""Load the same pinned gfx1151 code object on Windows and WSL2."""

import argparse
import ctypes as c
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

PINNED_CODE_SHA256 = "bc2414455be0fb0776169aa4e2d779165edf454032b6bec2f167d7cb3fd29519"


def probe(runtime, code, device):
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        raise ValueError("Architecture override is present")
    code_bytes = code.read_bytes()
    code_sha256 = hashlib.sha256(code_bytes).hexdigest()
    if code_sha256 != PINNED_CODE_SHA256:
        raise ValueError("Unexpected gfx1151 code-object hash")
    hip = c.CDLL(str(runtime.resolve()))

    def call(name, types, *args):
        function = getattr(hip, name)
        function.argtypes, function.restype = types, c.c_int
        status = function(*args)
        if status:
            hip.hipGetErrorString.argtypes = [c.c_int]
            hip.hipGetErrorString.restype = c.c_char_p
            raise RuntimeError(f"{name}: {status}: {hip.hipGetErrorString(status)!r}")

    pointer, integer, size = c.c_void_p, c.c_int, c.c_size_t
    runtime_version, count = integer(), integer()
    free, total = size(), size()
    call("hipInit", [c.c_uint], 0)
    call("hipRuntimeGetVersion", [c.POINTER(integer)], c.byref(runtime_version))
    call("hipGetDeviceCount", [c.POINTER(integer)], c.byref(count))
    call("hipSetDevice", [integer], device)
    name = c.create_string_buffer(256)
    call("hipDeviceGetName", [c.c_char_p, integer, integer], name, len(name), device)
    if b"8060S" not in name.value:
        raise ValueError(f"Unexpected physical adapter {name.value!r}")
    call("hipMemGetInfo", [c.POINTER(size), c.POINTER(size)], c.byref(free), c.byref(total))

    module, function, buffer = pointer(), pointer(), pointer()
    output = (c.c_uint32 * 32)()
    params = (pointer * 1)(c.cast(c.byref(buffer), pointer))
    timings = []
    try:
        image = c.create_string_buffer(code_bytes)
        call("hipModuleLoadData", [c.POINTER(pointer), pointer], c.byref(module), image)
        call("hipModuleGetFunction", [c.POINTER(pointer), pointer, c.c_char_p],
             c.byref(function), module, b"_Z12write_resultPj")
        call("hipMalloc", [c.POINTER(pointer), size], c.byref(buffer), c.sizeof(output))
        launch = hip.hipModuleLaunchKernel
        launch.argtypes = [pointer] + [c.c_uint] * 7 + [pointer, c.POINTER(pointer), c.POINTER(pointer)]
        launch.restype = integer
        sync = hip.hipDeviceSynchronize
        sync.argtypes, sync.restype = [], integer
        for index in range(110):
            start = time.perf_counter_ns()
            launched = launch(function, 1, 1, 1, 32, 1, 1, 0, None, params, None)
            synchronized = sync()
            if launched or synchronized:
                raise RuntimeError(f"launch={launched}, synchronize={synchronized}")
            if index >= 10:
                timings.append((time.perf_counter_ns() - start) / 1000)
        call("hipMemcpy", [pointer, pointer, size, integer], output, buffer, c.sizeof(output), 2)
        if list(output) != [index * index + 29 for index in range(32)]:
            raise ValueError("GPU vector output differs from reference")
    finally:
        if buffer:
            call("hipFree", [pointer], buffer)
        if module:
            call("hipModuleUnload", [pointer], module)

    system, release = platform.system(), platform.release()
    environment = ("WSL2" if system == "Linux" and "wsl2" in release.lower()
                   else "Windows Native" if system == "Windows" else system)
    return {
        "environment": environment, "os": system, "kernel_release": release,
        "device": name.value.decode(), "device_index": device, "device_count": count.value,
        "hip_runtime_version": runtime_version.value,
        "hip_runtime_sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
        "hip_free_bytes": free.value, "hip_total_bytes": total.value,
        "code_object_sha256": code_sha256,
        "kernel": "_Z12write_resultPj", "verified_values": len(output),
        "timing_scope": "host wall time for launch plus device synchronization",
        "samples_us": timings, "median_us": statistics.median(timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("code", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--round", type=int, choices=(1, 2, 3))
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    record = probe(args.runtime, args.code, args.device)
    if args.round is not None:
        record["round"] = args.round
    result = json.dumps(record, indent=2) + "\n"
    if args.output_json:
        with args.output_json.open("x", encoding="utf-8") as file:
            file.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
