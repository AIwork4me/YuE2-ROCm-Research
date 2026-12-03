"""Run small ROCm learned-compute checks using an authorized BF16 GGUF fixture."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

from scripts.yr_perf_1_0.gguf_inventory import inventory


def extract(model, output):
    info = inventory(model)
    tensor = next(t for t in info["tensors"] if t["name"] == "llm2vae.weight")
    if tensor["ggml_type"] != 30 or tensor["shape_ggml_order"] != [2048, 64]:
        raise ValueError(f"Unexpected llm2vae.weight descriptor: {tensor}")
    alignment = info["metadata"].get("general.alignment", 32)
    offset = (info["header_bytes"] + alignment - 1) // alignment * alignment + tensor["offset"]
    with model.open("rb") as input_file:
        input_file.seek(offset)
        data = input_file.read(2048 * 64 * 2)
    if len(data) != 2048 * 64 * 2:
        raise ValueError("Incomplete BF16 weights")
    with output.open("xb") as file:
        file.write(data)
    return {"tensor": tensor["name"], "offset": offset, "sha256": hashlib.sha256(data).hexdigest()}


def run(weights):
    if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
        raise ValueError("Architecture override is present")
    import torch
    from torch.nn import functional as f

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm GPU unavailable")
    props = torch.cuda.get_device_properties(0)
    if "8060S" not in props.name or props.gcnArchName.split(":")[0] != "gfx1151":
        raise RuntimeError(f"Unexpected device {props}")
    torch.manual_seed(42013)
    device = torch.device("cuda:0")
    results = []

    def check(test, gpu, expected, atol, rtol):
        if gpu.device != device:
            raise RuntimeError(f"{test} did not execute on the selected device")
        torch.cuda.synchronize()
        observed = gpu.cpu().float()
        expected = expected.float()
        torch.testing.assert_close(observed, expected, atol=atol, rtol=rtol)
        results.append({"test": test, "device": str(gpu.device), "dtype": str(gpu.dtype),
                        "shape": list(gpu.shape), "atol": atol, "rtol": rtol,
                        "max_abs_error": (observed - expected).abs().max().item()})

    vector = torch.arange(4099, dtype=torch.float32)
    check("D2 FP32 elementwise", vector.to(device) * 2 + 1, vector * 2 + 1, 0, 0)
    check("D5 device tensor", vector.to(device), vector, 0, 0)
    for dtype in (torch.float16, torch.bfloat16):
        a, b = torch.randn(64, 128).to(dtype), torch.randn(128, 64).to(dtype)
        check("D3 MatMul", a.to(device) @ b.to(device), (a.float() @ b.float()).to(dtype), 0.015, 0.015)
    if hasattr(torch, "_int_mm"):
        a = torch.randint(-8, 8, (64, 128), dtype=torch.int8)
        b = torch.randint(-8, 8, (128, 64), dtype=torch.int8)
        try:
            result = torch._int_mm(a.to(device), b.to(device))
        except (RuntimeError, NotImplementedError) as exc:
            results.append({"test": "D4 INT8 MatMul", "status": "DISPATCH_FAILED",
                            "error_type": type(exc).__name__, "message": str(exc)})
        else:
            check("D4 INT8 MatMul", result, a.int() @ b.int(), 0, 0)
    hidden = torch.randn(4, 128)
    linear = torch.randn(32, 128)
    check("D6 Linear", f.linear(hidden.to(device), linear.to(device)), f.linear(hidden, linear), 5e-5, 1e-5)
    q, k, v = (torch.randn(1, 4, 128, 64).to(torch.float16) for _ in range(3))
    check("D7 causal SDPA", f.scaled_dot_product_attention(q.to(device), k.to(device), v.to(device), is_causal=True),
          f.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True), 0.005, 0.005)
    x, w = torch.randn(1, 8, 64), torch.randn(12, 8, 5)
    for name, op, kernel in (("Conv1D", f.conv1d, w), ("ConvTranspose1D", f.conv_transpose1d, w.transpose(0, 1))):
        check(f"D8 {name}", op(x.to(device), kernel.to(device)), op(x, kernel), 3e-5, 1e-5)
    buffer = torch.empty(1_048_576, device=device)
    buffer.fill_(3)
    torch.cuda.synchronize()
    pointer = buffer.data_ptr()
    del buffer
    torch.cuda.empty_cache()
    results.append({"test": "D9 allocation and release", "bytes": 4_194_304, "non_null": bool(pointer)})
    fixture = bytearray(weights.read_bytes())
    learned = torch.frombuffer(fixture, dtype=torch.bfloat16).clone().reshape(64, 2048)
    hidden = torch.randn(4, 2048).to(torch.bfloat16)
    check("D10 YuE2 llm2vae.weight weight-only linear", f.linear(hidden.to(device), learned.to(device)),
          f.linear(hidden.float(), learned.float()).to(torch.bfloat16), 0.015, 0.015)
    return {"platform_release": platform.release(), "torch": str(torch.__version__), "hip": torch.version.hip,
            "device": props.name, "arch": props.gcnArchName, "memory_bytes": props.total_memory,
            "fixture_sha256": hashlib.sha256(fixture).hexdigest(), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--extract-from", type=Path)
    args = parser.parse_args()
    result = extract(args.extract_from, args.weights) if args.extract_from else run(args.weights)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
