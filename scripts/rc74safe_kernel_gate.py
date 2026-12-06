#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE SAFE-02: real-weight GEMV + fused-projection numerical gate.

Runs against the actual YuE2-3B checkpoint on gfx1100 using the reconstructed
runtime tree. Produces `B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch

os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
os.environ.setdefault("SGLANG_YUE2_JIT_GEMV_ROWS1", "0")
os.environ.setdefault("SGLANG_YUE2_FUSED_GEMV", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
os.environ.setdefault("CPATH", "/opt/rocm/include")

MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
OUT = Path(os.environ.get("RC74SAFE_OUT", "/data/yue2/experiments/out"))
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(20261205)


def ulp_spacing(x: torch.Tensor) -> torch.Tensor:
    """bf16 ULP spacing at each finite element (positive spacing)."""
    xf = x.float()
    _, exp = torch.frexp(xf)
    ulp = torch.pow(2.0, (exp - 8).to(torch.float32))
    return torch.where(xf == 0, torch.full_like(ulp, 2.0 ** (-133)), ulp)


def per_element_ulp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-element distance in ULP units of the reference a."""
    return (b.float() - a.float()).abs() / ulp_spacing(a)


def bitwise(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    d = (got.float() - ref.float()).abs()
    ulp = per_element_ulp(ref, got)
    finite = torch.isfinite(got)
    denom = ref.float().abs().clamp_min(torch.finfo(torch.float32).tiny)
    rel = d / denom
    kk = min(101, ref.shape[-1])
    top_ref = torch.topk(ref.float(), kk, dim=-1).values
    margin = (top_ref[:, 99] - top_ref[:, 100]) if kk >= 101 else torch.zeros(ref.shape[0])
    return {
        "bitwise_equal": bitwise(ref, got),
        "max_abs_err": float(d.max()),
        "mean_abs_err": float(d.mean()),
        "rmse": float(torch.sqrt(((got.float() - ref.float()) ** 2).mean())),
        "max_rel_err": float(rel.max()),
        "max_per_element_ulp": float(ulp.max()),
        "mean_per_element_ulp": float(ulp.mean()),
        "p99_per_element_ulp": float(torch.quantile(ulp.flatten(), 0.99)),
        "ulp_gt_1_count": int((ulp > 1.0).sum()),
        "elements": int(ulp.numel()),
        "nan_count": int(torch.isnan(got).sum()),
        "inf_count": int((~finite & ~torch.isnan(got)).sum()),
        "top100_margin_min_abs": float(margin.abs().min()) if ref.numel() else 0.0,
    }


def main() -> int:
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import gemv_amdgpu
    from sglang.srt.models.yue2.cuda_graph import _proj_linear, proj_dispatch_stats

    t0 = time.time()
    rt = Yue2Runtime.from_paths(MODEL, VAE, torch.device("cuda:0"))
    model = rt.model.eval()
    print(f"model_loaded_s={time.time()-t0:.2f}", flush=True)
    torch.set_grad_enabled(False)

    acts: dict[str, list[torch.Tensor]] = {}
    hooks = []

    def make_hook(name):
        def hook(mod, inp):
            acts.setdefault(name, []).append(inp[0].detach())
        return hook

    names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for i, layer in enumerate(model.model.layers):
        for name in names:
            mod = getattr(layer.self_attn, name, None) or getattr(layer.mlp, name)
            hooks.append(mod.register_forward_pre_hook(make_hook(f"L{i:02d}_{name}")))
    hooks.append(model.lm_head.register_forward_pre_hook(make_hook("lm_head")))

    ids = torch.arange(100, 164, device="cuda:0", dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        out = model(ids)
    torch.cuda.synchronize()
    for h in hooks:
        h.remove()
    assert torch.isfinite(out.logits).all()

    def module(name):
        layer, param = name.split("_", 1)
        index = int(layer[1:])
        mod = getattr(model.model.layers[index].self_attn, param, None)
        if mod is None:
            mod = getattr(model.model.layers[index].mlp, param)
        return mod

    expected_shapes = {
        "q_proj": (2048, 2048), "k_proj": (1024, 2048), "v_proj": (1024, 2048),
        "o_proj": (2048, 2048), "gate_proj": (6144, 2048), "up_proj": (6144, 2048),
        "down_proj": (2048, 6144), "lm_head": (184704, 2048),
        "fused_qkv": (4096, 2048), "fused_gate_up": (12288, 2048),
    }
    observed = {name: list(module(f"L00_{name}").weight.shape) for name in names}
    observed["lm_head"] = list(model.lm_head.weight.shape)

    def synthetic(k: int, family: str) -> torch.Tensor:
        if family == "near_zero":
            x = torch.randn(1, k, device="cuda:0") * 1e-20
        elif family == "mixed_sign":
            x = torch.randn(1, k, device="cuda:0")
        elif family == "large_finite":
            x = torch.randn(1, k, device="cuda:0") * 1e3
        else:
            x = torch.randn(1, k, device="cuda:0")
        return x.to(torch.bfloat16)

    results = {}
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "0"
    t_compile0 = time.time()
    gemv_amdgpu._module()
    compile_s = time.time() - t_compile0
    gemv_amdgpu.reset_dispatch_stats()

    for name in (*names, "lm_head"):
        w = (model.lm_head.weight if name == "lm_head" else module(f"L00_{name}").weight)
        k = w.shape[1]
        layer_acts = acts.get(f"L00_{name}" if name != "lm_head" else "lm_head", [])
        flat = layer_acts[0].reshape(-1, k) if layer_acts else torch.empty(0, k)
        n_real = min(8, flat.shape[0])
        cases = []
        for i in range(n_real):
            cases.append((f"real_tok{i}", flat[i:i + 1].contiguous().to(torch.bfloat16)))
        for family in ("near_zero", "mixed_sign", "large_finite"):
            cases.append((f"synth_{family}", synthetic(k, family)))

        per_shape = []
        for case, x in cases:
            os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "0"
            y4 = gemv_amdgpu.linear(x, w)
            os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1"
            y1 = gemv_amdgpu.linear(x, w)
            yf = torch.nn.functional.linear(x, w)
            torch.cuda.synchronize()
            entry = {
                "case": case,
                "rows1_vs_rows4": metrics(y4, y1),
                "rows1_vs_Flinear": metrics(yf, y1),
            }
            per_shape.append(entry)
        all_bit = all(e["rows1_vs_rows4"]["bitwise_equal"] for e in per_shape)
        results[name] = {
            "weight_shape": list(w.shape),
            "weight_dtype": str(w.dtype),
            "numel": w.numel(),
            "cases": per_shape,
            "rows1_rows4_all_bitwise": all_bit,
            "rows1_rows4_max_abs_all_cases": max(
                e["rows1_vs_rows4"]["max_abs_err"] for e in per_shape),
            "rows1_Flinear_max_abs_all_cases": max(
                e["rows1_vs_Flinear"]["max_abs_err"] for e in per_shape),
        }
        print(f"{name} {tuple(w.shape)} rows1==rows4:{all_bit} "
              f"Fmax={results[name]['rows1_Flinear_max_abs_all_cases']:.3g}", flush=True)

    # Fused projections: identical math over concatenated rows.
    fused = {}
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1"
    for li in (0, 13, 27):
        layer = model.model.layers[li]
        xq = acts[f"L{li:02d}_q_proj"][0].reshape(-1, 2048)[:4].contiguous().to(torch.bfloat16)
        qkv_w = torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight,
                           layer.self_attn.v_proj.weight], dim=0)
        gu_w = torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0)
        qkv_bit = gu_bit = True
        qkv_diff = gu_diff = 0.0
        for row in range(xq.shape[0]):
            x = xq[row:row + 1]
            y_sep = torch.cat([
                gemv_amdgpu.linear(x, layer.self_attn.q_proj.weight),
                gemv_amdgpu.linear(x, layer.self_attn.k_proj.weight),
                gemv_amdgpu.linear(x, layer.self_attn.v_proj.weight)], dim=1)
            y_fused = gemv_amdgpu.linear(x, qkv_w)
            qkv_bit = qkv_bit and bitwise(y_sep, y_fused)
            qkv_diff = max(qkv_diff, float((y_sep.float() - y_fused.float()).abs().max()))
            xg = acts[f"L{li:02d}_gate_proj"][0].reshape(-1, 2048)[row:row + 1].contiguous().to(torch.bfloat16)
            y_sep_g = torch.cat([
                gemv_amdgpu.linear(xg, layer.mlp.gate_proj.weight),
                gemv_amdgpu.linear(xg, layer.mlp.up_proj.weight)], dim=1)
            y_fused_g = gemv_amdgpu.linear(xg, gu_w)
            gu_bit = gu_bit and bitwise(y_sep_g, y_fused_g)
            gu_diff = max(gu_diff, float((y_sep_g.float() - y_fused_g.float()).abs().max()))
        fused[f"L{li:02d}"] = {
            "qkv_all_bitwise": qkv_bit, "qkv_max_abs": qkv_diff,
            "gate_up_all_bitwise": gu_bit, "gate_up_max_abs": gu_diff,
        }
        print(f"fused L{li}: qkv={qkv_bit} gate_up={gu_bit}", flush=True)

    # _proj_linear dispatch check (the production entry used by GraphAR).
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = "1"
    layer0 = model.model.layers[0]
    x = acts["L00_q_proj"][0][:, :1, :].contiguous().to(torch.bfloat16)
    qkv_w = torch.cat([layer0.self_attn.q_proj.weight, layer0.self_attn.k_proj.weight,
                       layer0.self_attn.v_proj.weight], dim=0)
    y_prod = _proj_linear(x, qkv_w, 1)
    y_ref = torch.cat([torch.nn.functional.linear(x, layer0.self_attn.q_proj.weight),
                       torch.nn.functional.linear(x, layer0.self_attn.k_proj.weight),
                       torch.nn.functional.linear(x, layer0.self_attn.v_proj.weight)], dim=-1)
    prod = {
        "shape": list(y_prod.shape),
        "max_abs_vs_separate_Flinear": float((y_prod.float() - y_ref.float()).abs().max()),
        "bitwise_vs_separate_Flinear": bitwise(y_prod, y_ref),
        "dispatch": proj_dispatch_stats(),
    }

    payload = {
        "schema": "rc74safe-real-weight-numerical-gate/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__, "hip": torch.version.hip,
        "model": MODEL,
        "model_sha256": hashlib.sha256(Path(MODEL, "model.safetensors").read_bytes()).hexdigest(),
        "vae_sha256": hashlib.sha256(Path(VAE, "model.safetensors").read_bytes()).hexdigest(),
        "config": {"hidden": model.config.hidden_size, "layers": len(model.model.layers),
                   "vocab": model.config.vocab_size},
        "expected_shapes": expected_shapes,
        "observed_shapes": observed,
        "shape_match": all(tuple(observed[k]) == tuple(v) for k, v in expected_shapes.items()
                           if k in observed),
        "jit_compile_seconds": round(compile_s, 3),
        "gemv": results,
        "fused_projections": fused,
        "production_proj_linear": prod,
        "dispatch": gemv_amdgpu.dispatch_stats(),
        "all_rows1_rows4_bitwise": all(r["rows1_rows4_all_bitwise"] for r in results.values()),
        "all_fused_bitwise": all(v["qkv_all_bitwise"] and v["gate_up_all_bitwise"]
                                 for v in fused.values()),
        "ulp_method": "per-element |a-b| / bf16 spacing at reference value (frexp exponent)",
    }
    (OUT / "B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in
                      ("shape_match", "all_rows1_rows4_bitwise", "all_fused_bitwise",
                       "dispatch", "production_proj_linear")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
