#!/usr/bin/env python3
"""Real-activation numeric verification: Python vs fused H128 quantization,
scale formula edge cases, and same-quantized-input GEMV kernel arithmetic."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-model", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-3B")
    ap.add_argument("--int8-model", type=Path, default=Path(os.environ.get("INT8_LINK_ROOT", "models_int8")) / "yue2-3b")
    ap.add_argument("--vae-dir", type=Path, default=Path(os.environ.get("MODEL_ROOT", "models")) / "YuE2-Vae")
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()
    os.environ["SGLANG_YUE2_BASE_MODEL"] = str(args.base_model)
    os.environ["SGLANG_YUE2_VAE_DIR"] = str(args.vae_dir)
    os.environ["SGLANG_YUE2_INT8"] = "1"
    os.environ["SGLANG_YUE2_INT8_SCOPE"] = "all"
    os.environ["SGLANG_YUE2_INT8_LM_HEAD"] = "0"
    os.environ["SGLANG_YUE2_INT8_KEEP_BF16"] = "*.v,17.down,9.down,16.down"
    os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    import torch
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import int8_h128 as m
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer

    rt = Yue2Runtime.from_paths(args.int8_model, args.vae_dir, torch.device("cuda"))
    model = rt.model
    mod = m._module()
    dispatch = m.resolve_quant_dispatch()
    h = m.hadamard(128, device="cuda")
    tokenizer = YuE2TextTokenizer(args.base_model / "qwen.tiktoken")
    request = SongRequest(**json.loads((args.trajectory_dir / "request.json").read_text()))
    request = SongRequest(style=request.style, lyrics=request.lyrics,
                          cot="full", seed=831001, abc=None, cfg_scale=1.0, id="num")
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(args.trajectory_dir / "abc_tokens.npy",
                                       allow_pickle=False)][:args.steps]
    sem_rel = [int(x) for x in np.load(args.trajectory_dir / "semantic.npy",
                                       allow_pickle=False)][:max(4, args.steps // 2)]
    phase_box = {"phase": "abc"}
    # Hook every Int8H128Linear to capture its real decode input.
    captures = []
    handles = []
    modules = {}
    for li, layer in enumerate(model.model.layers):
        for alias, modu in (("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
                            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
                            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj),
                            ("down", layer.mlp.down_proj)):
            if isinstance(modu, m.Int8H128Linear):
                key = f"{li}.{alias}"
                modules[key] = modu
                def hook(module, inputs, output, key=key, li=li, alias=alias):
                    x = inputs[0]
                    if x.numel() == x.shape[-1] and getattr(module, "_qw", None) is not None:
                        captures.append({
                            "layer": li, "alias": alias, "key": key,
                            "phase": phase_box["phase"],
                            "K": int(x.shape[-1]), "x": x.detach().reshape(1, -1).to(torch.bfloat16).cpu(),
                        })
                handles.append(modu.register_forward_hook(hook))
    g = GraphAR(model, [prefix], max_tokens=len(abc_ids) + len(sem_rel) + 8, capture=False)
    with torch.inference_mode():
        g.prefill()
        phase_box["phase"] = "abc"
        for token in abc_ids:
            g.step(token)
        phase_box["phase"] = "transition"
        for token in (ABC_END, MUSIC_START):
            g.step(token)
        phase_box["phase"] = "semantic"
        for rid in sem_rel:
            g.step(CODEC_OFFSET + rid)
    torch.cuda.synchronize()
    for hh in handles:
        hh.remove()
    # Edge formula/rounding tests on real device
    edge_tests = {
        "zeros": torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16),
        "nearzero": torch.full((1, 6144), 1e-12, device="cuda", dtype=torch.bfloat16),
        "tiny_below_eps": torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 1e-9,
        "threshold_below": torch.full((1, 2048), 1e-8 * 0.99, device="cuda", dtype=torch.bfloat16),
        "threshold_above": torch.full((1, 6144), 1e-8 * 1.01, device="cuda", dtype=torch.bfloat16),
        "negative_extreme": torch.full((1, 6144), -100.0, device="cuda", dtype=torch.bfloat16),
        "positive_extreme": torch.full((1, 2048), 100.0, device="cuda", dtype=torch.bfloat16),
        "common": torch.randn((1, 6144), device="cuda", dtype=torch.bfloat16),
        "values_near_scale_threshold": torch.linspace(-0.2, 0.2, 2048, device="cuda",
                                                       dtype=torch.bfloat16).reshape(1, -1),
    }
    edge_results = {}
    for name, x in edge_tests.items():
        qp, sp = m._quantize_activation(x, h)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        sdiff = (sp - sf).abs()
        rel = float((sdiff / sp.clamp_min(1e-30)).max()) if sp.numel() else 0.0
        code_diff = int((qp != qf).sum())
        dqp = qp.float() * sp.repeat_interleave(128)
        dqf = qf.float() * sf.repeat_interleave(128)
        edge_results[name] = {
            "scale_max_abs_diff": float(sdiff.max()), "scale_max_rel_diff": rel,
            "code_mismatch": code_diff, "code_agreement": 1.0 - code_diff / qp.numel(),
            "dequant_relative_l2": float((dqp - dqf).norm() / dqp.norm().clamp_min(1e-30)),
            "scale_nonfinite": bool((~torch.isfinite(sf)).any()),
            "scale_positive": bool((sf > 0).all()),
        }
    # Real activation comparisons
    per_activation = []
    agg_by_key = {}
    for c in captures:
        x = c["x"].cuda()
        qp, sp = m._quantize_activation(x, h)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        sdiff = (sp - sf).abs()
        rel = float((sdiff / sp.clamp_min(1e-30)).max())
        code_diff = int((qp != qf).sum())
        max_int = int((qp.to(torch.int16) - qf.to(torch.int16)).abs().max())
        dqp = qp.float() * sp.repeat_interleave(128)
        dqf = qf.float() * sf.repeat_interleave(128)
        deq_l2 = float((dqp - dqf).norm() / dqp.norm().clamp_min(1e-30))
        modu = modules[c["key"]]
        w = m._quantize_activation(x, h)
        per_activation.append({
            "key": c["key"], "layer": c["layer"], "alias": c["alias"],
            "phase": c.get("phase"), "K": c["K"],
            "scale_max_rel_diff": rel, "code_mismatch": code_diff,
            "code_agreement": 1.0 - code_diff / qp.numel(),
            "code_max_abs_diff": max_int, "dequant_relative_l2": deq_l2,
        })
        a = agg_by_key.setdefault(c["key"], {"K": c["K"], "n": 0, "codes": 0,
                                             "mismatch": 0, "max_rel": 0.0,
                                             "max_deq_l2": 0.0, "max_int": 0})
        a["n"] += 1; a["codes"] += qp.numel(); a["mismatch"] += code_diff
        a["max_rel"] = max(a["max_rel"], rel)
        a["max_deq_l2"] = max(a["max_deq_l2"], deq_l2)
        a["max_int"] = max(a["max_int"], max_int)
    # GEMV arithmetic under identical quantized input (exact int32 block reference)
    gemv_results = []
    rng = np.random.default_rng(7)
    for key in sorted(modules):
        modu = modules[key]
        c = next((z for z in captures if z["key"] == key), None)
        if c is None:
            continue
        x = c["x"].cuda()
        xq, xs = m._quantize_activation_fused(x, h, m._module)
        yk = torch.empty((1, modu.out_features), dtype=torch.bfloat16, device="cuda")
        mod.linear(yk, xq, modu._qw, xs, modu._sw)
        # exact blockwise int32 dot for first 16 output rows on CPU
        xq_cpu = xq.cpu().numpy().astype(np.int64)[0]
        w_cpu = modu._qw[:16].cpu().numpy().astype(np.int64)
        sw_cpu = modu._sw[:16].cpu().numpy().astype(np.float64)
        xs_cpu = xs.cpu().numpy().astype(np.float64)
        acc = np.zeros(16, dtype=np.float64)
        for blk in range(xq_cpu.size // 128):
            sl = slice(blk * 128, (blk + 1) * 128)
            dot = (w_cpu[:, sl] * xq_cpu[sl][None, :]).sum(axis=1)
            acc += dot.astype(np.float64) * xs_cpu[blk] * sw_cpu
        ref = torch.from_numpy(acc).to(torch.bfloat16)
        yk16 = yk[0, :16].cpu()
        eq = int((yk16 == ref).sum())
        rel_l2 = float((yk16.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30))
        gemv_results.append({
            "key": key, "K": int(x.shape[-1]), "rows_checked": 16,
            "bf16_exact_agreement": eq / 16.0,
            "max_abs_diff": float((yk16.float() - ref.float()).abs().max()),
            "relative_l2": rel_l2,
        })
    total_codes = sum(a["codes"] for a in agg_by_key.values())
    total_mismatch = sum(a["mismatch"] for a in agg_by_key.values())
    worst = sorted(per_activation, key=lambda z: z["code_mismatch"], reverse=True)[:10]
    summary = {
        "schema": "yue2-qual-int8-activation-numerics/1",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dispatch": dispatch,
        "captured_linear_calls": len(captures),
        "distinct_modules": len(agg_by_key),
        "K_values": sorted({c["K"] for c in captures}),
        "scale_contract": "max(amax, 1e-8) / 127",
        "edge_tests": edge_results,
        "real_activation_summary": {
            "total_codes": total_codes, "total_code_mismatches": total_mismatch,
            "code_exact_agreement": 1.0 - total_mismatch / max(total_codes, 1),
            "scale_max_rel_diff": max(a["max_rel"] for a in agg_by_key.values()),
            "dequant_relative_l2_max": max(a["max_deq_l2"] for a in agg_by_key.values()),
            "code_max_abs_diff": max(a["max_int"] for a in agg_by_key.values()),
            "by_K": {
                str(k): {
                    "modules": sum(1 for a in agg_by_key.values() if a["K"] == k),
                    "codes": sum(a["codes"] for a in agg_by_key.values() if a["K"] == k),
                    "mismatches": sum(a["mismatch"] for a in agg_by_key.values() if a["K"] == k),
                    "scale_max_rel_diff": max((a["max_rel"] for a in agg_by_key.values() if a["K"] == k), default=None),
                    "dequant_relative_l2_max": max((a["max_deq_l2"] for a in agg_by_key.values() if a["K"] == k), default=None),
                } for k in sorted({a["K"] for a in agg_by_key.values()})
            },
            "worst_modules": worst,
        },
        "gemv_same_quant_input": {
            "modules_checked": len(gemv_results),
            "exact_agreement_min": min((g["bf16_exact_agreement"] for g in gemv_results), default=None),
            "exact_agreement_mean": (sum(g["bf16_exact_agreement"] for g in gemv_results) /
                                     len(gemv_results)) if gemv_results else None,
            "max_abs_diff_max": max((g["max_abs_diff"] for g in gemv_results), default=None),
            "relative_l2_max": max((g["relative_l2"] for g in gemv_results), default=None),
            "by_K": {
                str(k): {
                    "modules": sum(1 for g in gemv_results if g["K"] == k),
                    "exact_agreement_min": min((g["bf16_exact_agreement"] for g in gemv_results if g["K"] == k), default=None),
                    "relative_l2_max": max((g["relative_l2"] for g in gemv_results if g["K"] == k), default=None),
                } for k in sorted({g["K"] for g in gemv_results})
            },
            "all_modules": gemv_results,
        },
    }
    tol_path = Path(__file__).resolve().parents[1] / "environment" / "kernel_tolerance.json"
    tol = json.loads(tol_path.read_text())["thresholds"]
    summary["tolerance_check"] = {
        "scale_rel_diff_ok": summary["real_activation_summary"]["scale_max_rel_diff"] <= tol["scale_relative_diff_max"],
        "edge_scale_rel_diff_ok": all(v["scale_max_rel_diff"] <= tol["scale_relative_diff_max"]
                                      for v in edge_results.values()),
        "code_agreement_ok": summary["real_activation_summary"]["code_exact_agreement"] >= tol["quant_code_exact_agreement_min"],
        "code_max_diff_ok": summary["real_activation_summary"]["code_max_abs_diff"] <= tol["quant_code_max_abs_diff"],
        "dequant_rel_l2_ok": summary["real_activation_summary"]["dequant_relative_l2_max"] <= tol["dequant_relative_l2_max"],
        "gemv_exact_ok": (summary["gemv_same_quant_input"]["exact_agreement_min"] or 0) >= tol["gemv_bf16_output_exact_agreement_min"],
        "gemv_rel_l2_ok": (summary["gemv_same_quant_input"]["relative_l2_max"] or 0) <= tol["gemv_relative_l2_max"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "captured": len(captures),
                      "real": summary["real_activation_summary"],
                      "gemv": {k: v for k, v in summary["gemv_same_quant_input"].items()
                               if k != "all_modules"},
                      "tol": summary["tolerance_check"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
