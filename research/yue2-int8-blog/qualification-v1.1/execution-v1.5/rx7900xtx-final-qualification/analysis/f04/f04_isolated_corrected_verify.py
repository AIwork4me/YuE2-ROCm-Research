#!/usr/bin/env python3
"""F04 isolated corrected-reference verification (BEFORE touching src).

Corrected reference definition (frozen in analysis/f04/REFERENCE_CORRECTION_PREREG.md):
bf16 input -> fp64 Sylvester-Hadamard with the same bf16 coefficient matrix -> one
RNE bf16 round -> amax over those bf16 values -> correctly-rounded fp32 division
max(amax,1e-8)/127 -> round-half-even -> clamp [-127,127].

Also recomputes the old (v1.4) reference in this same process for a side-by-side.
This script does NOT modify production source; it only defines the corrected
reference locally.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
OUT = E / "analysis" / "f04"


def exact_reference_quant(x: torch.Tensor, h: torch.Tensor):
    """Corrected reference (fp64 Hadamard, one bf16 round, correctly-rounded f32 scale)."""
    xb = x.to(torch.bfloat16)
    k = xb.shape[-1]
    nb = k // h.shape[0]
    rot64 = xb.view(1, nb, h.shape[0]).to(torch.float64) @ h.to(torch.float64)
    rotated = rot64.view(1, k).to(torch.bfloat16)
    rb = rotated.view(1, nb, h.shape[0]).float()
    amax = rb.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
    scale = (amax.to(torch.float64) / 127.0).float()
    q = torch.round(rb / scale).clamp(-127, 127).to(torch.int8)
    return q.view(1, -1), scale.view(-1).float()


def old_reference_quant(x: torch.Tensor, h: torch.Tensor, m):
    return m._quantize_activation(x, h)


def main() -> int:
    os.environ["SGLANG_YUE2_BASE_MODEL"] = "/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B"
    os.environ["SGLANG_YUE2_VAE_DIR"] = "/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy"
    os.environ["SGLANG_YUE2_INT8"] = "1"
    os.environ["SGLANG_YUE2_INT8_SCOPE"] = "all"
    os.environ["SGLANG_YUE2_INT8_LM_HEAD"] = "0"
    os.environ["SGLANG_YUE2_INT8_KEEP_BF16"] = "*.v,17.down,9.down,16.down"
    os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import int8_h128 as m
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer

    t0 = time.time()
    traj = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0")
    rt = Yue2Runtime.from_paths(Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b"),
                                Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy"),
                                torch.device("cuda"))
    model = rt.model
    h = m.hadamard(128, device="cuda")
    tokenizer = YuE2TextTokenizer(Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B") / "qwen.tiktoken")
    request = SongRequest(**json.loads((traj / "request.json").read_text()))
    request = SongRequest(style=request.style, lyrics=request.lyrics, cot="full",
                          seed=831001, abc=None, cfg_scale=1.0, id="num")
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(traj / "abc_tokens.npy", allow_pickle=False)][:8]
    sem_rel = [int(x) for x in np.load(traj / "semantic.npy", allow_pickle=False)][:4]
    phase_box = {"phase": "abc"}

    captures = []
    handles = []
    for li, layer in enumerate(model.model.layers):
        for alias, modu in (("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
                            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
                            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj),
                            ("down", layer.mlp.down_proj)):
            if isinstance(modu, m.Int8H128Linear):
                def hook(module, inputs, output, key=f"{li}.{alias}"):
                    x = inputs[0]
                    if x.numel() == x.shape[-1] and getattr(module, "_qw", None) is not None:
                        captures.append({"key": key, "phase": phase_box["phase"],
                                         "K": int(x.shape[-1]),
                                         "x": x.detach().reshape(1, -1).to(torch.bfloat16).cpu()})
                handles.append(modu.register_forward_hook(hook))

    g = GraphAR(model, [prefix], max_tokens=len(abc_ids) + len(sem_rel) + 8, capture=False)
    with torch.inference_mode():
        g.prefill()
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
    print("captured", len(captures), time.time() - t0, flush=True)

    # ---- edge tests (same tensors as v1.4 verify + extra boundary probes) ----
    torch.manual_seed(12345)
    edge = {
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
        "all_ones_2048": torch.ones((1, 2048), device="cuda", dtype=torch.bfloat16),
        "alternating_2048": (torch.arange(2048, device="cuda") % 2 * 2 - 1).to(torch.bfloat16).reshape(1, -1),
        "sparse_one_2048": torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16).index_fill_(1, torch.tensor([0]), 1.0),
    }
    for s in (1e-3, 1e-2, 0.1, 1.0, 5.0, 50.0, 500.0):
        edge[f"rand_2048_s{s:g}"] = (torch.randn((1, 2048), device="cuda") * s).to(torch.bfloat16)
        edge[f"rand_6144_s{s:g}"] = (torch.randn((1, 6144), device="cuda") * s).to(torch.bfloat16)

    edge_summary = {}
    for name, x in edge.items():
        qc, sc = exact_reference_quant(x, h)
        qo, so = m._quantize_activation(x, h)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        def metrics(q, s):
            cm = int((q != qf).sum())
            dq = q.float() * s.repeat_interleave(128)
            dk = qf.float() * sf.repeat_interleave(128)
            return {"code_mismatch": cm,
                    "code_agreement": 1.0 - cm / q.numel(),
                    "scale_max_rel_diff": float(((s - sf).abs() / s.clamp_min(1e-30)).max()),
                    "dequant_relative_l2": float((dq - dk).norm() / dq.norm().clamp_min(1e-30))}
        edge_summary[name] = {"corrected": metrics(qc, sc), "old": metrics(qo, so),
                              "finite": bool(torch.isfinite(sf).all() and torch.isfinite(sc).all()),
                              "scale_positive": bool((sf > 0).all())}

    # ---- 2310 real captures ----
    rec = {"codes": 0, "mismatch_old": 0, "mismatch_corr": 0,
           "scale_rel_old": 0.0, "scale_rel_corr": 0.0,
           "deq_old": 0.0, "deq_corr": 0.0,
           "max_int_old": 0, "max_int_corr": 0,
           "rot_diff": 0}
    per = []
    for i, c in enumerate(captures):
        x = c["x"].cuda()
        qo, so = old_reference_quant(x, h, m)
        qc, sc = exact_reference_quant(x, h)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        def mm(q, s):
            cm = int((q != qf).sum())
            sr = float(((s - sf).abs() / s.clamp_min(1e-30)).max())
            dq = q.float() * s.repeat_interleave(128)
            dk = qf.float() * sf.repeat_interleave(128)
            deq = float((dq - dk).norm() / dq.norm().clamp_min(1e-30))
            mi = int((q.to(torch.int16) - qf.to(torch.int16)).abs().max())
            return cm, sr, deq, mi
        mo, sro, deqo, mio = mm(qo, so)
        mc, src_, deqc, mic = mm(qc, sc)
        rec["codes"] += qo.numel(); rec["mismatch_old"] += mo; rec["mismatch_corr"] += mc
        rec["scale_rel_old"] = max(rec["scale_rel_old"], sro); rec["scale_rel_corr"] = max(rec["scale_rel_corr"], src_)
        rec["deq_old"] = max(rec["deq_old"], deqo); rec["deq_corr"] = max(rec["deq_corr"], deqc)
        rec["max_int_old"] = max(rec["max_int_old"], mio); rec["max_int_corr"] = max(rec["max_int_corr"], mic)
        per.append({"i": i, "key": c["key"], "K": c["K"], "mismatch_old": mo, "mismatch_corr": mc,
                    "deq_old": deqo, "deq_corr": deqc})
        if i % 500 == 0:
            print("i", i, time.time() - t0, flush=True)

    summary = {
        "schema": "yue2-qual-v15-f04-isolated-corrected-verify/1",
        "note": "local corrected reference; production source not yet patched; thresholds unchanged",
        "captured_linear_calls": len(captures),
        "real": rec,
        "code_exact_agreement_old": 1.0 - rec["mismatch_old"] / rec["codes"],
        "code_exact_agreement_corr": 1.0 - rec["mismatch_corr"] / rec["codes"],
        "edge": edge_summary,
        "edge_corrected_all_zero_mismatch": all(v["corrected"]["code_mismatch"] == 0 for v in edge_summary.values()),
        "edge_old_mismatch_total": sum(v["old"]["code_mismatch"] for v in edge_summary.values()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "isolated_corrected_verify.json").write_text(json.dumps(summary, indent=1) + "\n")
    (OUT / "isolated_corrected_verify_per.json").write_text(json.dumps(per) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("edge", "real")}, indent=1), flush=True)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
