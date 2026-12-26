#!/usr/bin/env python3
"""F04 diagnostic pass 2: block-level scale rounding + rotation candidates.

Checks:
  - is kernel scale == correctly-rounded float32(amax/127) for all blocks?
  - is torch scalar scale == amax * float32(1/127)?
  - does a float32-matmul rotation (same as the weight-quantisation path) equal
    the exact fp64 rotation after bf16 rounding?
  - candidate principled references vs fused kernel: mismatch + dequant L2.
Saves captured input vectors (uint16 bits) + block-level amax/scale arrays.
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


def build_diag():
    from torch.utils.cpp_extension import load
    src = OUT / "csrc" / "f04_diag.cu"
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return load(name="yue2_int8_f04_diag_v1", sources=[str(src)],
                extra_cflags=["-O2"],
                extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1", "--offload-arch=" + arch],
                verbose=False)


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
    from sglang.srt.models.yue2.protocol import (
        ABC_END, CODEC_OFFSET, MUSIC_START, SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer

    t0 = time.time()
    diag = build_diag()
    traj = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0")
    rt = Yue2Runtime.from_paths(Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b"),
                                Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy"),
                                torch.device("cuda"))
    model = rt.model
    h = m.hadamard(128, device="cuda")
    hc = m._H128_COEFF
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
                key = f"{li}.{alias}"
                def hook(module, inputs, output, key=key, li=li, alias=alias):
                    x = inputs[0]
                    if x.numel() == x.shape[-1] and getattr(module, "_qw", None) is not None:
                        captures.append({"layer": li, "alias": alias, "key": key,
                                         "phase": phase_box["phase"], "K": int(x.shape[-1]),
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

    rows = []
    xsave = []
    off = 0
    blk = {"amax_ref": [], "amax_ex": [], "amax_f32mm": [], "amax_k": [], "sp": [], "sf": []}
    total = {"diff_ex_ref": 0, "diff_ex_f32mm": 0, "diff_f32mm_ref": 0,
             "diff_f32mm_k": 0, "diff_ex_k": 0, "amax_ex_ne_k": 0,
             "sf_ne_td_k": 0, "sp_ne_td_ref": 0, "sp_ne_recip_ref": 0,
             "cand_ex_mismatch": 0, "cand_f32mm_mismatch": 0,
             "cand_ex_deq_max": 0.0, "cand_f32mm_deq_max": 0.0,
             "cand_ex_scale_ne": 0, "cand_f32mm_scale_ne": 0}
    detail7 = []

    for seq, c in enumerate(captures):
        x = c["x"].cuda()
        K = c["K"]
        nb = K // 128
        qp, sp = m._quantize_activation(x, h)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        qd = torch.empty((1, K), dtype=torch.int8, device="cuda")
        sd = torch.empty((nb,), dtype=torch.float32, device="cuda")
        rot_f32 = torch.empty((K,), dtype=torch.float32, device="cuda")
        rot_k = torch.empty((K,), dtype=torch.float32, device="cuda")
        amaxk = torch.empty((nb,), dtype=torch.float32, device="cuda")
        diag.quantize_act_h128_dbg(x.reshape(1, K), qd, sd, rot_f32, rot_k, amaxk, hc)
        assert bool((qd == qf).all()) and bool((sd == sf).all())

        rot_ref = m._rotate(x, h).reshape(1, K)
        rot_ex = (x.double().reshape(nb, 128) @ h.double()).reshape(1, K).to(torch.bfloat16)
        rot_fmm = (x.float().reshape(nb, 128) @ h.float()).reshape(1, K).to(torch.bfloat16)

        a_ref = rot_ref.float().reshape(nb, 128).abs().amax(dim=1)
        a_ex = rot_ex.float().reshape(nb, 128).abs().amax(dim=1)
        a_fmm = rot_fmm.float().reshape(nb, 128).abs().amax(dim=1)

        # numpy float64->float32 correctly-rounded division and float32 reciprocal multiply
        def td(a):
            return torch.from_numpy((a.detach().cpu().double().numpy() / 127.0).astype(np.float32)).cuda()
        def recip(a):
            return a * torch.tensor(np.float32(1.0 / 127.0), device=a.device)
        td_ref = td(a_ref); td_ex = td(a_ex); td_fmm = td(a_fmm)
        sp_recip = a_ref * torch.tensor(np.float32(1.0 / 127.0), device=a_ref.device)
        td_k = td(amaxk)

        d = {
            "diff_ex_ref": int((rot_ex != rot_ref).sum().item()),
            "diff_ex_f32mm": int((rot_ex != rot_fmm).sum().item()),
            "diff_f32mm_ref": int((rot_fmm != rot_ref).sum().item()),
            "diff_f32mm_k": int((rot_fmm.float() != rot_k).sum().item()),
            "diff_ex_k": int((rot_ex.float() != rot_k).sum().item()),
            "amax_ex_ne_k": int((a_ex != amaxk).sum().item()),
            "sf_ne_td_k": int((sf != td_k).sum().item()),
            "sp_ne_td_ref": int((sp != td_ref).sum().item()),
            "sp_ne_recip_ref": int((sp != sp_recip).sum().item()),
        }
        for k in d:
            total[k] += d[k]

        # candidate references (principled): exact rotation or float32-matmul rotation
        # with correctly-rounded float32 division scale.
        def eval_cand(rot_c, a_c, td_c):
            q_c = torch.round(rot_c.float() / td_c.repeat_interleave(128)[None, :]).clamp(-127, 127).to(torch.int8)
            mm = int((q_c != qf).sum().item())
            dqp = q_c.float() * td_c.repeat_interleave(128)
            dqf = qf.float() * sf.repeat_interleave(128)
            deq = float((dqp - dqf).norm() / dqp.norm().clamp_min(1e-30))
            sne = int((td_c != sf).sum().item())
            return mm, deq, sne

        mm_ex, deq_ex, sne_ex = eval_cand(rot_ex, a_ex, td_ex)
        mm_fmm, deq_fmm, sne_fmm = eval_cand(rot_fmm, a_fmm, td_fmm)
        total["cand_ex_mismatch"] += mm_ex
        total["cand_f32mm_mismatch"] += mm_fmm
        total["cand_ex_deq_max"] = max(total["cand_ex_deq_max"], deq_ex)
        total["cand_f32mm_deq_max"] = max(total["cand_f32mm_deq_max"], deq_fmm)
        total["cand_ex_scale_ne"] += sne_ex
        total["cand_f32mm_scale_ne"] += sne_fmm

        # record the exact-vs-kernel bf16 diffs (7 elements)
        if d["diff_ex_k"]:
            idx = np.nonzero((rot_ex.float() != rot_k).cpu().numpy())[0]
            for i in idx:
                detail7.append({"seq": seq, "key": c["key"], "K": K, "idx": int(i),
                                "block": int(i // 128),
                                "rot_ex": float(rot_ex.reshape(-1)[i].float().item()),
                                "rot_k": float(rot_k[i].item()),
                                "rot_f32_pre": float(rot_f32[i].item()),
                                "q_ex": int(torch.round(rot_ex.float().reshape(-1)[i] / td_ex[i // 128]).item()),
                                "q_k": int(qf.reshape(-1)[i].item()),
                                "scale_eq": bool(td_ex[i // 128].item() == sf[i // 128].item()),
                                })
        rows.append({
            "seq": seq, "key": c["key"], "layer": c["layer"], "alias": c["alias"],
            "phase": c["phase"], "K": K, "offset": off,
            **d, "cand_ex_mismatch": mm_ex, "cand_ex_deq": deq_ex,
            "cand_f32mm_mismatch": mm_fmm, "cand_f32mm_deq": deq_fmm,
        })
        xsave.append(c["x"].reshape(-1).view(torch.int16).numpy().view(np.uint16))
        off += K
        for name, arr in (("amax_ref", a_ref), ("amax_ex", a_ex), ("amax_f32mm", a_fmm),
                          ("amax_k", amaxk), ("sp", sp), ("sf", sf)):
            blk[name].append(arr.cpu().numpy())
        if seq % 400 == 0:
            print("seq", seq, round(time.time() - t0, 1), flush=True)

    with (OUT / "per_activation2.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    np.save(OUT / "captured_x_u16.npy", np.concatenate(xsave))
    np.savez(OUT / "block_level.npz", **{k: np.concatenate(v) for k, v in blk.items()})
    (OUT / "mechanism_summary2.json").write_text(json.dumps(
        {"schema": "yue2-qual-v15-int8-block-level/1", "captures": len(captures),
         "total": total, "detail_ex_vs_kernel": detail7}, indent=1) + "\n")
    print(json.dumps({"total": total, "detail7": len(detail7)}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
