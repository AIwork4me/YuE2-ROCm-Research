#!/usr/bin/env python3
"""F04 diagnostics: INT8 H128 activation quantization error mechanisms.

Replicates the v1.4 capture (same B_p187_c0 trajectory, same request, steps=8),
then for every captured decode activation compares Python reference vs fused HIP
quantization using an instrumented copy of the kernel (pre-bf16 rotated fp32,
post-bf16 rotated, amax, scale, codes).
"""
from __future__ import annotations

import json
import os
import sys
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
    return load(
        name="yue2_int8_f04_diag_v1",
        sources=[str(src)],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1", "--offload-arch=" + arch],
        verbose=False,
    )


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

    t_start = time.time()
    diag = build_diag()
    print("diag extension built", time.time() - t_start, flush=True)

    traj = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0")
    rt = Yue2Runtime.from_paths(Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b"),
                                Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy"),
                                torch.device("cuda"))
    model = rt.model
    mod = m._module()
    h = m.hadamard(128, device="cuda")
    hc = m._H128_COEFF
    tokenizer = YuE2TextTokenizer(Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B") / "qwen.tiktoken")
    request = SongRequest(**json.loads((traj / "request.json").read_text()))
    request = SongRequest(style=request.style, lyrics=request.lyrics,
                          cot="full", seed=831001, abc=None, cfg_scale=1.0, id="num")
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(traj / "abc_tokens.npy", allow_pickle=False)][:8]
    sem_rel = [int(x) for x in np.load(traj / "semantic.npy", allow_pickle=False)][:4]
    phase_box = {"phase": "abc"}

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
                            "K": int(x.shape[-1]),
                            "x": x.detach().reshape(1, -1).to(torch.bfloat16).cpu(),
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
    print("captured", len(captures), "activations", time.time() - t_start, flush=True)

    # -------- per activation diagnostics --------
    rows = []
    first_div = None
    nblk_cache = {}
    total = {"codes": 0, "mismatch": 0, "rot_diff": 0, "scale_diff": 0,
             "mismatch_rot": 0, "mismatch_scale_only": 0, "mismatch_other": 0}
    sim_totals = {"c1_ref_true_div": 0, "c2_exact_rot_only": 0, "c3_exact_rot_true_div": 0,
                  "c4_kernel_with_ref_scale": 0}

    for seq, c in enumerate(captures):
        x = c["x"].cuda()
        K = c["K"]
        nb = K // 128
        # production reference path
        qp, sp = m._quantize_activation(x, h)
        # production fused path
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        # instrumented kernel
        qd = torch.empty((1, K), dtype=torch.int8, device="cuda")
        sd = torch.empty((nb,), dtype=torch.float32, device="cuda")
        rot_f32 = torch.empty((K,), dtype=torch.float32, device="cuda")
        rot_bf16 = torch.empty((K,), dtype=torch.float32, device="cuda")
        amaxk = torch.empty((nb,), dtype=torch.float32, device="cuda")
        diag.quantize_act_h128_dbg(x.reshape(1, K), qd, sd, rot_f32, rot_bf16, amaxk, hc)
        # reference rotation (bf16 matmul) and amax
        rot_ref = m._rotate(x, h).reshape(1, K)
        ref_f = rot_ref.float().reshape(nb, 128)
        amax_ref = ref_f.abs().amax(dim=1)
        sp2 = amax_ref.clamp_min(1e-8) / 127.0

        qd_ok = bool((qd == qf).all().item())
        sd_ok = bool((sd == sf).all().item())
        assert qd_ok and sd_ok, "debug kernel does not reproduce fused path"

        mis = (qp != qf).reshape(-1)
        nm = int(mis.sum().item())
        total["codes"] += K
        total["mismatch"] += nm

        rd = (rot_ref.reshape(-1) .to(torch.float32) != rot_bf16).reshape(-1)
        nrd = int(rd.sum().item())
        total["rot_diff"] += nrd

        sdiff = (sp - sf).abs()
        srel = float((sdiff / sp.clamp_min(1e-30)).max().item()) if nb else 0.0
        nsd = int((sp != sf).sum().item())
        total["scale_diff"] += nsd

        dqp = qp.float() * sp.repeat_interleave(128)
        dqf = qf.float() * sf.repeat_interleave(128)
        deq = float((dqp - dqf).norm() / dqp.norm().clamp_min(1e-30))

        # ---- mechanism classification of code mismatches ----
        if nm:
            mi = np.nonzero(mis.cpu().numpy())[0]
            rdb = rd.cpu().numpy()[mi]
            blk = mi // 128
            sdb = (sp.cpu().numpy() != sf.cpu().numpy())[blk]
            # simulate: ref rotation + kernel scale (how many mismatches disappear?)
            m_rot = int(rdb.sum())
            m_sole_scale = int((~rdb & sdb).sum())
            m_other = int((~rdb & ~sdb).sum())
            total["mismatch_rot"] += m_rot
            total["mismatch_scale_only"] += m_sole_scale
            total["mismatch_other"] += m_other
        else:
            m_rot = m_sole_scale = m_other = 0

        # ---- candidate simulations ----
        # c1: reference scale as TRUE float32 division (amax/127), ref rotation unchanged
        amax_ref_cl = amax_ref.clamp_min(1e-8)
        sp_td = (amax_ref_cl.double() / 127.0).float()
        q_c1 = torch.round(rot_ref.float().reshape(nb, 128).reshape(1, K) / sp_td.repeat_interleave(128)[None, :]).clamp(-127, 127).to(torch.int8)
        c1m = int((q_c1 != qf).sum().item())
        sim_totals["c1_ref_true_div"] += c1m
        # c2: exact double-precision rotation rendered as bf16 (same k), original scalar scale
        rot_ex = (x.double().reshape(nb, 128) @ h.double()).reshape(1, K).to(torch.bfloat16)
        ex_f = rot_ex.float().reshape(nb, 128)
        amax_ex = ex_f.abs().amax(dim=1).clamp_min(1e-8)
        sp_ex = amax_ex / 127.0
        q_c2 = torch.round(ex_f.reshape(1, K) / sp_ex.repeat_interleave(128)[None, :]).clamp(-127, 127).to(torch.int8)
        c2m = int((q_c2 != qf).sum().item())
        sim_totals["c2_exact_rot_only"] += c2m
        # c3: exact rotation + true division scale
        sp_ex_td = (amax_ex.double() / 127.0).float()
        q_c3 = torch.round(ex_f.reshape(1, K) / sp_ex_td.repeat_interleave(128)[None, :]).clamp(-127, 127).to(torch.int8)
        c3m = int((q_c3 != qf).sum().item())
        sim_totals["c3_exact_rot_true_div"] += c3m
        # c4: kernel rotation but ref scale (torch recip semantics)
        q_c4 = torch.round(rot_bf16[None, :] / sp.repeat_interleave(128)[None, :]).clamp(-127, 127).to(torch.int8)
        c4m = int((q_c4 != qp).sum().item())
        sim_totals["c4_kernel_with_ref_scale"] += c4m

        # compare exact-rotation bf16 vs the two rotations
        rot_ex_flat = rot_ex.reshape(-1).float()
        ex_vs_ref = int((rot_ex_flat != rot_ref.reshape(-1).float()).sum().item())
        ex_vs_k = int((rot_ex_flat != rot_bf16).sum().item())

        row = {
            "seq": seq, "key": c["key"], "layer": c["layer"], "alias": c["alias"],
            "phase": c["phase"], "K": K,
            "codes": K, "mismatch": nm,
            "code_agreement": 1.0 - nm / K,
            "code_max_abs_diff": int((qp.to(torch.int16) - qf.to(torch.int16)).abs().max().item()),
            "scale_max_rel_diff": srel,
            "scale_diff_blocks": nsd,
            "scale_max_abs_diff": float(sdiff.max().item()),
            "dequant_relative_l2": deq,
            "rot_bf16_diff": nrd,
            "rot_bf16_diff_frac": nrd / K,
            "amax_diff_blocks": int((amax_ref != amaxk).sum().item()),
            "mismatch_rot": m_rot, "mismatch_scale_only": m_sole_scale, "mismatch_other": m_other,
            "sim_c1_mismatch": c1m, "sim_c2_mismatch": c2m,
            "sim_c3_mismatch": c3m, "sim_c4_mismatch": c4m,
            "exact_vs_ref_diff": ex_vs_ref, "exact_vs_kernel_diff": ex_vs_k,
        }
        rows.append(row)

        if first_div is None and nm > 0:
            mi = int(np.nonzero(mis.cpu().numpy())[0][0])
            b = mi // 128
            xbits = c["x"].reshape(-1).view(torch.int16).numpy().view(np.uint16)
            first_div = {
                "schema": "yue2-qual-v15-int8-first-divergence/1",
                "capture_seq": seq, "key": c["key"], "layer": c["layer"],
                "alias": c["alias"], "phase": c["phase"], "K": K,
                "flat_index": mi, "block_index": b,
                "offset_in_block": mi % 128,
                "x_bf16_u16": [int(v) for v in xbits],
                "x_float": [float(v) for v in c["x"].reshape(-1).float().cpu().numpy()],
                "reference": {
                    "code": int(qp.reshape(-1)[mi].item()),
                    "rot_bf16": float(rot_ref.reshape(-1)[mi].float().item()),
                    "scale": float(sp[b].item()),
                    "amax": float(amax_ref[b].item()),
                },
                "fused": {
                    "code": int(qf.reshape(-1)[mi].item()),
                    "rot_f32_pre_bf16": float(rot_f32[mi].item()),
                    "rot_bf16": float(rot_bf16[mi].item()),
                    "scale": float(sf[b].item()),
                    "amax": float(amaxk[b].item()),
                },
                "block_ref_rot_bf16": [float(v) for v in rot_ref.reshape(-1)[b*128:(b+1)*128].float().cpu().numpy()],
                "block_fused_rot_bf16": [float(v) for v in rot_bf16[b*128:(b+1)*128].cpu().numpy()],
                "block_ref_rot_f32_full": None,
            }
            np.save(OUT / "first_divergence_input.npy", c["x"].reshape(-1).view(torch.int16).numpy().view(np.uint16))
            # also save the whole block for a compact reproducer
            np.save(OUT / "first_divergence_block.npy", c["x"].reshape(-1)[b*128:(b+1)*128].view(torch.int16).numpy().view(np.uint16))
            print("first divergence at seq", seq, c["key"], "flat", mi, flush=True)

        if seq % 200 == 0:
            print("seq", seq, "t", round(time.time() - t_start, 1), flush=True)

    # write per-activation jsonl
    with (OUT / "per_activation.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "schema": "yue2-qual-v15-int8-mechanism-summary/1",
        "captures": len(captures), "total": total, "sim_totals": sim_totals,
        "first_divergence_seq": first_div["capture_seq"] if first_div else None,
    }
    (OUT / "mechanism_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if first_div is not None:
        (OUT / "first_divergence_raw.json").write_text(json.dumps(first_div, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
