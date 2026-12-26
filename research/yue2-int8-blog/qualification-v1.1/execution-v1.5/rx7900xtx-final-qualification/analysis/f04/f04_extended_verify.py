#!/usr/bin/env python3
"""F04 extended verification: other requests (zh/en, short/long) + edge/random probes.

Reference = corrected exact definition (patched int8_h128._quantize_activation).
Also evaluates the old (v1.4) reference locally for the before/after record.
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
TRAJ_ROOT = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B")
SLOTS = ["B_p031_c0", "B_p022_c0", "B_p120_c0", "B_p101_c0"]  # zh-short, zh-long, en-short, en-long
LABELS = {"B_p031_c0": "zh_short", "B_p022_c0": "zh_long",
          "B_p120_c0": "en_short", "B_p101_c0": "en_long"}


def old_quantize_activation(x, h, m):
    rotated = m._rotate(x.to(torch.bfloat16), h)
    blocks = rotated.view(1, -1, h.shape[0])
    scale = m._activation_scale(blocks.float().abs().amax(dim=2, keepdim=True))
    q = torch.round(blocks.float() / scale).clamp(-127, 127).to(torch.int8)
    return q.view(1, -1), scale.view(-1).float()


def compare(q, s, qf, sf):
    cm = int((q != qf).sum())
    dq = q.float() * s.repeat_interleave(128)
    dk = qf.float() * sf.repeat_interleave(128)
    return {"code_mismatch": cm,
            "code_agreement": 1.0 - cm / q.numel(),
            "code_max_abs_diff": int((q.to(torch.int16) - qf.to(torch.int16)).abs().max()),
            "scale_max_rel_diff": float(((s - sf).abs() / s.clamp_min(1e-30)).max()),
            "dequant_relative_l2": float((dq - dk).norm() / dq.norm().clamp_min(1e-30))}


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
    rt = Yue2Runtime.from_paths(Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b"),
                                Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy"),
                                torch.device("cuda"))
    model = rt.model
    h = m.hadamard(128, device="cuda")
    tokenizer = YuE2TextTokenizer(Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B") / "qwen.tiktoken")

    traj_out = []
    grand = {"codes": 0, "mismatch_corr": 0, "mismatch_old": 0,
             "scale_max_rel_diff_corr": 0.0, "scale_max_rel_diff_old": 0.0,
             "dequant_relative_l2_max_corr": 0.0, "dequant_relative_l2_max_old": 0.0,
             "code_max_abs_diff_corr": 0, "code_max_abs_diff_old": 0}
    for slot in SLOTS:
        traj = TRAJ_ROOT / slot
        request = SongRequest(**json.loads((traj / "request.json").read_text()))
        request = SongRequest(style=request.style, lyrics=request.lyrics, cot="full",
                              seed=831001, abc=None, cfg_scale=1.0, id="num_" + slot)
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
                            captures.append({"key": key, "K": int(x.shape[-1]),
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
        mm_detail = []
        tr = {"slot": slot, "label": LABELS[slot], "calls": len(captures),
              "codes": 0, "mismatch_corr": 0, "mismatch_old": 0,
              "scale_max_rel_diff_corr": 0.0, "scale_max_rel_diff_old": 0.0,
              "dequant_relative_l2_max_corr": 0.0, "dequant_relative_l2_max_old": 0.0,
              "code_max_abs_diff_corr": 0, "code_max_abs_diff_old": 0}
        for ci, c in enumerate(captures):
            x = c["x"].cuda()
            qc, sc = m._quantize_activation(x, h)          # corrected (patched)
            qo, so = old_quantize_activation(x, h, m)      # old v1.4 reference (local)
            qf, sf = m._quantize_activation_fused(x, h, m._module)
            r_c = compare(qc, sc, qf, sf)
            r_o = compare(qo, so, qf, sf)
            tr["codes"] += x.numel()
            tr["mismatch_corr"] += r_c["code_mismatch"]; tr["mismatch_old"] += r_o["code_mismatch"]
            tr["scale_max_rel_diff_corr"] = max(tr["scale_max_rel_diff_corr"], r_c["scale_max_rel_diff"])
            tr["scale_max_rel_diff_old"] = max(tr["scale_max_rel_diff_old"], r_o["scale_max_rel_diff"])
            tr["dequant_relative_l2_max_corr"] = max(tr["dequant_relative_l2_max_corr"], r_c["dequant_relative_l2"])
            tr["dequant_relative_l2_max_old"] = max(tr["dequant_relative_l2_max_old"], r_o["dequant_relative_l2"])
            tr["code_max_abs_diff_corr"] = max(tr["code_max_abs_diff_corr"], r_c["code_max_abs_diff"])
            tr["code_max_abs_diff_old"] = max(tr["code_max_abs_diff_old"], r_o["code_max_abs_diff"])
            if r_c["code_mismatch"] > 0:
                dq = qc.float() * sc.repeat_interleave(128)
                dk = qf.float() * sf.repeat_interleave(128)
                deq_act = float((dq - dk).norm() / dq.norm().clamp_min(1e-30))
                mi = torch.nonzero(qc.reshape(-1) != qf.reshape(-1)).flatten().cpu().numpy()
                for ii in mi:
                    bi = int(ii) // 128
                    mm_detail.append({"slot": slot, "capture_seq": ci, "key": c["key"], "K": int(x.shape[-1]),
                                      "flat_index": int(ii), "block": bi,
                                      "qc": int(qc.reshape(-1)[ii]), "qf": int(qf.reshape(-1)[ii]),
                                      "sc": float(sc[bi]), "sf": float(sf[bi]),
                                      "rot_exact_bf16": float((x.double().reshape(1,-1,128) @ h.double()).reshape(-1)[ii].to(torch.bfloat16)),
                                      "q_old_at": int(qo.reshape(-1)[ii]), "deq_activation": deq_act})
                np.save(OUT / f"extended_mismatch_input_{slot}_{ci}.npy", c["x"].reshape(-1).view(torch.int16).numpy().view(np.uint16))
        np.savez(OUT / f"extended_captured_{slot}.npz",
                 x_u16=np.concatenate([c["x"].reshape(-1).view(torch.int16).numpy().view(np.uint16) for c in captures]),
                 K=np.array([c["K"] for c in captures], dtype=np.int32),
                 key=np.array([c["key"] for c in captures]))
        tr["corrected_mismatch_detail"] = mm_detail
        traj_out.append(tr)
        (OUT / "extended_verify_partial.json").write_text(json.dumps({"trajectories": traj_out, "trajectory_total": grand}, indent=1))
        for k in ("codes", "mismatch_corr", "mismatch_old"):
            grand[k] += tr[k]
        for k in ("scale_max_rel_diff_corr", "scale_max_rel_diff_old",
                  "dequant_relative_l2_max_corr", "dequant_relative_l2_max_old"):
            grand[k] = max(grand[k], tr[k])
        for k in ("code_max_abs_diff_corr", "code_max_abs_diff_old"):
            grand[k] = max(grand[k], tr[k])
        print("traj", slot, LABELS[slot], tr["calls"], "codes", tr["codes"],
              "corr_mis", tr["mismatch_corr"], "old_mis", tr["mismatch_old"],
              round(time.time() - t0, 1), flush=True)

    # ---- edge / random boundary probes ----
    torch.manual_seed(20261227)
    edge = {
        "zeros_2048": torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16),
        "zeros_6144": torch.zeros((1, 6144), device="cuda", dtype=torch.bfloat16),
        "nearzero": torch.full((1, 6144), 1e-12, device="cuda", dtype=torch.bfloat16),
        "tiny_below_eps": torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 1e-9,
        "threshold_below": torch.full((1, 2048), 1e-8 * 0.99, device="cuda", dtype=torch.bfloat16),
        "threshold_above": torch.full((1, 6144), 1e-8 * 1.01, device="cuda", dtype=torch.bfloat16),
        "negative_extreme": torch.full((1, 6144), -100.0, device="cuda", dtype=torch.bfloat16),
        "positive_extreme": torch.full((1, 2048), 100.0, device="cuda", dtype=torch.bfloat16),
        "extreme_1e4": torch.full((1, 2048), 1e4, device="cuda", dtype=torch.bfloat16),
        "common": torch.randn((1, 6144), device="cuda", dtype=torch.bfloat16),
        "values_near_scale_threshold": torch.linspace(-0.2, 0.2, 2048, device="cuda",
                                                       dtype=torch.bfloat16).reshape(1, -1),
        "all_ones_2048": torch.ones((1, 2048), device="cuda", dtype=torch.bfloat16),
        "alternating_2048": (torch.arange(2048, device="cuda") % 2 * 2 - 1).to(torch.bfloat16).reshape(1, -1),
        "sparse_one_2048": torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16).index_fill_(1, torch.tensor([0], device="cuda"), 1.0),
        "uniform_pos_2048": torch.rand((1, 2048), device="cuda", dtype=torch.bfloat16),
    }
    for s in (1e-3, 1e-2, 1e-1, 1.0, 5.0, 50.0, 500.0):
        edge[f"randn_2048_s{s:g}"] = (torch.randn((1, 2048), device="cuda") * s).to(torch.bfloat16)
        edge[f"randn_6144_s{s:g}"] = (torch.randn((1, 6144), device="cuda") * s).to(torch.bfloat16)
    for i in range(12):
        edge[f"randn_2048_seed{i}"] = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
        edge[f"randn_6144_seed{i}"] = torch.randn((1, 6144), device="cuda", dtype=torch.bfloat16)

    # near-half rounding boundary stress: pick random vectors whose quantised quotient
    # comes closest to a .5 tie under the corrected reference.
    cand = []
    for s in (0.05, 0.5, 2.0, 20.0):
        for j in range(12):
            x = (torch.randn((1, 2048), device="cuda") * s).to(torch.bfloat16)
            xb = x.view(1, 16, 128).double()
            rot = (xb @ h.double()).view(1, 2048).to(torch.bfloat16).float()
            amax = rot.view(1, 16, 128).abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
            sc = (amax.double() / 127.0).float()
            qd = rot.view(1, 16, 128) / sc
            frac = qd - torch.floor(qd)
            dist = (frac - 0.5).abs().min().item()
            cand.append((dist, x))
    cand.sort(key=lambda z: z[0])
    for i, (dist, x) in enumerate(cand[:10]):
        edge[f"near_tie_{i}_d{dist:.3e}"] = x
    near_tie_dists = [float(d) for d, _ in cand[:10]]

    edge_out = {}
    for name, x in edge.items():
        qc, sc = m._quantize_activation(x, h)
        qo, so = old_quantize_activation(x, h, m)
        qf, sf = m._quantize_activation_fused(x, h, m._module)
        rc = compare(qc, sc, qf, sf)
        ro = compare(qo, so, qf, sf)
        edge_out[name] = {"corrected": rc, "old": ro,
                          "finite": bool(torch.isfinite(sf).all()),
                          "scale_positive": bool((sf > 0).all())}
    e_tot = {"corrected_mismatch": sum(v["corrected"]["code_mismatch"] for v in edge_out.values()),
             "old_mismatch": sum(v["old"]["code_mismatch"] for v in edge_out.values()),
             "corrected_deq_max": max(v["corrected"]["dequant_relative_l2"] for v in edge_out.values()),
             "old_deq_max": max(v["old"]["dequant_relative_l2"] for v in edge_out.values()),
             "corrected_scale_rel_max": max(v["corrected"]["scale_max_rel_diff"] for v in edge_out.values()),
             "old_scale_rel_max": max(v["old"]["scale_max_rel_diff"] for v in edge_out.values()),
             "all_finite": all(v["finite"] for v in edge_out.values()),
             "all_scale_positive": all(v["scale_positive"] for v in edge_out.values())}

    out = {"schema": "yue2-qual-v15-f04-extended-verify/1",
           "reference": "corrected exact reference (patched int8_h128._quantize_activation)",
           "trajectories": traj_out, "trajectory_total": grand,
           "edge_count": len(edge_out), "edge_total": e_tot,
           "near_tie_min_half_distance": near_tie_dists,
           "edge": edge_out, "elapsed_s": round(time.time() - t0, 1)}
    (OUT / "extended_verify.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"trajectory_total": grand, "edge_total": e_tot,
                      "elapsed_s": out["elapsed_s"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
