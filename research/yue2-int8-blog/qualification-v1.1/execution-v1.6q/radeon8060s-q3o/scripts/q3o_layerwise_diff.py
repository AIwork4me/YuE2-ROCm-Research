#!/usr/bin/env python3
"""Layer-wise GPU(bf16, gfx1151) vs CPU(fp32) numerical diff of the REAL audio tower on the REAL song.

For every stage the SAME input is fed to the GPU (bf16, MIOpen/hipBLAS/SDPA as dispatched) and to a CPU
fp32 reference copy of the tower; the outputs are compared (max_abs, mean_abs, rel_l2, cosine). The input
for stage N+1 is always the GPU output of stage N (so errors do not compound across stages; each stage's
error is its own). Stages: conv1, gelu, conv2, gelu, conv3, conv_out, pos+mask-select, then every encoder
layer (and inside the first diverging layer: q/k/v/out projections, SDPA, fc1/act/fc2), ln_post, proj1,
act, proj2. Also: conv chain with MIOpen disabled (aten native path), and SDPA with each forced backend.
Writes LAYERWISE_DIFF.json + LAYERWISE_DIFF.csv. Observation only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def stats(g, c):
    g = g.detach().float().cpu().flatten(); c = c.detach().float().cpu().flatten()
    if g.shape != c.shape:
        return {"shape_mismatch": [list(g.shape), list(c.shape)]}
    d = g - c
    cn = float(c.norm()); gn = float(g.norm())
    return {"max_abs": float(d.abs().max()), "mean_abs": float(d.abs().mean()), "rel_l2": (float(d.norm()) / cn) if cn else None,
            "cosine": (float(g @ c) / (gn * cn)) if gn and cn else None, "ref_abs_max": float(c.abs().max()), "gpu_finite": bool(math.isfinite(float(g.abs().max())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsb-root", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--slot", default="B_p020_c1"); ap.add_argument("--out", required=True)
    ap.add_argument("--conv-chunksize", type=int, default=500); ap.add_argument("--layers", type=int, default=4, help="encoder layers to diff individually")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.nn.functional as F
    import q3o_gfx1151_castfix as castfix
    castfix.install(str(out / "GFX1151_CAST_FIX_RECEIPT.json"))
    import q3o_audio_tower_probe as probe
    root = Path(a.wsb_root).resolve()
    model_dir = root / json.loads((root / "configs/evaluation_assets.json").read_text())["models"]["q3o"]["path"]
    loaded = probe.load_audio_tower(model_dir, "cuda", "sdpa")
    tower, cfg = loaded["tower"], loaded["cfg"]
    tower.conv_chunksize = a.conv_chunksize
    # CPU fp32 reference copy (same bytes)
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
    ref = Qwen3OmniMoeAudioEncoder(cfg)
    ref.load_state_dict({k: v.detach().cpu() for k, v in tower.state_dict().items()}, strict=True)
    ref = ref.to("cpu", torch.float32).eval(); ref.requires_grad_(False); ref.conv_chunksize = a.conv_chunksize
    rows = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    import re
    m = re.fullmatch(r"B_p(\d+)_c(\d+)", a.slot)
    row = next(r for r in rows if int(r["prompt_index"]) == int(m.group(1)) and int(r["candidate_index"]) == int(m.group(2)))
    fi = probe.build_frozen_input(root, row)
    pp = probe.engine_preprocess(fi["inp"], fi["processor"], None)
    batch = pp["batch"]
    fam = batch["feature_attention_mask"]
    fl = torch.sum(fam, dim=1)
    feats = batch["input_features"].permute(0, 2, 1)[fam.bool()].permute(1, 0).to(torch.bfloat16)  # CPU bf16 (frozen dtype)
    R = {"schema": "yue2-v16q-layerwise-diff/1", "slot": a.slot, "conv_chunksize": a.conv_chunksize, "input_samples": pp["input_samples"], "feature_lens": fl.tolist(), "stages": []}

    def stage(name, gpu_fn, cpu_fn, x_gpu, x_cpu):
        torch.cuda.synchronize(); t0 = time.perf_counter(); g = gpu_fn(x_gpu); torch.cuda.synchronize(); tg = time.perf_counter() - t0
        t0 = time.perf_counter(); c = cpu_fn(x_cpu); tc = time.perf_counter() - t0
        s = stats(g, c); s.update({"stage": name, "in_shape": list(x_gpu.shape), "out_shape": list(g.shape), "gpu_s": round(tg, 4), "cpu_s": round(tc, 4)})
        R["stages"].append(s); print(f"{name:26} rel_l2={s.get('rel_l2'):.3e} max_abs={s.get('max_abs'):.3e} cos={s.get('cosine'):.6f} gpu={tg*1e3:.1f}ms cpu={tc*1e3:.1f}ms", flush=True)
        return g, c

    # ---- preamble (shapes) exactly as the official forward; done on GPU with the cast fix ----
    flg = fl.cuda()
    with torch.inference_mode():
        chunk_num = torch.ceil(flg / (tower.n_window * 2)).long()
        chunk_lengths = torch.tensor([tower.n_window * 2] * chunk_num.sum(), dtype=torch.long, device=flg.device)
        tail = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail] = flg % (tower.n_window * 2); chunk_lengths[chunk_lengths == 0] = tower.n_window * 2
        chunk_list = feats.cuda().T.split(chunk_lengths.tolist(), dim=0)
        padded = torch.nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2).unsqueeze(1)  # (122,1,128,100) bf16 GPU
        fac = tower._get_feat_extract_output_lengths(chunk_lengths) if hasattr(tower, "_get_feat_extract_output_lengths") else None
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths as gfol
        fac = gfol(chunk_lengths)
        mask_gpu = torch.nn.utils.rnn.pad_sequence([torch.ones(int(n), dtype=torch.bool, device=padded.device) for n in fac.tolist()], batch_first=True)
    R["preamble"] = {"chunk_num": int(chunk_num), "chunk_lengths_tail": chunk_lengths.tolist()[-3:], "after_cnn_per_chunk": sorted(set(fac.tolist())), "frames_after_cnn": int(sum(fac.tolist())), "padded_shape": list(padded.shape), "mask_sum": int(mask_gpu.sum())}
    padded_cpu = padded.cpu().float()
    # ---- conv chain, stage by stage (same input each stage) ----
    def conv_stage(mod_g, mod_c, x_g, x_c):
        return mod_g(x_g), mod_c(x_c)
    g1, c1 = stage("conv2d1", lambda x: tower.conv2d1(x), lambda x: ref.conv2d1(x), padded, padded_cpu)
    g1g, c1g = stage("gelu1", lambda x: F.gelu(x), lambda x: F.gelu(x), g1, c1)
    g2, c2 = stage("conv2d2", lambda x: tower.conv2d2(x), lambda x: ref.conv2d2(x), g1g, c1g)
    g2g, c2g = stage("gelu2", lambda x: F.gelu(x), lambda x: F.gelu(x), g2, c2)
    g3, c3 = stage("conv2d3", lambda x: tower.conv2d3(x), lambda x: ref.conv2d3(x), g2g, c2g)
    g3g, c3g = stage("gelu3", lambda x: F.gelu(x), lambda x: F.gelu(x), g3, c3)
    def conv_out(t, x):
        b, c, f, tt = x.size(); return t.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, tt, c * f))
    g4, c4 = stage("conv_out", lambda x: conv_out(tower, x), lambda x: conv_out(ref, x), g3g, c3g)
    # pos + mask select
    pos_g = tower.positional_embedding.positional_embedding[: g4.shape[1], :].unsqueeze(0).to(g4.dtype)
    pos_c = ref.positional_embedding.positional_embedding[: c4.shape[1], :].unsqueeze(0)
    g5 = (g4 + pos_g)[mask_gpu]; c5 = (c4 + pos_c)[mask_gpu.cpu()]
    s = stats(g5, c5); s.update({"stage": "pos+mask_select", "in_shape": list(g4.shape), "out_shape": list(g5.shape)}); R["stages"].append(s)
    print(f"{'pos+mask_select':26} rel_l2={s['rel_l2']:.3e} out={list(g5.shape)}", flush=True)
    # cu_seqlens as official
    aftercnn = gfol(flg); cu = [0]; window = mask_gpu.shape[-1] * (tower.n_window_infer // (tower.n_window * 2))
    for cnn_len in aftercnn.tolist():
        cu += [window] * (cnn_len // window); rem = cnn_len % window
        if rem: cu += [rem]
    cu_g = torch.tensor(cu, device=flg.device).cumsum(-1, dtype=torch.int32); cu_c = cu_g.cpu()
    # ---- encoder layers: feed GPU's previous output to both ----
    hg, hc_in = g5, g5.cpu().float()
    first_bad = None
    for i in range(cfg.encoder_layers):
        with torch.inference_mode():
            torch.cuda.synchronize(); t0 = time.perf_counter(); og = tower.layers[i](hg, cu_g)[0]; torch.cuda.synchronize(); tg = time.perf_counter() - t0
            t0 = time.perf_counter(); oc = ref.layers[i](hc_in, cu_c)[0]; tc = time.perf_counter() - t0
        s = stats(og, oc); s.update({"stage": f"layer{i:02d}", "in_shape": list(hg.shape), "out_shape": list(og.shape), "gpu_s": round(tg, 4), "cpu_s": round(tc, 4)}); R["stages"].append(s)
        if i < a.layers or (s["rel_l2"] or 0) > 0.05:
            print(f"layer{i:02d}                   rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e} cos={s['cosine']:.6f}", flush=True)
        if first_bad is None and (s["rel_l2"] or 0) > 0.05:
            first_bad = i
        hg = og; hc_in = og.cpu().float()
    R["first_layer_rel_l2_over_5pct"] = first_bad
    # ---- inside layer 0 (and the first bad layer if any): sub-modules ----
    for li in sorted({0, first_bad if first_bad is not None else 0}):
        xg = (g5 if li == 0 else None)
        if xg is None:
            # recompute GPU input to that layer
            h = g5
            with torch.inference_mode():
                for j in range(li): h = tower.layers[j](h, cu_g)[0]
            xg = h
        xc = xg.cpu().float()
        lg, lc = tower.layers[li], ref.layers[li]
        ng = lg.self_attn_layer_norm(xg); nc = lc.self_attn_layer_norm(xc)
        s = stats(ng, nc); s.update({"stage": f"layer{li:02d}.self_attn_layer_norm"}); R["stages"].append(s); print(f"{f'layer{li:02d}.self_attn_layer_norm':26} rel_l2={s['rel_l2']:.3e}", flush=True)
        nc2 = ng.cpu().float()
        qg, kg, vg = lg.self_attn.q_proj(ng), lg.self_attn.k_proj(ng), lg.self_attn.v_proj(ng)
        qc, kc, vc = lc.self_attn.q_proj(nc2), lc.self_attn.k_proj(nc2), lc.self_attn.v_proj(nc2)
        for nm, gg, cc in (("q_proj", qg, qc), ("k_proj", kg, kc), ("v_proj", vg, vc)):
            s = stats(gg, cc); s.update({"stage": f"layer{li:02d}.{nm}"}); R["stages"].append(s); print(f"{f'layer{li:02d}.{nm}':26} rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e}", flush=True)
        # SDPA with official shapes
        sl = lg.self_attn
        Q = qg.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0); K = kg.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0); V = vg.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0)
        Qc = qc.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0); Kc = kc.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0); Vc = vc.reshape(-1, sl.num_heads, sl.head_dim).transpose(0, 1).unsqueeze(0)
        torch.cuda.synchronize(); t0 = time.perf_counter(); Ag = F.scaled_dot_product_attention(Q, K, V, scale=sl.scaling, is_causal=False); torch.cuda.synchronize(); tg = time.perf_counter() - t0
        t0 = time.perf_counter(); Ac = F.scaled_dot_product_attention(Qc, Kc, Vc, scale=sl.scaling, is_causal=False); tc = time.perf_counter() - t0
        s = stats(Ag, Ac); s.update({"stage": f"layer{li:02d}.sdpa_default", "gpu_s": round(tg, 4), "cpu_s": round(tc, 4), "q_shape": list(Q.shape)}); R["stages"].append(s)
        print(f"{f'layer{li:02d}.sdpa_default':26} rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e} cos={s['cosine']:.6f} gpu={tg*1e3:.1f}ms", flush=True)
        # forced SDPA backends on the same q/k/v
        from torch.nn.attention import SDPBackend, sdpa_kernel
        import contextlib
        R.setdefault("sdpa_backends", [])
        for b in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION):
            e = {"layer": li, "backend": b.name}
            try:
                with sdpa_kernel([b]):
                    torch.cuda.synchronize(); t0 = time.perf_counter(); Ab = F.scaled_dot_product_attention(Q, K, V, scale=sl.scaling, is_causal=False); torch.cuda.synchronize(); tb = time.perf_counter() - t0
                ss = stats(Ab, Ac); e.update({"ok": True, "wall_s": round(tb, 4), **ss})
            except Exception as exc:  # noqa: BLE001
                e.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})
            R["sdpa_backends"].append(e); print(f"   sdpa {b.name:20} ok={e['ok']} rel_l2={e.get('rel_l2')} {e.get('error','')}", flush=True)
        # out_proj on the same sdpa output
        og = sl.out_proj(Ag.reshape(-1, sl.embed_dim).contiguous()); oc = lc.self_attn.out_proj(Ac.reshape(-1, sl.embed_dim).contiguous())
        s = stats(og, oc); s.update({"stage": f"layer{li:02d}.out_proj"}); R["stages"].append(s)
        # FFN
        f1g, f1c = lg.fc1(ng), lc.fc1(nc2)
        s = stats(f1g, f1c); s.update({"stage": f"layer{li:02d}.fc1"}); R["stages"].append(s); print(f"{f'layer{li:02d}.fc1':26} rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e}", flush=True)
        a1g, a1c = lg.activation_fn(f1g), lc.activation_fn(f1c)
        s = stats(a1g, a1c); s.update({"stage": f"layer{li:02d}.activation_fn"}); R["stages"].append(s)
        f2g, f2c = lg.fc2(a1g), lc.fc2(a1c)
        s = stats(f2g, f2c); s.update({"stage": f"layer{li:02d}.fc2"}); R["stages"].append(s); print(f"{f'layer{li:02d}.fc2':26} rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e}", flush=True)
    # ---- MIOpen disabled: conv chain via the aten native path ----
    torch.backends.cudnn.enabled = False  # (already off via the cast fix; bf16 native path is the shipped one)
    try:
        with torch.inference_mode():
            x = padded; t0 = time.perf_counter()
            x = F.gelu(tower.conv2d1(x)); x = F.gelu(tower.conv2d2(x)); x = F.gelu(tower.conv2d3(x)); x = conv_out(tower, x); torch.cuda.synchronize(); tn = time.perf_counter() - t0
        xc = padded_cpu; xcr = F.gelu(ref.conv2d1(xc)); xcr = F.gelu(ref.conv2d2(xcr)); xcr = F.gelu(ref.conv2d3(xcr)); xcr = conv_out(ref, xcr)
        s = stats(x, xcr); s.update({"stage": "conv_chain_miopen_DISABLED", "gpu_s": round(tn, 4)}); R["stages"].append(s); R["conv_chain_miopen_disabled"] = s
        print(f"conv_chain miopen DISABLED: rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e} gpu={tn:.2f}s", flush=True)
    finally:
        torch.backends.cudnn.enabled = True
    # ---- chunked conv chain (invariance): GPU bf16 chunksize 500 vs N ----
    R["chunk_invariance"] = []
    base = None
    for cs in (a.conv_chunksize, 128, 64, 32, 16, 8):
        with torch.inference_mode():
            outs = []; t0 = time.perf_counter()
            for ch in padded.split(cs, dim=0):
                y = ch
                for cm in (tower.conv2d1, tower.conv2d2, tower.conv2d3):
                    y = F.gelu(cm(y))
                outs.append(y)
            y = torch.cat(outs, 0); y = conv_out(tower, y); torch.cuda.synchronize(); tt = time.perf_counter() - t0
        if base is None: base = y
        s = stats(y, base); R["chunk_invariance"].append({"chunksize": cs, "wall_s": round(tt, 4), "vs_first_max_abs": s["max_abs"], "vs_first_rel_l2": s["rel_l2"]})
        print(f"chunksize {cs:4}: wall={tt:.3f}s vs cs{a.conv_chunksize}: max_abs={s['max_abs']:.3e} rel_l2={s['rel_l2']:.3e}", flush=True)
    (out / "LAYERWISE_DIFF.json").write_text(json.dumps(R, indent=1, default=str))
    with open(out / "LAYERWISE_DIFF.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["stage", "in_shape", "out_shape", "max_abs", "mean_abs", "rel_l2", "cosine", "ref_abs_max", "gpu_s", "cpu_s"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(R["stages"])
    print("LAYERWISE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
