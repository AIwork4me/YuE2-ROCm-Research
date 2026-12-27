#!/usr/bin/env python3
"""Convolution backend x chunk-size numerics matrix for the REAL audio-tower convs on gfx1151 (B_p020_c1).

Uses the real frozen weights (conv2d1/2/3, conv_out), the REAL input built by the frozen WildSongBench
preprocessing path ((122,1,128,100) bf16) and a CPU fp32 reference chain. Every variant computes the
same chain conv1 -> gelu -> conv2 -> gelu -> conv3 -> conv_out:
  (a) natural chain (each stage feeds the next)      -> the error the model would actually see
  (b) per-conv isolated (CPU reference intermediate) -> each conv's own error
Variants (in-process): miopen_bf16 (current MIOPEN_FIND_MODE), nomiopen_bf16 (torch.backends.cudnn.enabled
= False -> aten native path), miopen_f32 (fp32 in/out via MIOpen), nomiopen_f32, unfold_matmul_bf16 and
unfold_matmul_f32 (explicit im2col + matmul; no MIOpen). Chunk sizes: 500,128,64,32,16,8 (start small in
the wrapper to avoid OOM). Actual dispatch is confirmed by timing + the cudnn flag + (optional) MIOpen log.
Outputs MIOPEN_BACKEND_NUMERICS.csv, AUDIO_CONV_CHUNK_COMPARISON.csv, CONV_MATRIX.json."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def st(g, c):
    g = g.detach().float().cpu().flatten(); c = c.detach().float().cpu().flatten()
    d = g - c
    return {"max_abs": float(d.abs().max()), "mean_abs": float(d.abs().mean()), "rel_l2": float(d.norm() / c.norm()) if float(c.norm()) else None,
            "cosine": float(g @ c) / (float(g.norm()) * float(c.norm()))}


def unfold_matmul_conv(x, w, b, stride=2, padding=1):
    import torch
    k = w.shape[-1]; cout, cin = w.shape[0], w.shape[1]
    B, C, H, W = x.shape
    Ho = (H + 2 * padding - k) // stride + 1; Wo = (W + 2 * padding - k) // stride + 1
    u = torch.nn.functional.unfold(x, k, padding=padding, stride=stride)          # (B, C*k*k, L)
    y = (w.reshape(cout, -1) @ u)                                                  # (B, cout, L) via batched matmul
    if b is not None:
        y = y + b.reshape(1, -1, 1)
    return y.reshape(B, cout, Ho, Wo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsb-root", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--slot", default="B_p020_c1"); ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="miopen_bf16,nomiopen_bf16,miopen_f32,nomiopen_f32,unfold_matmul_bf16,unfold_matmul_f32")
    ap.add_argument("--chunks", default="500,128,64,32,16,8")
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
    tower = loaded["tower"]
    import re
    rows = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()]
    m = re.fullmatch(r"B_p(\d+)_c(\d+)", a.slot)
    row = next(r for r in rows if int(r["prompt_index"]) == int(m.group(1)) and int(r["candidate_index"]) == int(m.group(2)))
    fi = probe.build_frozen_input(root, row); pp = probe.engine_preprocess(fi["inp"], fi["processor"], None)
    batch = pp["batch"]; fam = batch["feature_attention_mask"]
    feats = batch["input_features"].permute(0, 2, 1)[fam.bool()].permute(1, 0).to(torch.bfloat16)
    flg = torch.sum(fam, dim=1).cuda()
    with torch.inference_mode():
        chunk_num = torch.ceil(flg / (tower.n_window * 2)).long()
        cl = torch.tensor([tower.n_window * 2] * chunk_num.sum(), dtype=torch.long, device=flg.device)
        tail = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]; cl[tail] = flg % (tower.n_window * 2); cl[cl == 0] = tower.n_window * 2
        padded = torch.nn.utils.rnn.pad_sequence(feats.cuda().T.split(cl.tolist(), dim=0), batch_first=True).transpose(1, 2).unsqueeze(1).contiguous()
    W = [(tower.conv2d1.weight.detach(), tower.conv2d1.bias.detach()), (tower.conv2d2.weight.detach(), tower.conv2d2.bias.detach()), (tower.conv2d3.weight.detach(), tower.conv2d3.bias.detach())]
    Wc = [(w.detach().float().cpu(), b.detach().float().cpu()) for w, b in W]
    Wco = tower.conv_out.weight.detach().float().cpu()
    padded_c = padded.cpu().float()
    # CPU fp32 reference chain + intermediates
    with torch.inference_mode():
        r1 = F.conv2d(padded_c, Wc[0][0], Wc[0][1], stride=2, padding=1); r1g = F.gelu(r1)
        r2 = F.conv2d(r1g, Wc[1][0], Wc[1][1], stride=2, padding=1); r2g = F.gelu(r2)
        r3 = F.conv2d(r2g, Wc[2][0], Wc[2][1], stride=2, padding=1); r3g = F.gelu(r3)
        b, c, f, t = r3g.size(); ref_chain = F.linear(r3g.permute(0, 3, 1, 2).contiguous().view(b, t, c * f), Wco)
    ref_inputs = [padded_c, r1g, r2g]   # the real input each conv sees
    R = {"schema": "yue2-v16q-conv-matrix/1", "slot": a.slot, "input_shape": list(padded.shape), "miopen_find_mode_env": __import__("os").environ.get("MIOPEN_FIND_MODE"),
         "conv_shapes": {"conv2d1": list(W[0][0].shape), "conv2d2": list(W[1][0].shape), "conv2d3": list(W[2][0].shape), "conv_out": list(Wco.shape)},
         "cudnn_version_miopen": torch.backends.cudnn.version(), "variants": [], "chunk_sweep": []}
    rows_num, rows_chunk = [], []

    def make_conv(variant, i):
        w, bb = W[i]; wc, bc = Wc[i]
        if variant == "miopen_bf16":
            return lambda x, cs: [F.conv2d(c, w, bb, stride=2, padding=1) for c in x.split(cs, dim=0)]
        if variant == "nomiopen_bf16":
            return lambda x, cs: [_no_miopen(F.conv2d, c, w, bb, stride=2, padding=1) for c in x.split(cs, dim=0)]
        if variant == "miopen_f32":
            return lambda x, cs: [F.conv2d(c.float(), wc.cuda(), bc.cuda(), stride=2, padding=1).to(torch.bfloat16) for c in x.split(cs, dim=0)]
        if variant == "nomiopen_f32":
            return lambda x, cs: [_no_miopen(F.conv2d, c.float(), wc.cuda(), bc.cuda(), stride=2, padding=1).to(torch.bfloat16) for c in x.split(cs, dim=0)]
        if variant == "unfold_matmul_bf16":
            return lambda x, cs: [unfold_matmul_conv(c, w, bb) for c in x.split(cs, dim=0)]
        if variant == "unfold_matmul_f32":
            return lambda x, cs: [unfold_matmul_conv(c.float(), wc.cuda(), bc.cuda()).to(torch.bfloat16) for c in x.split(cs, dim=0)]
        raise ValueError(variant)

    def _no_miopen(fn, *args, **kw):
        prev = torch.backends.cudnn.enabled; torch.backends.cudnn.enabled = False
        try:
            return fn(*args, **kw)
        finally:
            torch.backends.cudnn.enabled = prev

    def chain(variant, cs):
        convs = [make_conv(variant, i) for i in range(3)]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); g0 = torch.cuda.memory_allocated(); h0 = _rss()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outs = []
            for ch in padded.split(cs, dim=0):
                y = ch
                for i in range(3):
                    y = F.gelu(convs[i](y, cs)[0])
                bb, cc, ff, tt = y.size()
                outs.append(F.linear(y.permute(0, 3, 1, 2).contiguous().view(bb, tt, cc * ff), tower.conv_out.weight))
            y = torch.cat(outs, 0)
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        return y, {"wall_s": round(wall, 4), "peak_delta_bytes": int(torch.cuda.max_memory_allocated() - g0), "rss_delta_mib": round((_rss() - h0) / 1024, 1)}

    def _rss():
        for l in open("/proc/self/status"):
            if l.startswith("RssAnon"): return int(l.split()[1])
        return 0

    # per-conv isolated: feed the CPU reference input of conv i to the GPU conv i alone
    def conv_isolated(variant, i):
        conv = make_conv(variant, i); x = ref_inputs[i].cuda().to(torch.bfloat16)
        with torch.inference_mode():
            torch.cuda.synchronize(); t0 = time.perf_counter(); y = conv(x, 10**9)[0]; torch.cuda.synchronize(); wall = time.perf_counter() - t0
        return y, wall

    for variant in a.variants.split(","):
        v = {"variant": variant, "find_mode": R["miopen_find_mode_env"], "cudnn_enabled_flag": variant not in ("nomiopen_bf16", "nomiopen_f32")}
        try:
            y, meta = chain(variant, 500)
            s = st(y, ref_chain); v.update({"chain_cs500": {**s, **meta}})
            for i in range(3):
                yi, wall = conv_isolated(variant, i)
                s = st(yi, [r1, r2, r3][i]); v[f"conv{i+1}_isolated"] = {**s, "wall_s": round(wall, 4)}
                rows_num.append({"variant": variant, "find_mode": R["miopen_find_mode_env"], "cudnn_enabled": v["cudnn_enabled_flag"], "conv": f"conv{i+1}",
                                 "rel_l2": s["rel_l2"], "max_abs": s["max_abs"], "mean_abs": s["mean_abs"], "cosine": s["cosine"], "wall_s": round(wall, 4), "miopen_version": R["cudnn_version_miopen"]})
            rows_num.append({"variant": variant, "find_mode": R["miopen_find_mode_env"], "cudnn_enabled": v["cudnn_enabled_flag"], "conv": "chain_cs500",
                             "rel_l2": s["rel_l2"] if False else v["chain_cs500"]["rel_l2"], "max_abs": v["chain_cs500"]["max_abs"], "mean_abs": v["chain_cs500"]["mean_abs"], "cosine": v["chain_cs500"]["cosine"], "wall_s": v["chain_cs500"]["wall_s"], "miopen_version": R["cudnn_version_miopen"]})
            print(f"{variant:22} chain cs500: rel_l2={v['chain_cs500']['rel_l2']:.3e} max_abs={v['chain_cs500']['max_abs']:.3e} wall={v['chain_cs500']['wall_s']:.2f}s peak+{v['chain_cs500']['peak_delta_bytes']/2**20:.0f}MiB | "
                  + " ".join(f"c{i+1}={v[f'conv{i+1}_isolated']['rel_l2']:.2e}" for i in range(3)), flush=True)
        except Exception as exc:  # noqa: BLE001
            v["error"] = f"{type(exc).__name__}: {exc}"[:300]; print(f"{variant:22} ERROR {v['error']}", flush=True)
        R["variants"].append(v)
    # chunk sweep on the natural chain for each working variant
    for variant in a.variants.split(","):
        for cs in [int(c) for c in a.chunks.split(",")]:
            try:
                y, meta = chain(variant, cs); s = st(y, ref_chain)
                R["chunk_sweep"].append({"variant": variant, "chunksize": cs, **s, **meta})
                rows_chunk.append({"variant": variant, "chunksize": cs, "rel_l2": s["rel_l2"], "max_abs": s["max_abs"], "cosine": s["cosine"], **meta})
                print(f"chunk {variant:22} cs={cs:4}: rel_l2={s['rel_l2']:.3e} max_abs={s['max_abs']:.3e} wall={meta['wall_s']:.3f}s peak+{meta['peak_delta_bytes']/2**20:.0f}MiB rss+{meta['rss_delta_mib']}MiB", flush=True)
            except Exception as exc:  # noqa: BLE001
                R["chunk_sweep"].append({"variant": variant, "chunksize": cs, "error": f"{type(exc).__name__}: {exc}"[:200]}); print(f"chunk {variant} cs={cs}: ERROR {exc}", flush=True)
    (out / "CONV_MATRIX.json").write_text(json.dumps(R, indent=1, default=str))
    with open(out / "MIOPEN_BACKEND_NUMERICS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_num[0].keys())); w.writeheader(); w.writerows(rows_num)
    with open(out / "AUDIO_CONV_CHUNK_COMPARISON.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "chunksize", "rel_l2", "max_abs", "cosine", "wall_s", "peak_delta_bytes", "rss_delta_mib"]); w.writeheader(); w.writerows(rows_chunk)
    print("CONV_MATRIX_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
