#!/usr/bin/env python3
"""RC7.4-PERF.2/CAUSE.2 — D2 fused-GEMV decode: numerical qualification +
fixed-trajectory timing vs the B3 decode path (same model, same KV, same tokens).

Emits CANDIDATE_NUMERICAL_GATE entry: logits max-abs error, bf16 ULP distance,
top-100 overlap, and per-token wall time for B3-path vs D2-path decode.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf")
SMOKE = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/smoke_b3")
MODEL = "/data/yue2/models/YuE2-3B"
VAE = "/data/yue2/models/YuE2-Vae-legacy"
STEPS = 400


def main():
    # D2 session must be built with the fused path ON
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV_ROWS1", "1")
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import token_prefixes

    dev = torch.device("cuda:0")
    runtime = Yue2Runtime.from_paths(model_dir=MODEL, vae_dir=VAE, device=dev)
    model, tokenizer = runtime.model, runtime.tokenizer
    model.eval()
    print("[d2] model loaded", flush=True)

    req_dir = SMOKE / "rep0" / "req2" / "candidate_0"
    abc_tokens = np.load(req_dir / "abc_tokens.npy").tolist()
    semantic_tokens = np.load(req_dir / "semantic.npy").tolist()
    request = json.loads((req_dir / "request.json").read_text())

    class R:
        cot = "full"
        style = request["style"]
        abc = None
        def text(self):
            return request["lyrics"]
    r = R()
    prefix = token_prefixes(r, tokenizer)
    semantic_prefix = token_prefixes(r, tokenizer, abc_ids=abc_tokens)
    trajectory = semantic_prefix[len(prefix):] + semantic_tokens
    budget = len(abc_tokens) + len(semantic_tokens) + 8

    def run(mode):
        fused = mode in ("D2", "B4")
        step_graph = mode in ("D1", "B4")
        os.environ["SGLANG_YUE2_FUSED_GEMV"] = "1" if fused else "0"
        os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1" if fused else "0"
        sampler = None
        if step_graph:
            from sglang.srt.models.yue2.fastpath import GraphSampler
            from sglang.srt.models.yue2.protocol import MUSIC_END
            gen = torch.Generator(device=dev).manual_seed(20261205)
            sampler = GraphSampler(model.config.vocab_size, dev, gen)
            sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50,
                                    MUSIC_END, 200)
        session = GraphAR(model, [prefix], budget, capture=True,
                          attention_backend="flash", sampler=sampler)
        logits = session.prefill()
        traj_gpu = torch.tensor(trajectory, dtype=torch.long, device=dev).unsqueeze(1)
        outs, times = [], []
        for i in range(STEPS):
            t0 = time.perf_counter()
            if step_graph:
                sampler.force_token(int(trajectory[i]))
                session.replay_step()
                out = logits  # logits buffer identity; timing uses graph path
            else:
                out = session.step(traj_gpu[i])
            int((sampler.token_buf if step_graph else out[0, 0]).item())
            times.append(time.perf_counter() - t0)
            outs.append(out.clone())
        session.close()
        arr = np.array(times) * 1000
        return torch.cat(outs, 0), arr

    logits_b3f, t_b3f = run("B3f")
    print(f"[d2] B3f frozen path: {t_b3f.mean():.3f} ms/tok", flush=True)
    logits_d1, t_d1 = run("D1")
    print(f"[d2] D1 step graph: {t_d1.mean():.3f} ms/tok", flush=True)
    logits_d2, t_d2 = run("D2")
    print(f"[d2] D2 fused-gemv: {t_d2.mean():.3f} ms/tok", flush=True)
    logits_b4, t_b4 = run("B4")
    print(f"[d2] B4 combined: {t_b4.mean():.3f} ms/tok", flush=True)

    ref = logits_b3f.float()
    def cmp(name, logits):
        diff = (logits.float() - ref).abs()
        scale = ref.abs().max().item()
        ulp = torch.finfo(torch.bfloat16).eps * max(scale, 1e-6)
        top_r = torch.topk(logits_b3f, 100, dim=-1).indices
        top_x = torch.topk(logits, 100, dim=-1).indices
        ov = [len(set(top_r[i].tolist()) & set(top_x[i].tolist())) for i in range(STEPS)]
        return {"max_abs_err": float(diff.max()), "bf16_ulp": float(diff.max() / ulp),
                "top100_overlap_min": int(np.min(ov))}
    numerics = {
        "D1_vs_B3f": cmp("D1", logits_d1),
        "D2_vs_B3f": cmp("D2", logits_d2),
    }
    payload = {
        "schema": "rc74p2-d2-qualification/1",
        "steps": STEPS,
        "timing": {
            "b3f_ms_per_token": float(t_b3f.mean()),
            "d1_ms_per_token": float(t_d1.mean()),
            "d2_ms_per_token": float(t_d2.mean()),
            "b4_ms_per_token": float(t_b4.mean()),
            "d1_speedup_vs_b3f": float(t_b3f.mean() / t_d1.mean()),
            "d2_speedup_vs_b3f": float(t_b3f.mean() / t_d2.mean()),
            "b4_speedup_vs_b3f": float(t_b3f.mean() / t_b4.mean()),
            "b3f_curve": [round(float(t_b3f[i:i + 100].mean()), 3)
                          for i in range(0, STEPS, 100)],
            "d2_curve": [round(float(t_d2[i:i + 100].mean()), 3)
                         for i in range(0, STEPS, 100)],
            "b4_curve": [round(float(t_b4[i:i + 100].mean()), 3)
                         for i in range(0, STEPS, 100)],
        },
        "numerics": numerics,
        "identity": {"trajectory": str(req_dir), "steps": STEPS,
                     "modes": "B3f=rows4 kernel no fusion; D1=step graph rows4; "
                              "D2=rows1+fused projections looped; B4=step graph + rows1 + fusion",
                     "runtime": "/data/yue2/upstream/sglang-rc7 @ e14af062f2 + PERF2 patches"},
    }
    (OUT / "D2_FUSED_GEMV_QUALIFICATION.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload["timing"], indent=1), flush=True)
    print(json.dumps(payload["numerics"], indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
