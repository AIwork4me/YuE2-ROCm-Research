#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE SAFE-04: fixed-trajectory numerical replay, 4 arms.

S0 = rows4, unfused (frozen B3 layout)
S1 = rows1 only
S2 = fused projections only (rows4)
S3 = rows1 + fused (B4-Safe)

All arms replay the exact prefix and forced token sequence derived once from
the S0 path (greedy). Every step's logits are compared bitwise.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
os.environ.setdefault("CPATH", "/opt/rocm/include")
os.environ.setdefault("SGLANG_YUE2_GRAPH_POOL", "0")
os.environ.setdefault("SGLANG_YUE2_STEP_GRAPH", "0")

MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
OUT = Path(os.environ.get("RC74SAFE_OUT", "/data/yue2/experiments/out"))
OUT.mkdir(parents=True, exist_ok=True)
STEPS = 96

REQUESTS = {
    "en_short": dict(
        style="acoustic folk, fingerpicked guitar, warm male vocal, 92 bpm",
        lyrics="[verse]\nMorning light across the wire\nEvery little town is waking\n[chorus]\nHold the road and hold the fire\nThere is music in the making",
        seed=831001),
    "zh_short": dict(
        style="city pop, bright electric piano, female vocal, 108 bpm",
        lyrics="[verse]\n雨落在旧街的灯下\n我们唱着没有名字的歌\n[chorus]\n把夜色留在身后\n等清晨慢慢靠近",
        seed=832001),
}


def arm_config(arm):
    return {
        "S0": ("0", "0"), "S1": ("1", "0"), "S2": ("0", "1"), "S3": ("1", "1"),
    }[arm]


def run_arm(model, tokenizer, prefix, trajectory, arm):
    from sglang.srt.models.yue2.cuda_graph import GraphAR, proj_dispatch_stats
    from sglang.srt.models.yue2 import gemv_amdgpu
    rows1, fused = arm_config(arm)
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = rows1
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = fused
    gemv_amdgpu.reset_dispatch_stats()
    session = GraphAR(model, [prefix], len(prefix) + STEPS + 8, capture=False,
                      attention_backend="flash")
    logits = session.prefill()
    outs = [logits[:1].clone()]
    times = []
    for token in trajectory[:STEPS - 1]:
        t0 = time.perf_counter()
        out = session.step(int(token))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        outs.append(out[:1].clone())
    execution = ("eager", session.attention_backend, session.graph is not None,
                 bool(session.fused_weights))
    session.close()
    return outs, times, {
        "arm": arm, "rows1": rows1 == "1", "fused": fused == "1",
        "execution": execution,
        "gemv_dispatch": gemv_amdgpu.dispatch_stats(),
        "proj_dispatch": proj_dispatch_stats(),
    }


def ulp_metrics(ref, got):
    a, b = ref.float(), got.float()
    diff = (b - a).abs()
    _, exp = torch.frexp(a)
    spacing = torch.pow(2.0, (exp - 8).to(torch.float32))
    spacing = torch.where(a == 0, torch.full_like(spacing, 2.0 ** (-133)), spacing)
    ulp = diff / spacing
    return {
        "bitwise_equal": torch.equal(ref.view(torch.int16), got.view(torch.int16)),
        "max_abs_err": float(diff.max()),
        "max_per_element_ulp": float(ulp.max()),
        "mean_per_element_ulp": float(ulp.mean()),
        "ulp_gt_1_count": int((ulp > 1).sum()),
        "elements": int(ulp.numel()),
        "nan_inf": int((~torch.isfinite(b)).sum()),
    }


def main() -> int:
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.protocol import SongRequest, Sampling, token_prefixes

    rt = Yue2Runtime.from_paths(MODEL, VAE, torch.device("cuda:0"))
    model, tokenizer = rt.model.eval(), rt.tokenizer
    torch.set_grad_enabled(False)
    report = {"schema": "rc74safe-fixed-trajectory/1",
              "steps": STEPS, "requests": {}, "device": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "hip": torch.version.hip}

    for rid, spec in REQUESTS.items():
        req = SongRequest(id=rid, cot="full", **spec)
        prefix = token_prefixes(req, tokenizer)
        # Derive a deterministic teacher-forced trajectory with the frozen B3 path.
        from sglang.srt.models.yue2.cuda_graph import GraphAR
        os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "0"
        os.environ["SGLANG_YUE2_FUSED_GEMV"] = "0"
        session = GraphAR(model, [prefix], len(prefix) + STEPS + 8, capture=False,
                          attention_backend="flash")
        logits = session.prefill()
        traj = []
        for _ in range(STEPS):
            token = int(torch.argmax(logits[0].float()).item())
            traj.append(token)
            logits = session.step(token)
        session.close()
        torch.cuda.synchronize()

        arms = {}
        ref_logits = None
        for arm in ("S0", "S1", "S2", "S3"):
            outs, times, meta = run_arm(model, tokenizer, prefix, traj, arm)
            if ref_logits is None:
                ref_logits = outs
                per_step = [{"step": i, "bitwise_equal": True} for i in range(STEPS)]
                summary = {"bitwise_equal": True, "max_abs_err": 0.0,
                           "max_per_element_ulp": 0.0}
            else:
                per_step = []
                first_div = None
                max_abs = 0.0
                max_ulp = 0.0
                for i, (r, o) in enumerate(zip(ref_logits, outs)):
                    m = ulp_metrics(r, o)
                    per_step.append({"step": i, **m})
                    max_abs = max(max_abs, m["max_abs_err"])
                    max_ulp = max(max_ulp, m["max_per_element_ulp"])
                    if not m["bitwise_equal"] and first_div is None:
                        first_div = i
                summary = {"bitwise_equal": first_div is None,
                           "first_divergence_step": first_div,
                           "max_abs_err": max_abs,
                           "max_per_element_ulp": max_ulp}
            arms[arm] = {
                **meta,
                "numerics_vs_S0": summary,
                "per_step": per_step,
                "step_ms_mean": round(sum(times) / len(times), 3),
                "step_ms_p50": round(sorted(times)[len(times) // 2], 3),
                "step_ms_p95": round(sorted(times)[int(len(times) * 0.95)], 3),
            }
            print(f"{rid} {arm} bitwise={summary.get('bitwise_equal')} "
                  f"max_abs={summary.get('max_abs_err')} "
                  f"ms={arms[arm]['step_ms_mean']}", flush=True)
        report["requests"][rid] = {
            "prefix_len": len(prefix), "trajectory_len": len(traj),
            "trajectory_sha_hint": traj[:16],
            "arms": arms,
        }
    (OUT / "B4_SAFE_FIXED_TRAJECTORY_REPLAY.json").write_text(
        json.dumps(report, indent=1) + "\n")
    all_bit = all(
        a["numerics_vs_S0"]["bitwise_equal"]
        for r in report["requests"].values() for a in r["arms"].values())
    print("ALL_ARMS_BITWISE", all_bit, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
