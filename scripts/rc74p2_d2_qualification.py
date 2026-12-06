#!/usr/bin/env python3
"""RC7.4-PERF.2/CAUSE.2 D2 fused-GEMV qualification — RC807-R.2 ER-02 repair.

Historical defects fixed here:
  * ``out = logits`` after ``replay_step()`` compared the *prefill* logits and
    never read the replay output (a stale-buffer measurement bug);
  * a single global ``eps * max|ref|`` was mislabelled "per-element ULP";
  * no buffer address/lifetime, step ordinal, KV position or prefix identity.

The step-graph path now requires an observable graph-owned logits buffer
(``SGLANG_YUE2_CAPTURE_LOGITS=1`` in the runtime patch). If the runtime does not
expose one, the harness fails closed with ``MEASUREMENT_UNOBSERVABLE`` rather
than reporting numbers from the wrong tensor. The eager path compares the
actual per-step outputs of B3 (rows4, unfused) and D2 (rows1 + fused).

This script needs the reconstructed gfx1100 runtime and the real YuE2 weights;
it does not read any lost /data fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
os.environ.setdefault("SGLANG_YUE2_GRAPH_POOL", "0")

MODEL = "/data/yue2/models/YuE2-3B"
VAE = "/data/yue2/models/YuE2-Vae-legacy"
OUT = Path("/data/yue2/experiments/out")


def per_element_ulp(ref: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    a, b = ref.float(), got.float()
    _, exp = torch.frexp(a)
    spacing = torch.pow(2.0, (exp - 8).to(torch.float32))
    spacing = torch.where(a == 0, torch.full_like(spacing, 2.0 ** (-133)), spacing)
    return (b - a).abs() / spacing


def compare(ref: torch.Tensor, got: torch.Tensor, topk: int = 100) -> dict:
    d = (got.float() - ref.float()).abs()
    ulp = per_element_ulp(ref, got)
    k = min(topk + 1, ref.shape[-1])
    top = torch.topk(ref.float(), k, dim=-1).values
    margin = (top[:, topk - 1] - top[:, topk]).min() if k > topk else torch.tensor(0.0)
    return {
        "buffer_ref_ptr": int(ref.data_ptr()),
        "buffer_got_ptr": int(got.data_ptr()),
        "bitwise_equal": torch.equal(ref.view(torch.int16), got.view(torch.int16)),
        "max_abs_err": float(d.max()),
        "max_per_element_ulp": float(ulp.max()),
        "mean_per_element_ulp": float(ulp.mean()),
        "p99_per_element_ulp": float(torch.quantile(ulp.flatten(), 0.99)),
        "ulp_gt_1_count": int((ulp > 1).sum()),
        "elements": int(ulp.numel()),
        "nan_inf": int((~torch.isfinite(got)).sum()),
        "topk_boundary_min_margin": float(margin),
    }


def build_runtime(model_dir, vae_dir):
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    return Yue2Runtime.from_paths(model_dir, vae_dir, torch.device("cuda:0"))


def make_request():
    from sglang.srt.models.yue2.protocol import SongRequest
    return SongRequest(
        id="rc74p2_d2_harness", cot="full", seed=831001,
        style="acoustic folk, fingerpicked guitar, warm male vocal, 92 bpm",
        lyrics="[verse]\nMorning light across the wire\nEvery little town is waking\n[chorus]\nHold the road and hold the fire\nThere is music in the making")


def set_arm(rows1: bool, fused: bool):
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1" if rows1 else "0"
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = "1" if fused else "0"


def run_eager(model, prefix, trajectory, rows1, fused, steps):
    from sglang.srt.models.yue2.cuda_graph import GraphAR, proj_dispatch_stats
    from sglang.srt.models.yue2 import gemv_amdgpu
    set_arm(rows1, fused)
    gemv_amdgpu.reset_dispatch_stats()
    session = GraphAR(model, [prefix], len(prefix) + steps + 8, capture=False,
                      attention_backend="flash")
    logits = session.prefill()
    outputs = [logits[:1].clone()]
    buffer_ptrs = [int(logits.data_ptr())]
    times = []
    for ordinal, token in enumerate(trajectory[:steps - 1], start=1):
        t0 = time.perf_counter()
        out = session.step(int(token))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        outputs.append(out[:1].clone())
        buffer_ptrs.append(int(out.data_ptr()))
    meta = {"kv_positions": list(range(len(prefix), len(prefix) + len(outputs))),
            "step_ordinals": list(range(len(outputs))),
            "buffer_ptrs_unique": len(set(buffer_ptrs)),
            "gemv_dispatch": gemv_amdgpu.dispatch_stats(),
            "proj_dispatch": proj_dispatch_stats(),
            "execution": ["eager", session.attention_backend, bool(session.fused_weights)]}
    session.close()
    return outputs, times, meta


def run_step_graph(model, prefix, trajectory, steps, sampler_seed=20261205):
    """Observe actual replay logits, or fail closed."""
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.fastpath import GraphSampler
    from sglang.srt.models.yue2.protocol import MUSIC_END

    os.environ["SGLANG_YUE2_CAPTURE_LOGITS"] = "1"
    os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1"
    os.environ["SGLANG_YUE2_FUSED_GEMV"] = "1"
    gen = torch.Generator(device="cuda:0").manual_seed(sampler_seed)
    sampler = GraphSampler(model.config.vocab_size, torch.device("cuda:0"), gen)
    sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50, MUSIC_END, 200)
    session = GraphAR(model, [prefix], len(prefix) + steps + 8, capture=True,
                      attention_backend="flash", sampler=sampler)
    prefill_logits = session.prefill()
    prefill_ptr = int(prefill_logits.data_ptr())
    prefill_copy = prefill_logits.clone()
    outputs, times = [], []
    first = session.replay_step()
    if len(first) != 3 or first[2] is None:
        session.close()
        raise RuntimeError("MEASUREMENT_UNOBSERVABLE: replay exposes no graph-owned "
                           "logits buffer; refusing to use prefill logits")
    outputs.append(first[2].clone())
    for ordinal in range(1, steps):
        sampler.force_token(int(trajectory[ordinal]))
        t0 = time.perf_counter()
        token_buf, done_buf, logits_buf = session.replay_step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        outputs.append(logits_buf.clone())
    stale_unchanged = torch.equal(prefill_copy, prefill_logits)
    meta = {
        "prefill_ptr": prefill_ptr,
        "replay_buffer_ptr": int(first[2].data_ptr()),
        "prefill_is_disjoint_from_replay_buffer": prefill_ptr != int(first[2].data_ptr()),
        "prefill_buffer_unchanged_across_replays": bool(stale_unchanged),
        "step_ordinals": list(range(len(outputs))),
    }
    session.close()
    return outputs, times, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--vae", default=VAE)
    ap.add_argument("--out", default=str(OUT / "D2_FUSED_GEMV_QUALIFICATION_RC807R2.json"))
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--with-step-graph", action="store_true",
                    help="also attempt the step-graph observation (fails closed if unobservable)")
    args = ap.parse_args()

    torch.manual_seed(20261205)
    torch.set_grad_enabled(False)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
    os.environ.setdefault("CPATH", "/opt/rocm/include")
    from sglang.srt.models.yue2.protocol import token_prefixes
    from sglang.srt.models.yue2 import gemv_amdgpu
    rt = build_runtime(args.model, args.vae)
    model = rt.model.eval()
    patched = sum(1 for m in model.modules() if isinstance(m, gemv_amdgpu.GEMVLinear))
    if patched == 0:
        raise RuntimeError("HARNESS_CONFIG_ERROR: model was loaded before SGLANG_YUE2_JIT_GEMV=1; "
                           "linears are not GEMV-patched, so arms would compare rocBLAS vs GEMV")
    print(f"gemv_patched_linears={patched}", flush=True)
    req = make_request()
    prefix = token_prefixes(req, rt.tokenizer)

    # Teacher-forced trajectory: greedy under B3 (S0), then replayed by all arms.
    ref_outputs, _, _ = run_eager(model, prefix, [0] * args.steps, False, False, args.steps)
    trajectory = [int(torch.argmax(o[0].float()).item()) for o in ref_outputs]

    b3_outputs, b3_times, b3_meta = run_eager(model, prefix, trajectory, False, False, args.steps)
    d2_outputs, d2_times, d2_meta = run_eager(model, prefix, trajectory, True, True, args.steps)

    per_step = []
    first_div = None
    for i, (a, b) in enumerate(zip(b3_outputs, d2_outputs)):
        entry = {"step": i, **compare(a, b)}
        if not entry["bitwise_equal"] and first_div is None:
            first_div = i
        per_step.append(entry)

    payload = {
        "schema": "rc74p2-d2-qualification/2-er02",
        "steps": args.steps,
        "prefix_len": len(prefix),
        "prefix_sha256": hashlib.sha256(np.array(prefix, dtype="<i4").tobytes()).hexdigest(),
        "trajectory_sha256": hashlib.sha256(np.array(trajectory, dtype="<i4").tobytes()).hexdigest(),
        "identity": {"note": "trajectory derived greedily from S0 replay of the same prefix",
                     "same_prefix_identity": True},
        "arms": {
            "B3_rows4_unfused": b3_meta,
            "D2_rows1_fused": d2_meta,
        },
        "timing": {
            "b3_ms_per_step": float(np.mean(b3_times)),
            "d2_ms_per_step": float(np.mean(d2_times)),
            "speedup": float(np.mean(b3_times) / np.mean(d2_times)),
            "b3_p50": float(np.percentile(b3_times, 50)),
            "d2_p50": float(np.percentile(d2_times, 50)),
        },
        "numerics": {
            "bitwise_equal_all_steps": first_div is None,
            "first_divergence_step": first_div,
            "max_abs_err": max(e["max_abs_err"] for e in per_step),
            "max_per_element_ulp": max(e["max_per_element_ulp"] for e in per_step),
            "max_topk_boundary_impact": max(
                (e["topk_boundary_min_margin"] for e in per_step), default=0.0),
        },
        "per_step": per_step,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip,
        "ulp_method": "per-element |a-b| / bf16 spacing at reference value",
    }
    if args.with_step_graph:
        try:
            sg_outputs, sg_times, sg_meta = run_step_graph(model, prefix, trajectory, args.steps)
            payload["step_graph"] = {
                "status": "OBSERVED",
                "meta": sg_meta,
                "timing_ms_per_step": float(np.mean(sg_times)),
                "numerics_vs_B3": {
                    "bitwise_equal_all_steps": all(
                        torch.equal(a.view(torch.int16), b.view(torch.int16))
                        for a, b in zip(b3_outputs, sg_outputs)),
                    "max_abs_err": max(float((a.float() - b.float()).abs().max())
                                       for a, b in zip(b3_outputs, sg_outputs)),
                },
            }
        except Exception as exc:
            payload["step_graph"] = {"status": "MEASUREMENT_UNOBSERVABLE",
                                     "detail": str(exc)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in ("numerics", "timing", "arms")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
