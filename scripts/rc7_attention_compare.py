#!/usr/bin/env python3
"""RC7 M3.2/M3.4 — Three-way AR decode attention A/B on the real model.

Arms (all eager unless noted; same prefix + fixed teacher-forced tokens):

  MASK-EAGER   SGLANG_YUE2_SDPA_SLICE=0, eager  (capacity-wide mask, no graph)
  SLICE-EAGER  SGLANG_YUE2_SDPA_SLICE=1, eager  (author PR #5 path)
  MASK-GRAPH   SGLANG_YUE2_SDPA_SLICE=0, capture (RC6.1 baseline semantics,
               captured HIP graph)

Measures per-step decode latency (CUDA events around each step) at a fixed
capacity, reporting mean/P50/P95 per arm plus the used-length growth curve
(latency vs steps). Logits are cross-checked between arms for correctness.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch

MODEL_DIR = os.environ.get("YUE2_RC7_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE_DIR = os.environ.get("YUE2_RC7_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
OUT = os.environ.get("RC7_ATTN_OUT", "/data/yue2/rc7/03_ar_attention_ab.json")


def _run(model, prefix, tokens, capture, slice_on):
    from sglang.srt.models.yue2.cuda_graph import GraphAR

    os.environ["SGLANG_YUE2_SDPA_SLICE"] = "1" if slice_on else "0"
    os.environ["SGLANG_YUE2_EAGER_DECODE"] = "0" if capture else "1"
    g = GraphAR(model, [prefix], len(tokens) + 8, capture=capture,
                attention_backend="sdpa", sampler=None)
    g.prefill()
    # warmup 4 steps are part of the measurement-free budget
    warm = 4
    per_step = []
    logits_last = None
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for i, tok in enumerate(tokens):
        torch.cuda.synchronize()
        s.record()
        out = g.step(int(tok))
        e.record()
        torch.cuda.synchronize()
        per_step.append(s.elapsed_time(e))
        if i >= warm:
            logits_last = out.clone()
    g.close()
    return per_step, logits_last


def _stats(xs):
    xs = xs[:]
    p50 = statistics.median(xs)
    p95 = sorted(xs)[max(0, int(len(xs) * 0.95) - 1)]
    return dict(mean=round(statistics.fmean(xs), 3), p50=round(p50, 3),
                p95=round(p95, 3), min=round(min(xs), 3), max=round(max(xs), 3))


def main() -> int:
    assert torch.version.hip is not None, "ROCm GPU required"
    torch.manual_seed(831001)
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime

    runtime = Yue2Runtime.from_paths(MODEL_DIR, VAE_DIR,
                                     torch.device("cuda"))
    model = runtime.model
    vocab = model.config.vocab_size

    results = {}
    for label, n_tokens, prefix_len in (
        ("abc_phase_like", 256, 400),
        ("semantic_phase_like", 300, 700),
    ):
        prefix = torch.randint(1, vocab, (prefix_len,)).tolist()
        tokens = torch.randint(1, vocab, (n_tokens,)).tolist()
        arms = {}
        ref_logits = None
        for arm, capture, slice_on in (
            ("mask_eager", False, False),
            ("slice_eager", False, True),
            ("mask_graph", True, False),
        ):
            t0 = time.perf_counter()
            per_step, logits = _run(model, prefix, tokens, capture, slice_on)
            wall = time.perf_counter() - t0
            arms[arm] = dict(step_ms=_stats(per_step), wall_s=round(wall, 2))
            if ref_logits is None:
                ref_logits = logits
            else:
                diff = float((logits.float() - ref_logits.float()).abs().max())
                arms[arm]["logits_max_abs_diff_vs_mask_eager"] = diff
            print(f"[{label}/{arm}] {_stats(per_step)}")

        prefix_capacity = prefix_len + len(tokens) + 8
        results[label] = dict(prefix_len=prefix_len, steps=n_tokens,
                              capacity=prefix_capacity, arms=arms)
        # growth curve for the sliced arm: latency at increasing used length
        grow = [round(ms, 3) for ms in arms["slice_eager"] and
                _run(model, prefix, tokens[:64], False, True)[0]]
        results[label]["slice_eager_growth_ms"] = grow

    meta = dict(gpu=torch.cuda.get_device_name(0),
                arch=torch.cuda.get_device_properties(0).gcnArchName,
                model="YuE2-3B bf16", vocab=vocab,
                arms_desc=dict(mask_eager="capacity mask, eager",
                               slice_eager="length-sliced (author)",
                               mask_graph="capacity mask, HIP graph capture"))
    json.dump(dict(meta=meta, results=results), open(OUT, "w"), indent=1)
    print(f"[saved] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
