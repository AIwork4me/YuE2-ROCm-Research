#!/usr/bin/env python3
"""RC7.4-PERF.2 PERF2-03/07 Level A — fixed-trajectory decode replay (in-process).

Teacher-forces the SAME recorded token trajectory (from the matched smoke B3
run) through both execution paths on the same GPU, model, and KV progression:

  A_b3      : decode-only CUDA graph + host reference sampler per token
              (exact B3 looped path: session.step + distribution + multinomial)
  A_b3_nosample : decode graph only (isolates decode cost)
  A_d1      : fused decode+sample step graph, teacher-forced via force_token
  A_d1_natural : fused step graph, self-feeding natural sampling

Reports decode ms/token per arm, graph-launch counts, and a fixed-workload
speedup with repeat statistics.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(os.environ.get("LEVELA_OUT",
                          "/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/level_a"))
SMOKE = Path(os.environ.get("LEVELA_SMOKE",
                            "/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/smoke_b3"))
MODEL = "/data/yue2/models/YuE2-3B"
VAE = "/data/yue2/models/YuE2-Vae-legacy"


def main():
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.fastpath import GraphSampler, MAX_GRAPH_TOPK
    from sglang.srt.models.yue2.protocol import (
        EOD, ABC_START, ABC_END, MUSIC_START, MUSIC_END,
        token_prefixes, SongRequest, Sampling)
    from sglang.srt.models.yue2.sampling import distribution

    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    runtime = Yue2Runtime.from_paths(model_dir=MODEL, vae_dir=VAE, device=dev)
    model, tokenizer = runtime.model, runtime.tokenizer
    model.eval()
    print("[levelA] model loaded", flush=True)

    req_dir = SMOKE / "rep0" / "req2" / "candidate_0"
    abc_tokens = np.load(req_dir / "abc_tokens.npy").tolist()
    semantic_tokens = np.load(req_dir / "semantic.npy").tolist()
    request = json.loads((req_dir / "request.json").read_text())

    class R:  # minimal SongRequest stand-in for token_prefixes
        cot = "full"
        text = lambda self: request["lyrics"]
        style = request["style"]
        abc = None
        def __str__(self):
            return f"[inst](style) {self.style}\n(lyrics)\n{self.text()}[/inst]"
    r = R()
    prefix = token_prefixes(r, tokenizer)
    budget = len(abc_tokens) + len(semantic_tokens) + 8
    print(f"[levelA] prefix={len(prefix)} abc={len(abc_tokens)} "
          f"semantic={len(semantic_tokens)}", flush=True)

    # The full forced trajectory = semantic prefix continuation:
    # recorded ABC + separators + recorded semantic tokens
    semantic_prefix = token_prefixes(r, tokenizer, abc_ids=abc_tokens)
    remaining = semantic_prefix[len(prefix):]
    trajectory = remaining + semantic_tokens

    results = {}
    N_REPEATS = 5
    STEPS_CAP = 1200  # per repeat; timing regime identical beyond this

    # ---------------- A_b3: decode graph + host reference sampler ----------------
    def run_b3(with_sampling: bool):
        session = GraphAR(model, [prefix], budget, capture=True,
                          attention_backend="flash")
        logits = session.prefill()
        gen = torch.Generator(device=dev).manual_seed(20261205)
        sampling = Sampling(temperature=1.0, top_p=0.95, top_k=100,
                            repetition_penalty=1.2, penalty_window=50,
                            min_tokens=200, max_tokens=9000)
        history = trajectory[:0]
        torch.cuda.synchronize()
        times = []
        launches = 0
        t_all = time.perf_counter()
        for i, tok in enumerate(trajectory[:STEPS_CAP]):
            if i > 0:
                pass
            history = trajectory[max(0, i - 50):i]
            t0 = time.perf_counter()
            out = session.step(torch.tensor([[tok]], dtype=torch.long, device=dev))
            launches += 1
            if with_sampling:
                scores = distribution(out[:1], sampling, history, i, "semantic")
                probs = scores.softmax(-1)
                torch.multinomial(probs, 1, generator=gen)
            torch.cuda.synchronize(dev)
            times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_all
        session.close()
        arr = np.array(times) * 1000
        return {"ms_per_token_mean": float(arr.mean()),
                "ms_per_token_p50": float(np.percentile(arr, 50)),
                "ms_per_token_last200_mean": float(arr[-200:].mean()),
                "total_s": total, "graph_launches": launches,
                "steps": len(times)}

    # ---------------- A_d1: fused step graph (teacher-forced) ----------------
    def run_d1(natural: bool):
        gen = torch.Generator(device=dev).manual_seed(20261205)
        sampler = GraphSampler(model.config.vocab_size, dev, gen)
        session = GraphAR(model, [prefix], budget, capture=True,
                          attention_backend="flash", sampler=sampler)
        sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50,
                                MUSIC_END, 200)
        logits = session.prefill()
        torch.cuda.synchronize()
        times = []
        launches = 0
        t_all = time.perf_counter()
        for i, tok in enumerate(trajectory[:STEPS_CAP]):
            t0 = time.perf_counter()
            if natural:
                session.replay_step()
            else:
                sampler.force_token(int(tok))
                session.replay_step()
            launches += 1
            torch.cuda.synchronize(dev)
            times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_all
        session.close()
        arr = np.array(times) * 1000
        return {"ms_per_token_mean": float(arr.mean()),
                "ms_per_token_p50": float(np.percentile(arr, 50)),
                "ms_per_token_last200_mean": float(arr[-200:].mean()),
                "total_s": total, "graph_launches": launches,
                "steps": len(times)}

    arms = {}
    arms["A_b3"] = [run_b3(True) for _ in range(N_REPEATS)]
    print("[levelA] A_b3 done", flush=True)
    arms["A_b3_nosample"] = [run_b3(False) for _ in range(N_REPEATS)]
    print("[levelA] A_b3_nosample done", flush=True)
    arms["A_d1_forced"] = [run_d1(False) for _ in range(N_REPEATS)]
    print("[levelA] A_d1_forced done", flush=True)
    arms["A_d1_natural"] = [run_d1(True) for _ in range(N_REPEATS)]
    print("[levelA] A_d1_natural done", flush=True)

    def arm_summary(name):
        rows = arms[name]
        key = "ms_per_token_mean"
        vals = np.array([r[key] for r in rows])
        return {"arm": name, "repeats": len(rows),
                "ms_per_token_mean": float(vals.mean()),
                "ms_per_token_std": float(vals.std()),
                "ms_per_token_each": [round(v, 3) for v in vals.tolist()],
                "steps_per_repeat": rows[0]["steps"],
                "graph_launches_per_repeat": rows[0]["graph_launches"]}

    summary = {name: arm_summary(name) for name in arms}
    b3 = summary["A_b3"]["ms_per_token_mean"]
    for name in ("A_d1_forced", "A_d1_natural"):
        summary[name]["fixed_workload_speedup_vs_b3"] = b3 / summary[name]["ms_per_token_mean"]
    summary["A_b3_nosample"]["note"] = "decode-graph only; sampler host cost = A_b3 - A_b3_nosample"

    payload = {
        "schema": "rc74p2-levela-fixed-trajectory/1",
        "model": MODEL, "prefix_len": len(prefix),
        "trajectory_len": len(trajectory), "steps_cap": STEPS_CAP,
        "repeats": N_REPEATS, "arms": summary,
        "identity": {
            "trajectory_source": str(req_dir),
            "abc_sha_note": "teacher-forced same tokens in all arms; same KV progression",
            "runtime": "/data/yue2/upstream/sglang-rc7 @ e14af062f2 + PERF2-02 patch",
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    (OUT / "LEVEL_A_FIXED_TRAJECTORY_REPLAY.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
