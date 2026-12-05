#!/usr/bin/env python3
"""RC7.4-PERF.2 Level A v2 — fixed-trajectory replay from the TRUE semantic
starting context (ABC tokens pre-fed as KV), GPU-tensor token feeding, the
exact server sync pattern (.item()), and a per-200-step context curve.

Arms (same trajectory, same KV progression, same weights):
  B3      decode graph + host reference sampler (server looped path)
  B3ns    decode graph only (sampler host cost isolation)
  D1      fused decode+sample step graph (graph-safe torch topk backend)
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
    from sglang.srt.models.yue2.fastpath import GraphSampler
    from sglang.srt.models.yue2.protocol import (
        ABC_END, MUSIC_END, token_prefixes, Sampling)
    from sglang.srt.models.yue2.sampling import distribution

    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    runtime = Yue2Runtime.from_paths(model_dir=MODEL, vae_dir=VAE, device=dev)
    model, tokenizer = runtime.model, runtime.tokenizer
    model.eval()
    print("[levelA2] model loaded", flush=True)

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
    remaining = semantic_prefix[len(prefix):]
    print(f"[levelA2] prefix={len(prefix)} abc={len(abc_tokens)} "
          f"semantic={len(semantic_tokens)} remaining={len(remaining)}", flush=True)

    N_REPEATS = 3
    STEPS_CAP = 2000
    sampling = Sampling(temperature=1.0, top_p=0.95, top_k=100,
                        repetition_penalty=1.2, penalty_window=50,
                        min_tokens=200, max_tokens=9000)

    def curve(times):
        arr = np.array(times) * 1000
        blocks = [round(float(arr[i:i + 400].mean()), 3)
                  for i in range(0, len(arr) - len(arr) % 400, 400)]
        return blocks

    def run_b3(with_sampling: bool):
        session = GraphAR(model, [prefix], len(abc_tokens) + len(semantic_tokens) + 8,
                          capture=True, attention_backend="flash")
        logits = session.prefill()
        # pre-feed the ABC trajectory + transitions (untimed, builds KV)
        traj_head = remaining + semantic_tokens[:0]
        for tok in traj_head:
            session.step(torch.tensor([[tok]], dtype=torch.long, device=dev))
        gen = torch.Generator(device=dev).manual_seed(20261205)
        traj = semantic_tokens[:STEPS_CAP]
        traj_gpu = torch.tensor(traj, dtype=torch.long, device=dev).unsqueeze(1)
        times = []
        t_all = time.perf_counter()
        history = traj[:0]
        for i in range(len(traj)):
            history = traj[max(0, i - 50):i]
            t0 = time.perf_counter()
            out = session.step(traj_gpu[i])
            if with_sampling:
                scores = distribution(out[:1], sampling, history, i + 200, "semantic")
                probs = scores.softmax(-1)
                next_id = torch.multinomial(probs, 1, generator=gen)
                int(next_id.item())
            else:
                int(out[0, 0].item())
            times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_all
        session.close()
        arr = np.array(times) * 1000
        return {"ms_per_token_mean": float(arr.mean()),
                "ms_per_token_last1000": float(arr[-1000:].mean()),
                "curve_400step_ms": curve(times),
                "total_s": total, "steps": len(times)}

    def run_d1():
        gen = torch.Generator(device=dev).manual_seed(20261205)
        sampler = GraphSampler(model.config.vocab_size, dev, gen)
        session = GraphAR(model, [prefix], len(abc_tokens) + len(semantic_tokens) + 8,
                          capture=True, attention_backend="flash", sampler=sampler)
        logits = session.prefill()
        for tok in remaining:
            sampler.force_token(int(tok))
            session.replay_step()
        sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50,
                                 MUSIC_END, 200)
        traj = semantic_tokens[:STEPS_CAP]
        times = []
        t_all = time.perf_counter()
        for i, tok in enumerate(traj):
            t0 = time.perf_counter()
            sampler.force_token(int(tok))
            session.replay_step()
            int(sampler.token_buf.item())
            times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_all
        session.close()
        arr = np.array(times) * 1000
        return {"ms_per_token_mean": float(arr.mean()),
                "ms_per_token_last1000": float(arr[-1000:].mean()),
                "curve_400step_ms": curve(times),
                "total_s": total, "steps": len(times)}

    arms = {}
    arms["B3"] = [run_b3(True) for _ in range(N_REPEATS)]
    print("[levelA2] B3 done:", arms["B3"][0]["ms_per_token_mean"], flush=True)
    arms["B3ns"] = [run_b3(False) for _ in range(N_REPEATS)]
    print("[levelA2] B3ns done:", arms["B3ns"][0]["ms_per_token_mean"], flush=True)
    arms["D1"] = [run_d1() for _ in range(N_REPEATS)]
    print("[levelA2] D1 done:", arms["D1"][0]["ms_per_token_mean"], flush=True)

    summary = {}
    for name, rows in arms.items():
        vals = np.array([x["ms_per_token_mean"] for x in rows])
        summary[name] = {"repeats": len(rows),
                         "ms_per_token_mean": float(vals.mean()),
                         "ms_per_token_std": float(vals.std()),
                         "ms_per_token_each": [round(v, 3) for v in vals.tolist()],
                         "curve_400step_ms": rows[0]["curve_400step_ms"],
                         "steps": rows[0]["steps"]}
    b3 = summary["B3"]["ms_per_token_mean"]
    summary["D1"]["fixed_workload_speedup_vs_b3"] = b3 / summary["D1"]["ms_per_token_mean"]
    summary["D1"]["fixed_workload_speedup_last1000_vs_b3"] = (
        np.mean([x["ms_per_token_last1000"] for x in arms["B3"]]) /
        np.mean([x["ms_per_token_last1000"] for x in arms["D1"]]))

    payload = {
        "schema": "rc74p2-levela2-fixed-trajectory-semantic-start/1",
        "model": MODEL, "prefix_len": len(prefix),
        "abc_len": len(abc_tokens), "semantic_len": len(semantic_tokens),
        "starting_context": len(semantic_prefix),
        "steps_cap": STEPS_CAP, "repeats": N_REPEATS,
        "arms": summary,
        "identity": {
            "trajectory_source": str(req_dir),
            "note": "same teacher-forced token trajectory; ABC pre-fed untimed; "
                    "GPU-tensor token feed; .item() sync exactly as the server loop",
            "runtime": "/data/yue2/upstream/sglang-rc7 @ e14af062f2 + PERF2-02 patch",
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    (OUT / "LEVEL_A2_SEMANTIC_START_REPLAY.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
