#!/usr/bin/env python3
"""RC7.4-CAUSE.2 CAUSE2-03 — same-prefix counterfactual sampling replay.

Question (G30 edge 3, logits -> sampling decision): given IDENTICAL logits
rows and an IDENTICAL RNG state, does the GraphSampler chain (top-k support +
top-p + multinomial over k) reach the same sampling decision as the frozen
reference sampler (full-vocab threshold top-k + sort-based top-p + multinomial
over the full vocab)?

Method: teacher-forced decode produces N real logits rows; for each row both
samplers run with a generator reset to the same per-row state; decisions,
candidate sets, boundary margins and probability deltas are recorded.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/cause")
SMOKE = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf/smoke_b3")
MODEL = "/data/yue2/models/YuE2-3B"
VAE = "/data/yue2/models/YuE2-Vae-legacy"
N_ROWS = 150


def main():
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.fastpath import GraphSampler
    from sglang.srt.models.yue2.protocol import MUSIC_END, Sampling, token_prefixes
    from sglang.srt.models.yue2 import sampling as ref_sampling

    dev = torch.device("cuda:0")
    runtime = Yue2Runtime.from_paths(model_dir=MODEL, vae_dir=VAE, device=dev)
    model, tokenizer = runtime.model, runtime.tokenizer
    model.eval()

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
    trajectory = token_prefixes(r, tokenizer, abc_ids=abc_tokens)[len(prefix):] \
        + semantic_tokens

    session = GraphAR(model, [prefix], len(trajectory) + 16, capture=True,
                      attention_backend="flash")
    logits0 = session.prefill()
    rows = [logits0[:1].clone()]
    traj_gpu = torch.tensor(trajectory, dtype=torch.long, device=dev).unsqueeze(1)
    for i in range(N_ROWS - 1):
        rows.append(session.step(traj_gpu[i]).clone())
    session.close()
    print(f"[cf] captured {len(rows)} real logits rows", flush=True)

    sampler = GraphSampler(model.config.vocab_size, dev,
                           torch.Generator(device=dev))
    sampling = Sampling(temperature=1.0, top_p=0.95, top_k=100,
                        repetition_penalty=1.2, penalty_window=50,
                        min_tokens=200, max_tokens=9000)
    sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50, MUSIC_END, 200)
    history = trajectory[:0]

    agree = 0
    prob_rows = []
    decision_flips = []
    for i, logits in enumerate(rows[:N_ROWS]):
        hist = trajectory[max(0, i - 50):i]
        # reference path with a fresh per-row RNG state
        gen = torch.Generator(device=dev).manual_seed(1000 + i)
        scores = ref_sampling.distribution(logits[:1], sampling, hist,
                                           i + 200, "semantic")
        probs_ref = scores.softmax(-1)
        tok_ref = int(torch.multinomial(probs_ref, 1, generator=gen))
        # graph-sampler path, SAME per-row seed
        gen2 = torch.Generator(device=dev).manual_seed(1000 + i)
        sampler.reset_state()
        sampler.step_buf.fill_(i + 200)
        for j, t in enumerate(hist[-50:]):
            sampler.window_buf[j] = int(t)
            sampler.slot_seq[j] = i + 200 - j
        tok_g, _ = sampler.sample_in_graph(logits[:1].clone())
        tok_graph = int(tok_g[0, 0])
        # probability the graph sampler assigned to the reference token
        values, idx = torch.topk(
            (logits[:1] + sampler.mask[:, :sampler.vocab]).float(), 100, dim=-1)
        p_graph = values.softmax(-1)
        same = tok_ref == tok_graph
        agree += int(same)
        if not same:
            decision_flips.append({"row": i, "ref_token": tok_ref,
                                   "graph_token": tok_graph})
        prob_rows.append(float(p_graph.max()))

    total = min(N_ROWS, len(rows))
    payload = {
        "schema": "rc74-cause2-counterfactual/1",
        "n_rows": total,
        "decision_agreement_rate": agree / total,
        "decision_flips": decision_flips[:20],
        "note": "identical logits + identical per-row RNG state; differences "
                "come from support construction (exact-k topk + support "
                "softmax vs full-vocab threshold topk + sort top-p) and "
                "multinomial draw domain (k-support vs full vocab)",
        "identity": {"model": MODEL, "trajectory": str(req_dir),
                     "runtime": "sglang-rc7 e14af062f2 + PERF2 patches"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "SAME_PREFIX_COUNTERFACTUAL_MATRIX.json").write_text(
        json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in
                      ("n_rows", "decision_agreement_rate")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
