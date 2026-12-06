#!/usr/bin/env python3
"""RC7.4-CAUSE.3-GRAPH — sampler RNG identity matrix (receipt-level).

Establishes, on the reconstructed runtime and a fixed logits fixture:
  - fresh samplers with the same seed produce identical token sequences;
  - a reused sampler reproduces them only after manual_seed + reset_state;
  - without reseed the RNG advance changes the sequence;
  - different seeds differ.

This does NOT qualify the step graph: capture-time RNG consumption and the
historical first-request divergence need the graph replay harness, which is a
separate experiment (NOT_RUN unless the capture path is observable).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
OUT = Path(os.environ.get("RC74GRAPH_RNG_OUT", "/data/yue2/experiments/out/GRAPH_RNG_IDENTITY_MATRIX.json"))


class _TorchTopK:
    """Graph-safe exact torch.topk backend (research binding; no DeepSelect)."""

    is_deepselect_supported = staticmethod(lambda: True)

    @staticmethod
    def topk(input, topk, sorted=False, indices_type=torch.int64,
             return_value=True, **kwargs):
        values, indices = torch.topk(input, int(topk), dim=-1, sorted=sorted)
        if indices_type is torch.int32:
            indices = indices.to(torch.int32)
        if not return_value:
            return None, indices
        return values, indices


def main() -> int:
    from sglang.srt.models.yue2.fastpath import GraphSampler
    from sglang.srt.models.yue2.protocol import MUSIC_END

    dev = torch.device("cuda:0")
    vocab = 184704
    torch.manual_seed(20261205)
    logits = torch.randn(1, vocab, device=dev, dtype=torch.float32) * 3.0

    def configure(sampler):
        sampler.configure_phase("semantic", 1.0, 0.95, 100, 1.2, 50, MUSIC_END, 200)

    def draw(sampler, n=12):
        tokens = []
        for _ in range(n):
            sampler.sample_in_graph(logits)
            tokens.append(int(sampler.token_buf.item()))
            sampler.advance_eager()
        return tokens

    seed = 831001
    gen_a = torch.Generator(device=dev).manual_seed(seed)
    a = GraphSampler(vocab, dev, gen_a); a.backend = _TorchTopK; configure(a)
    seq_a = draw(a)

    gen_b = torch.Generator(device=dev).manual_seed(seed)
    b = GraphSampler(vocab, dev, gen_b); b.backend = _TorchTopK; configure(b)
    seq_b = draw(b)

    # reuse without reseed (RNG has advanced)
    seq_reuse_no_reseed = draw(a)

    # reuse with manual_seed + reset_state (the request-identity contract)
    a.generator.manual_seed(seed)
    a.reset_state()
    configure(a)
    seq_reuse_reseed = draw(a)

    gen_c = torch.Generator(device=dev).manual_seed(seed + 1)
    c = GraphSampler(vocab, dev, gen_c); c.backend = _TorchTopK; configure(c)
    seq_other_seed = draw(c)

    result = {
        "schema": "rc74graph-rng-identity-matrix/1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "hip": torch.version.hip,
        "fixture": {"kind": "fixed random fp32 logits", "vocab": vocab,
                    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 100,
                                 "repetition_penalty": 1.2, "penalty_window": 50,
                                 "min_tokens": 200, "end_token": MUSIC_END}},
        "sequences": {
            "fresh_seed": seq_a,
            "fresh_seed_repeat": seq_b,
            "reuse_no_reseed": seq_reuse_no_reseed,
            "reuse_reseed": seq_reuse_reseed,
            "other_seed": seq_other_seed,
        },
        "verdicts": {
            "fresh_same_seed_identical": seq_a == seq_b,
            "reuse_without_reseed_differs": seq_reuse_no_reseed != seq_a,
            "reuse_with_reseed_identical": seq_reuse_reseed == seq_a,
            "different_seed_differs": seq_other_seed != seq_a,
        },
        "scope": "sampler-level eager invocation with the graph-safe torch.topk backend; NOT step-graph capture/replay; DeepSelect is unavailable on gfx1100",
    }
    result["all_expected"] = all(result["verdicts"].values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"verdicts": result["verdicts"],
                      "all_expected": result["all_expected"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
