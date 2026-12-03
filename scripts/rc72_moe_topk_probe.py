#!/usr/bin/env python3
"""RC7.2 M3.8 — MoE router topk stability probe on gfx1100 (bounded GPU).

Quantifies, on THIS hardware:
  1. torch.topk boundary-tie instability across repeated identical calls
     (the reason the judge uses deterministic stable-sort);
  2. the actual EXPERT-SET difference rate between torch.topk and the
     stable lowest-index policy on router-like distributions — the
     honest denominator for 'ties' (routed slots, not decisions).

Output: 03_Q3O_MOE_NUMERICS_PROBE.json (merged into MOE numerics record)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    import torch
    assert torch.cuda.is_available(), "GPU required"
    dev = "cuda"
    out = {"schema": "rc72/moe_topk_probe/1",
           "device": torch.cuda.get_device_name(0),
           "torch": torch.__version__, "hip": torch.version.hip,
           "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    g = torch.Generator(device=dev)
    g.manual_seed(20261202)

    # router-like logits: bf16, 128 experts, batch of tokens
    n_experts, topk, n_tok = 128, 8, 4096
    logits = (torch.randn(n_tok, n_experts, device=dev, dtype=torch.bfloat16,
                          generator=g) * 4.0)
    probs = torch.softmax(logits.float(), dim=-1)

    # 1) torch.topk repeatability: same input, repeated calls
    orders = []
    for _ in range(20):
        top_vals, top_idx = torch.topk(probs, topk, dim=-1)
        orders.append(top_idx.sort(dim=-1).values)
    unstable = 0
    ref = orders[0]
    for o in orders[1:]:
        unstable += int((o != ref).any(dim=-1).sum())
    out["torch_topk_repeatability"] = {
        "calls": 20, "tokens": n_tok,
        "tokens_with_any_changed_expert_set": unstable,
        "rate": round(unstable / (20 * n_tok), 6),
    }

    # 2) expert-set difference: torch.topk vs stable lowest-index ties
    #    emulate the real router: bf16 logits -> fp32 softmax -> topk
    top_vals, top_idx = torch.topk(probs, topk, dim=-1)
    # stable policy: sort by (-value, index) — value then lowest index
    order = torch.argsort((-probs).to(torch.float32), dim=-1, stable=True)
    stable_idx = order[:, :topk]
    a = top_idx.sort(dim=-1).values
    b = stable_idx.sort(dim=-1).values
    diff = (a != b).any(dim=-1)
    # boundary tie detection at the k-th rank (score ties at the boundary)
    sorted_vals, _ = torch.sort(probs, dim=-1, descending=True)
    kth = sorted_vals[:, topk - 1]
    tie_at_k = (probs == kth[:, None]).sum(dim=-1) > 1
    out["expert_set_difference"] = {
        "tokens": n_tok, "topk": topk, "experts": n_experts,
        "routed_slots": n_tok * topk,
        "tokens_with_different_expert_set": int(diff.sum()),
        "token_rate": round(float(diff.float().mean()), 6),
        "boundary_tie_tokens": int(tie_at_k.sum()),
        "boundary_tie_token_rate": round(float(tie_at_k.float().mean()), 6),
        "note": "boundary ties at the k-th rank score; a tie does NOT "
                "imply the selected SET differs once the stable policy is "
                "applied — the difference rate is the actionable number",
    }
    p = REPO / "reports/w7900_rc7_2/03_Q3O_MOE_NUMERICS_PROBE.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:900])
    return 0


if __name__ == "__main__":
    sys.exit(main())
