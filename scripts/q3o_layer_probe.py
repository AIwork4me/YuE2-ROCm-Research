#!/usr/bin/env python3
"""Layer-level determinism micro-probe (RCA-D1): replay one MoE block and one
attention block twice on identical captured inputs; compare router decisions,
expert outputs and GEMMs. Optional env toggles are passed through."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_SCRIPTS)]


def md(a, b):
    import torch

    return float((a.float().cpu() - b.float().cpu()).abs().max()) if a.shape == b.shape else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsb-root", required=True)
    ap.add_argument("--candidate", default="wsb_115_r1_s831134")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.wsb_root).resolve()
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(REPO_SCRIPTS)]
    os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    import torch
    import torch.nn.functional as F

    import q3o_rocm_engine as eng
    from q3o_rocm_runner import build_placement

    torch.manual_seed(1234)
    placement = build_placement(root, "layered", reserve_gib=4.0)  # plain accelerate layout: layers on GPU
    eng.install_judge_patch(placement=placement, journal=None)
    ofj = importlib.import_module("eval_control.open_format_judge")
    import dataclasses
    from eval_control.open_format_judge import LocalVllmConfig, OpenEvalItem, _active_dimensions, _user_text, render_score_prompt
    from mot_infer.eval_assets import model_path
    cfg_all = json.loads((root / "configs/evaluation.json").read_text())
    fields = {f.name for f in dataclasses.fields(LocalVllmConfig)}
    judge = ofj.LocalVllmQwenJudge(LocalVllmConfig(model_path=str(model_path(root, "q3o")), seed=1234,
                                                   **{k: v for k, v in cfg_all["q3o"].items() if k in fields}))
    rows = [json.loads(l) for l in Path("/data/yue2-runs/armA_wsb_full/additional/audio_manifest.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in rows if r["id"] == args.candidate)
    t = row["target"]
    weights = [json.loads(l) for l in (root / "data/wsb_q3o_candidate_weights.jsonl").read_text().splitlines()]
    frozen = next(w for w in weights if w["prompt_index"] == row["prompt_index"] and w["candidate_index"] == row["candidate_index"])
    item = OpenEvalItem(sample_id=row["clip_id"], generation_id=row["id"], model="YuE2", audio_path=row["audio_path"],
                        prompt=t["control_prompt"], tags_full=t["tags_full"], genre_raw=t["genre_raw"], title=t["title"], lang=row["lang"])
    active = _active_dimensions({"judgement": frozen["weight_judgement"]})
    sp = render_score_prompt((root / "vendor/eval_control/prompts" / cfg_all["q3o"]["audio_prompt"]).read_text(), active)
    inp = judge._build_audio_input(sp, _user_text(item), Path(item.audio_path))
    import numpy as np
    arr = np.asarray(inp["multi_modal_data"]["audio"][0], dtype=np.float32)
    packed = [eng.pad_to_hop_length(arr, judge.llm.hop_length)]
    batch = judge.processor(text=[inp["prompt"]], audio=packed, return_tensors="pt", truncation=False)
    inputs = {k: batch[k] for k in batch.keys()}
    inputs["input_features"] = inputs["input_features"].to(judge.model.dtype)
    thinker = judge.model.thinker
    layers = thinker.model.layers
    L = args.layer
    report = {"layer": L, "env": {k: os.environ.get(k) for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "HIPBLASLT_TILED_ALGO", "MIOPEN_FIND_MODE")}}

    with torch.inference_mode():
        captured = {}

        def hook(mod, args, kwargs):
            names = ["hidden_states", "position_embeddings", "attention_mask"]
            pos = {names[i]: args[i] for i in range(min(len(args), 3))}
            get = lambda n: pos.get(n, kwargs.get(n))  # noqa: E731
            captured["in"] = get("hidden_states").detach().clone()
            captured["pos"] = get("position_embeddings")
            captured["am"] = get("attention_mask")
            captured["kwargs_keys"] = sorted(kwargs.keys())
            captured["n_args"] = len(args)

        h = layers[L].register_forward_pre_hook(hook, with_kwargs=True)
        report = report
        thinker._cache = None
        o = thinker(**inputs, use_cache=False, use_audio_in_video=False)
        h.remove()
        del o
        torch.cuda.empty_cache()
        report["layer_call_kwargs"] = captured.get("kwargs_keys")
        x = captured["in"]  # input to layer L: [1, T, H]
        T = x.shape[1]
        report["tokens"] = T
        # ---- attention block x2 ----
        layer = layers[L]
        pe = captured["pos"]
        cos, sin = pe
        am = captured["am"]

        def attn(hs):
            return layer.self_attn(layer.input_layernorm(hs), position_embeddings=(cos, sin), attention_mask=am)

        a1 = attn(x)
        a2 = attn(x)
        report["attn_max_diff"] = md(a1[0], a2[0])
        # ---- MoE block x2 on the same post-attn residual ----
        hs = x + a1[0]
        mlp = layer.mlp
        m1, rl1 = mlp(layer.post_attention_layernorm(hs))
        m2, rl2 = mlp(layer.post_attention_layernorm(hs))
        report["moe_max_diff"] = md(m1, m2)
        report["router_logits_max_diff"] = md(rl1, rl2)
        # ---- routing analysis ----
        flat = layer.post_attention_layernorm(hs).view(-1, hs.shape[-1])
        logits = [mlp.gate(flat) for _ in range(2)]
        report["gate_gemm_max_diff"] = md(logits[0], logits[1])
        w = [F.softmax(lg, dim=1, dtype=torch.float) for lg in logits]
        tk = [torch.topk(ww, mlp.top_k, dim=-1) for ww in w]
        report["topk_indices_equal"] = bool(torch.equal(tk[0].indices, tk[1].indices))
        report["topk_values_max_diff"] = md(tk[0].values, tk[1].values)
        # boundary ties: 8th vs 9th expert weight gap
        top9 = torch.topk(w[0], 9, dim=-1).values
        gap = (top9[:, 7] - top9[:, 8])
        report["top8_vs_top9_gap_min"] = float(gap.min())
        report["tokens_with_exact_tie_at_boundary"] = int((gap == 0).sum())
        # ---- single expert GEMM x2 ----
        e = mlp.experts[3]
        xin = flat[:37]
        g1 = e.gate_proj(xin)
        g2 = e.gate_proj(xin)
        report["single_expert_gate_gemm_max_diff"] = md(g1, g2)
        e1 = e(xin)
        e2 = e(xin)
        report["single_expert_mlp_max_diff"] = md(e1, e2)
        # ---- index_add_ x2 ----
        final = [torch.zeros_like(flat) for _ in range(2)]
        idx = torch.arange(T, device=flat.device)
        src = e(xin)
        for f in final:
            f.index_add_(0, idx[:37], src)
        report["index_add_max_diff"] = md(final[0], final[1])
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
