#!/usr/bin/env python3
"""Determinism probe for the ROCm Q3O engine (RCA-D1).

Same real audio + prompt, same weights, greedy decode. Runs the audio tower,
the prefill forward (with per-layer hidden states) and a short greedy decode
twice and reports the first stage where any tensor differs, plus max abs
differences. Pure diagnostics: writes no scores.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

REPO_SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_SCRIPTS)]


def maxdiff(a, b) -> float:
    import torch

    a = a.float().cpu()
    b = b.float().cpu()
    return float((a - b).abs().max()) if a.shape == b.shape else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsb-root", required=True)
    ap.add_argument("--arm-dir", default="/data/yue2-runs/armA_wsb_full")
    ap.add_argument("--candidate", default="wsb_115_r1_s831134")
    ap.add_argument("--placement", default="hybrid")
    ap.add_argument("--decode-steps", type=int, default=24)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.wsb_root).resolve()
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor"), str(REPO_SCRIPTS)]
    os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
    import torch

    import q3o_rocm_engine as eng
    from q3o_rocm_runner import build_placement

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(1234)
    placement = build_placement(root, args.placement)
    eng.install_judge_patch(placement=placement, journal=None)
    ofj = importlib.import_module("eval_control.open_format_judge")
    from eval_control.open_format_judge import LocalVllmConfig, OpenEvalItem, _active_dimensions, _user_text, render_score_prompt
    from mot_infer.eval_assets import model_path
    import dataclasses

    cfg_all = json.loads((root / "configs/evaluation.json").read_text())
    fields = {f.name for f in dataclasses.fields(LocalVllmConfig)}
    judge = ofj.LocalVllmQwenJudge(LocalVllmConfig(model_path=str(model_path(root, "q3o")), seed=cfg_all["seed"],
                                                   **{k: v for k, v in cfg_all["q3o"].items() if k in fields}))
    rows = [json.loads(l) for l in (Path(args.arm_dir) / "additional/audio_manifest.jsonl").read_text().splitlines() if l.strip()]
    row = next(r for r in rows if r["id"] == args.candidate)
    t = row["target"]
    weights = [json.loads(l) for l in (root / "data/wsb_q3o_candidate_weights.jsonl").read_text().splitlines()]
    frozen = next(w for w in weights if w["prompt_index"] == row["prompt_index"] and w["candidate_index"] == row["candidate_index"])
    item = OpenEvalItem(sample_id=row["clip_id"], generation_id=row["id"], model="YuE2", audio_path=row["audio_path"],
                        prompt=t["control_prompt"], tags_full=t["tags_full"], genre_raw=t["genre_raw"], title=t["title"], lang=row["lang"])
    active = _active_dimensions({"judgement": frozen["weight_judgement"]})
    system_prompt = render_score_prompt((root / "vendor/eval_control/prompts" / cfg_all["q3o"]["audio_prompt"]).read_text(), active)
    inp = judge._build_audio_input(system_prompt, _user_text(item), Path(item.audio_path))
    engine = judge.llm
    report = {"candidate": args.candidate, "placement": args.placement, "deterministic_flag": args.deterministic,
              "torch": torch.__version__, "hip": torch.version.hip,
              "env": {k: os.environ.get(k) for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "HIP_FORCE_DEV_KERNARG", "HSA_NO_SCRATCH_RECLAIM")}}

    import numpy as np

    arr = np.asarray(inp["multi_modal_data"]["audio"][0], dtype=np.float32)
    packed = [eng.pad_to_hop_length(arr, engine.hop_length)]
    batch = engine.processor(text=[inp["prompt"]], audio=packed, return_tensors="pt", truncation=False)
    inputs = {k: batch[k] for k in batch.keys()}
    inputs["input_features"] = inputs["input_features"].to(judge.model.dtype)
    thinker = judge.model.thinker
    stage = {}
    with torch.inference_mode():
        fa = inputs["feature_attention_mask"]
        lens = fa.sum(dim=1)
        feats = inputs["input_features"].permute(0, 2, 1)[fa.bool()].permute(1, 0)
        outs = [thinker.audio_tower(feats, feature_lens=lens).last_hidden_state.clone() for _ in range(2)]
        stage["audio_tower"] = {"shape": list(outs[0].shape), "max_abs_diff": maxdiff(outs[0], outs[1])}
        del outs

        def prefill():
            return thinker(**inputs, use_cache=True, output_hidden_states=True, use_audio_in_video=False)

        o1 = prefill()
        h1 = [h[:, -1].clone() for h in o1.hidden_states]
        l1 = o1.logits[:, -1].clone()
        del o1
        thinker._cache = None
        torch.cuda.empty_cache()
        o2 = prefill()
        first_bad, layer_diffs = None, []
        for i, (a, b) in enumerate(zip(h1, o2.hidden_states)):
            d = maxdiff(a, b[:, -1])
            layer_diffs.append(d)
            if first_bad is None and d > 0:
                first_bad = i
        stage["prefill"] = {"first_divergent_hidden_state_index": first_bad,
                            "n_hidden_states_compared": len(layer_diffs),
                            "max_hidden_diff_over_layers": max(layer_diffs),
                            "layer_diffs_nonzero": [i for i, d in enumerate(layer_diffs) if d > 0][:60],
                            "logits_last_token_max_abs_diff": maxdiff(l1, o2.logits[:, -1]),
                            "argmax_equal": int(l1.argmax()) == int(o2.logits[:, -1].argmax())}
        del o2, h1
        thinker._cache = None
        torch.cuda.empty_cache()

        toks = []
        for _ in range(2):
            thinker._cache = None
            out = judge.model.generate(**inputs, thinker_max_new_tokens=args.decode_steps, thinker_eos_token_id=151645,
                                       use_audio_in_video=False, do_sample=False, repetition_penalty=None,
                                       temperature=None, top_p=None, top_k=None)
            seq = out[0] if isinstance(out, tuple) else out
            seq = seq.sequences if hasattr(seq, "sequences") else seq
            toks.append(seq[0, inputs["input_ids"].shape[-1]:].tolist())
            thinker._cache = None
            torch.cuda.empty_cache()
        first_div = next((i for i, (a, b) in enumerate(zip(*toks)) if a != b), None)
        stage["decode"] = {"tokens_equal": toks[0] == toks[1], "first_divergent_token_index": first_div,
                           "n_tokens": [len(t) for t in toks], "head": [t[:12] for t in toks]}
    report["stages"] = stage
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
