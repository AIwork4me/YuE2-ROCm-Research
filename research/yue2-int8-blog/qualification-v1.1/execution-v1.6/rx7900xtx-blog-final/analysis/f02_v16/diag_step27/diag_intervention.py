#!/usr/bin/env python3
"""F02 causal test: substitute step-27 trigger activation quantization with the other arm's captured quant."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, time
from pathlib import Path
import numpy as np

F = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final")
D = F / "analysis" / "f02_v16" / "diag_step27"
TRAJ = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0")
BASE = Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B")
INT8 = Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b")
VAE = Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy")
VOCAB = 184704


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["R", "B0"], required=True)
    ap.add_argument("--inject-from", choices=["R", "B0"], required=True)
    ap.add_argument("--trigger-step", type=int, default=27)
    ap.add_argument("--trigger-ord", type=int, required=True)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    os.environ["SGLANG_YUE2_BASE_MODEL"] = str(BASE)
    os.environ["SGLANG_YUE2_VAE_DIR"] = str(VAE)
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    os.environ["SGLANG_YUE2_FAST_SAMPLER"] = "1"
    os.environ["SGLANG_YUE2_SESSION"] = "1"
    os.environ["SGLANG_YUE2_INT8_SCOPE"] = "all"
    os.environ["SGLANG_YUE2_INT8_LM_HEAD"] = "0"
    os.environ["SGLANG_YUE2_INT8_KEEP_BF16"] = "*.v,17.down,9.down,16.down"
    os.environ["SGLANG_YUE2_INT8"] = "1"
    if args.arm == "R":
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "0"
        os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = "exact"
    else:
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
    import torch
    from sglang.srt.models.yue2 import int8_h128 as ih
    ih.resolve_quant_dispatch(force=True)
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import ABC_END, CODEC_OFFSET, MUSIC_START, SongRequest, token_prefixes
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer

    src = np.load(D / f"out_{args.inject_from}" / "quant.npz")
    cand = np.nonzero((src["qstep"] == args.trigger_step) & (src["qord"] == args.trigger_ord))[0]
    assert len(cand) == 1, cand
    sci = int(cand[0])
    sco = int(src["call_offsets"][sci]); scl = int(src["scale_offsets"][sci])
    K = int(src["qlen"][sci])
    inj_q = torch.from_numpy(np.array(src["qq"][sco:sco + K], copy=True).reshape(1, K)).to("cuda")
    inj_s = torch.from_numpy(np.array(src["qs"][scl:scl + K // 128], copy=True)).to("cuda")
    inj_x = np.array(src["qx"][sco:sco + K], copy=True)
    print("injection target", args.inject_from, "call", sci, "K", K, flush=True)

    t0 = time.perf_counter()
    rt = Yue2Runtime.from_paths(INT8, VAE, torch.device("cuda"))
    load_s = time.perf_counter() - t0
    model = rt.model
    tokenizer = YuE2TextTokenizer(BASE / "qwen.tiktoken")
    request = SongRequest(**json.loads((TRAJ / "request.json").read_text()))
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(TRAJ / "abc_tokens.npy", allow_pickle=False)]
    sem_rel = [int(x) for x in np.load(TRAJ / "semantic.npy", allow_pickle=False)]
    seq = abc_ids + [ABC_END, MUSIC_START] + [CODEC_OFFSET + x for x in sem_rel]
    g = GraphAR(model, [prefix], max_tokens=len(seq) + 2, capture=False)
    use_memmap = args.steps > 200
    if use_memmap:
        logits_arr = np.lib.format.open_memmap(out / "logits.npy", mode="w+", dtype=np.float32, shape=(args.steps + 1, VOCAB))
    else:
        logits_arr = np.zeros((args.steps + 1, VOCAB), dtype=np.float32)
    lg = g.prefill(); logits_arr[0] = lg.detach().float().cpu().numpy()[0]

    state = {"step": 0, "ord": 0, "on": False}
    applied = {"count": 0, "input_equals_captured": None}
    orig_qaf = ih._quantize_activation_fast

    def patched_qaf(x, h, module_fn):
        o = orig_qaf(x, h, module_fn)
        if state["on"] and state["step"] == args.trigger_step and state["ord"] == args.trigger_ord:
            assert not applied["count"]
            xx = x.detach().to("cpu").contiguous().view(torch.int16).numpy().view(np.uint16).reshape(-1)
            applied["input_equals_captured"] = bool(np.array_equal(xx, inj_x))
            o = (inj_q, inj_s)
            applied["count"] += 1
            print("INJECTED at step", state["step"], "ord", state["ord"], "x_equal", applied["input_equals_captured"], flush=True)
        if state["on"]:
            state["ord"] += 1
        return o

    ih._quantize_activation_fast = patched_qaf
    with torch.inference_mode():
        for i in range(args.steps):
            state["step"] = i + 1; state["ord"] = 0; state["on"] = True
            lg = g.step(int(seq[i])); torch.cuda.synchronize(); state["on"] = False
            logits_arr[i + 1] = lg.detach().float().cpu().numpy()[0]
    ih._quantize_activation_fast = orig_qaf
    if use_memmap:
        logits_arr.flush(); del logits_arr
        logits_arr = np.load(out / "logits.npy", mmap_mode="r")
    else:
        np.save(out / "logits.npy", logits_arr)

    # compare against the primary R logits (chunked to bound memory)
    prim = np.load(F / "analysis/f04/forced_replay/R/logits.npy", mmap_mode="r")
    ncomp = min(args.steps + 1, int(prim.shape[0]))
    per = [0.0] * ncomp
    n_diff = 0
    for st in range(0, ncomp, 128):
        end = min(st + 128, ncomp)
        a = np.asarray(logits_arr[st:end], dtype=np.float32)
        b = np.asarray(prim[st:end], dtype=np.float32)
        dd = np.abs(a - b)
        mx = dd.max(axis=1)
        per[st:end] = [float(x) for x in mx]
        n_diff += int((mx > 0).sum())
    firstdiff = next((i for i, v in enumerate(per) if v > 0), None)
    rec = {"schema": "yue2-v16-f02-diag-intervention/1", "arm": args.arm, "inject_from": args.inject_from,
           "trigger_step": args.trigger_step, "trigger_ord": args.trigger_ord, "steps": args.steps,
           "injection_applied": applied, "load_seconds": round(load_s, 4),
           "vs_primary_R": {"exact_equal": n_diff == 0,
                              "first_diff_step": firstdiff,
                              "n_diff_steps": n_diff,
                              "per_step_max_abs": per}}
    (out / "result.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("arm", "inject_from", "injection_applied", "vs_primary_R")} )[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
