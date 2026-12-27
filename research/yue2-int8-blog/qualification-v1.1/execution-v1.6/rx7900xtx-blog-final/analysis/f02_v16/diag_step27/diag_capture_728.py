#!/usr/bin/env python3
"""F02 first-strict-top1-divergence (step 728) capture: graph prefix + eager tail."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

F = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final")
B1_ROOT = F / "analysis" / "f01_v16"
TRAJ = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/candidates/B/B_p187_c0")
BASE = Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-3B")
INT8 = Path("/home/rocm/yue2-int8-blog-1.4/models_int8/yue2-3b")
VAE = Path("/home/rocm/yue2-int8-blog-1.4/models/YuE2-Vae-legacy")
NL, HIDDEN, INTER, VOCAB = 28, 2048, 6144, 184704
SHAPES = {"in": HIDDEN, "norm1": HIDDEN, "qproj": HIDDEN, "kproj": 1024, "vproj": 1024,
          "qnorm": HIDDEN, "knorm": 1024, "qrope": HIDDEN, "krope": 1024,
          "attn_out": HIDDEN, "va_out": HIDDEN, "oproj": HIDDEN, "xmid": HIDDEN, "norm2": HIDDEN,
          "gate": INTER, "up": INTER, "down_in": INTER, "down": HIDDEN,
          "final_pre": HIDDEN, "final_norm": HIDDEN}


def sha256_text(s): return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["R", "B0"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--graph-steps", type=int, default=725)
    ap.add_argument("--capture-steps", type=int, default=5)
    args = ap.parse_args()
    GS = args.graph_steps; CS = args.capture_steps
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
    disp = ih.resolve_quant_dispatch(force=True)
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import ABC_END, CODEC_OFFSET, MUSIC_START, SongRequest, token_prefixes
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer
    from sglang.srt.models.yue2.modeling_yue2 import Attention
    import sglang.srt.models.yue2.cuda_graph as cg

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
    assert GS + CS < len(seq)
    g = GraphAR(model, [prefix], max_tokens=len(seq) + 2, capture=True)
    ab = {"attention_backend": g.attention_backend, "eager_decode": bool(g.eager_decode), "capture": bool(g.capture)}
    print("GraphAR", ab, flush=True)
    nlog = GS + CS + 1
    logits_arr = np.zeros((nlog, VOCAB), dtype=np.float32)
    t_pref = time.perf_counter(); lg = g.prefill(); torch.cuda.synchronize(); prefill_s = time.perf_counter() - t_pref
    logits_arr[0] = lg.detach().float().cpu().numpy()[0]
    tg = time.perf_counter()
    for i in range(GS):
        lg = g.step(int(seq[i]))
        logits_arr[i + 1] = lg.detach().float().cpu().numpy()[0]
        if (i + 1) % 100 == 0: print("graph", i + 1, flush=True)
    torch.cuda.synchronize(); graph_s = time.perf_counter() - tg
    print("graph prefix done", GS, graph_s, flush=True)

    # ---- switch to eager tail (graph object removed from path) ----
    g.graph = None
    g.output = None
    caps = {k: np.zeros((CS, NL, d), dtype=np.uint16) for k, d in SHAPES.items()}
    state = {"c": 0, "ord": 0, "on": False, "va_li": 0}
    qrec = []; handles = []

    def to_u16(t):
        t = t.detach().to("cpu").contiguous()
        return t.view(torch.int16).numpy().view(np.uint16).reshape(-1).copy()

    def add_post(mod, name, li):
        def hook(m, a, o, _n=name, _l=li):
            if state["on"]:
                if isinstance(o, (tuple, list)): o = o[0]
                caps[_n][state["c"], _l] = to_u16(o)
        handles.append(mod.register_forward_hook(hook))

    def add_pre(mod, name, li):
        def hook(m, a, _n=name, _l=li):
            if state["on"]: caps[_n][state["c"], _l] = to_u16(a[0])
        handles.append(mod.register_forward_pre_hook(hook))

    for li, layer in enumerate(model.model.layers):
        add_pre(layer.input_layernorm, "in", li); add_post(layer.input_layernorm, "norm1", li)
        add_post(layer.self_attn.q_proj, "qproj", li); add_post(layer.self_attn.k_proj, "kproj", li)
        add_post(layer.self_attn.v_proj, "vproj", li)
        add_post(layer.self_attn.q_norm, "qnorm", li); add_post(layer.self_attn.k_norm, "knorm", li)
        add_pre(layer.self_attn.o_proj, "attn_out", li); add_post(layer.self_attn.o_proj, "oproj", li)
        add_pre(layer.post_attention_layernorm, "xmid", li); add_post(layer.post_attention_layernorm, "norm2", li)
        add_post(layer.mlp.gate_proj, "gate", li); add_post(layer.mlp.up_proj, "up", li)
        add_pre(layer.mlp.down_proj, "down_in", li); add_post(layer.mlp.down_proj, "down", li)
    add_pre(model.model.norm, "final_pre", 0); add_post(model.model.norm, "final_norm", 0)

    attn_map = {id(layer.self_attn): li for li, layer in enumerate(model.model.layers)}
    orig_pq = Attention.project_qkv
    def patched_pq(self, x, cos, sin):
        q, k, v = orig_pq(self, x, cos, sin)
        if state["on"]:
            li = attn_map[id(self)]
            caps["qrope"][state["c"], li] = to_u16(q)
            caps["krope"][state["c"], li] = to_u16(k)
        return q, k, v
    Attention.project_qkv = patched_pq
    va_patched = False
    if g.attention_backend == "flash":
        orig_va = cg.varlen_attention
        def patched_va(*a, **kw):
            o = orig_va(*a, **kw)
            if state["on"]:
                caps["va_out"][state["c"], state["va_li"]] = to_u16(o); state["va_li"] += 1
            return o
        cg.varlen_attention = patched_va
        va_patched = True
    orig_qaf = ih._quantize_activation_fast
    def patched_qaf(x, h, module_fn):
        o = orig_qaf(x, h, module_fn)
        if state["on"]:
            qrec.append((state["c"], state["ord"], to_u16(x),
                         o[0].detach().to("cpu").numpy().reshape(-1).copy(),
                         o[1].detach().to("cpu").numpy().reshape(-1).copy()))
            state["ord"] += 1
        return o
    ih._quantize_activation_fast = patched_qaf

    step_times = []; quant_counts = []
    with torch.inference_mode():
        for c in range(CS):
            i = GS + c
            state["c"] = c; state["ord"] = 0; state["va_li"] = 0; state["on"] = True
            tt = time.perf_counter(); lg = g.step(int(seq[i])); torch.cuda.synchronize()
            dt = time.perf_counter() - tt; state["on"] = False
            step_times.append(round(dt, 6)); quant_counts.append(state["ord"])
            logits_arr[i + 1] = lg.detach().float().cpu().numpy()[0]
            print("eager tail", c, "logit index", i + 1, "dt", round(dt, 4), "qcalls", state["ord"], flush=True)
    ih._quantize_activation_fast = orig_qaf; Attention.project_qkv = orig_pq
    for hh in handles: hh.remove()

    qx = np.concatenate([r[2] for r in qrec]).astype(np.uint16)
    qq = np.concatenate([r[3] for r in qrec]).astype(np.int8)
    qs = np.concatenate([r[4] for r in qrec]).astype(np.float32)
    qstep = np.array([r[0] for r in qrec], dtype=np.int32)
    qord = np.array([r[1] for r in qrec], dtype=np.int32)
    qlen = np.array([len(r[2]) for r in qrec], dtype=np.int32)
    call_offsets = np.zeros(len(qrec) + 1, dtype=np.int64); np.cumsum(qlen, out=call_offsets[1:])
    scale_offsets = np.zeros(len(qrec) + 1, dtype=np.int64); np.cumsum((qlen // 128), out=scale_offsets[1:])
    np.save(out / "logits.npy", logits_arr)
    np.savez(out / "caps.npz", **caps)
    np.savez(out / "quant.npz", qx=qx, qq=qq, qs=qs, qstep=qstep, qord=qord, qlen=qlen,
             call_offsets=call_offsets, scale_offsets=scale_offsets)
    meta = {"schema": "yue2-v16-f02-diag-late-capture/1", "arm": args.arm,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "graph_steps": GS, "capture_steps": CS,
            "logit_indices_captured": [GS + 1 + c for c in range(CS)],
            "attention": ab, "va_patched": va_patched,
            "prefix_len": len(prefix), "prefix_sha256": sha256_text(json.dumps(prefix)),
            "sequence_len": len(seq), "sequence_sha256": sha256_text(json.dumps(seq)),
            "load_seconds": round(load_s, 4), "prefill_seconds": round(prefill_s, 6), "graph_prefix_seconds": round(graph_s, 3),
            "eager_tail_step_times_s": step_times, "quant_call_counts": quant_counts,
            "dispatch": {k: (str(v) if not isinstance(v, (str, bool, type(None), int, float)) else v) for k, v in disp.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"arm": args.arm, "GS": GS, "CS": CS, "graph_s": meta["graph_prefix_seconds"], "tail": step_times}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
