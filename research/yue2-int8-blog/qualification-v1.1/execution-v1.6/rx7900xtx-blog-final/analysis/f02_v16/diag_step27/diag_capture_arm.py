#!/usr/bin/env python3
"""F02 step-27 first-divergence capture: eager (capture=False) intermediate capture for R/B0/B1."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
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
SHAPES = {
    "in": HIDDEN, "norm1": HIDDEN, "qproj": HIDDEN, "kproj": 1024, "vproj": 1024,
    "qnorm": HIDDEN, "knorm": 1024, "qrope": HIDDEN, "krope": 1024,
    "attn_out": HIDDEN, "va_out": HIDDEN, "oproj": HIDDEN,
    "xmid": HIDDEN, "norm2": HIDDEN,
    "gate": INTER, "up": INTER, "down_in": INTER, "down": HIDDEN,
    "final_pre": HIDDEN, "final_norm": HIDDEN,
}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_b1(kind):
    man = json.loads((B1_ROOT / "B1_BUILD_MANIFEST.json").read_text())
    b = next(x for x in man["builds"] if x["kind"] == kind)
    so = Path(b["shared_library"])
    assert sha256_file(so) == b["shared_library_sha256"], "B1 .so changed since manifest"
    spec = importlib.util.spec_from_file_location(b["name"], str(so))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert Path(mod.__file__).resolve() == so.resolve()
    return mod, b, man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["R", "B0", "B1"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--kv-steps", type=str, default="26,27,28,30")
    args = ap.parse_args()
    S = int(args.steps)
    kv_steps = {int(x) for x in args.kv_steps.split(",") if x.strip()}
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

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
    elif args.arm == "B0":
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
    else:
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "1"
        os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = "exact"

    import torch

    b1meta = None
    if args.arm == "B1":
        b1, b1meta, b1man = load_b1("audit")

    from sglang.srt.models.yue2 import int8_h128 as ih
    if args.arm == "B1":
        assert ih._MODULE is None, "production B0 module already loaded before B1 injection"
        ih._MODULE = b1
    disp = ih.resolve_quant_dispatch(force=True)
    if args.arm == "B1":
        assert getattr(ih._module(), "__name__", None) == b1meta["name"]
        assert disp["fused"] is True and disp["extension_name"] == b1meta["name"]

    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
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
    prefix_sha = sha256_text(json.dumps(prefix))
    seq_sha = sha256_text(json.dumps(seq))
    assert S < len(seq)

    g = GraphAR(model, [prefix], max_tokens=len(seq) + 2, capture=False)
    ab = {"attention_backend": g.attention_backend, "eager_decode": bool(g.eager_decode),
          "capture": bool(g.capture), "max_tokens": int(g.max_tokens),
          "capacity": int(g.capacity)}
    print("GraphAR", ab, flush=True)

    caps = {k: np.zeros((S + 1, NL, d), dtype=np.uint16) for k, d in SHAPES.items()}
    logits_arr = np.zeros((S + 1, VOCAB), dtype=np.float32)
    state = {"step": 0, "ord": 0, "on": False, "va_li": 0}
    qrec = []
    handles = []

    def to_u16(t):
        t = t.detach().to("cpu").contiguous()
        return t.view(torch.int16).numpy().view(np.uint16).reshape(-1).copy()

    def add_post(mod, name, li):
        def hook(m, args_, out_, _name=name, _li=li):
            if state["on"]:
                if isinstance(out_, (tuple, list)):
                    out_ = out_[0]
                caps[_name][state["step"], _li] = to_u16(out_)
        handles.append(mod.register_forward_hook(hook))

    def add_pre(mod, name, li):
        def hook(m, args_, _name=name, _li=li):
            if state["on"]:
                caps[_name][state["step"], _li] = to_u16(args_[0])
        handles.append(mod.register_forward_pre_hook(hook))

    t_pref = time.perf_counter()
    lg0 = g.prefill()
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pref
    logits_arr[0] = lg0.detach().float().cpu().numpy()[0]

    def tensor_digest(t):
        a = t.detach().to("cpu").contiguous().view(torch.int16).numpy()
        return hashlib.sha256(a.tobytes()).hexdigest()

    plen = int(g.positions[0].item())
    kv_hashes = {}
    kv_hashes["prefill"] = {"used": plen,
                            "k": [tensor_digest(g.keys[i][0, :plen]) for i in range(NL)],
                            "v": [tensor_digest(g.values[i][0, :plen]) for i in range(NL)]}

    for li, layer in enumerate(model.model.layers):
        add_pre(layer.input_layernorm, "in", li)
        add_post(layer.input_layernorm, "norm1", li)
        add_post(layer.self_attn.q_proj, "qproj", li)
        add_post(layer.self_attn.k_proj, "kproj", li)
        add_post(layer.self_attn.v_proj, "vproj", li)
        add_post(layer.self_attn.q_norm, "qnorm", li)
        add_post(layer.self_attn.k_norm, "knorm", li)
        add_pre(layer.self_attn.o_proj, "attn_out", li)
        add_post(layer.self_attn.o_proj, "oproj", li)
        add_pre(layer.post_attention_layernorm, "xmid", li)
        add_post(layer.post_attention_layernorm, "norm2", li)
        add_post(layer.mlp.gate_proj, "gate", li)
        add_post(layer.mlp.up_proj, "up", li)
        add_pre(layer.mlp.down_proj, "down_in", li)
        add_post(layer.mlp.down_proj, "down", li)
    add_pre(model.model.norm, "final_pre", 0)
    add_post(model.model.norm, "final_norm", 0)

    attn_map = {id(layer.self_attn): li for li, layer in enumerate(model.model.layers)}
    orig_pq = Attention.project_qkv

    def patched_pq(self, x, cos, sin):
        q, k, v = orig_pq(self, x, cos, sin)
        if state["on"]:
            li = attn_map[id(self)]
            caps["qrope"][state["step"], li] = to_u16(q)
            caps["krope"][state["step"], li] = to_u16(k)
        return q, k, v

    Attention.project_qkv = patched_pq
    va_patched = False
    if g.attention_backend == "flash":
        orig_va = cg.varlen_attention

        def patched_va(*a, **kw):
            o = orig_va(*a, **kw)
            if state["on"]:
                caps["va_out"][state["step"], state["va_li"]] = to_u16(o)
                state["va_li"] += 1
            return o

        cg.varlen_attention = patched_va
        va_patched = True

    orig_qaf = ih._quantize_activation_fast

    def patched_qaf(x, h, module_fn):
        o = orig_qaf(x, h, module_fn)
        if state["on"]:
            qrec.append((state["step"], state["ord"], to_u16(x),
                         o[0].detach().to("cpu").numpy().reshape(-1).copy(),
                         o[1].detach().to("cpu").numpy().reshape(-1).copy()))
            state["ord"] += 1
        return o

    ih._quantize_activation_fast = patched_qaf

    step_times = []
    quant_counts = []
    with torch.inference_mode():
        for i in range(S):
            state["step"] = i + 1
            state["ord"] = 0
            state["va_li"] = 0
            state["on"] = True
            tt = time.perf_counter()
            lg = g.step(int(seq[i]))
            torch.cuda.synchronize()
            dt = time.perf_counter() - tt
            state["on"] = False
            step_times.append(round(dt, 6))
            logits_arr[i + 1] = lg.detach().float().cpu().numpy()[0]
            quant_counts.append(state["ord"])
            if va_patched and state["va_li"] != NL:
                raise RuntimeError("va_out count %d != %d at step %d" % (state["va_li"], NL, i + 1))
            if (i + 1) in kv_steps:
                used = int(g.positions[0].item())
                kv_hashes[str(i + 1)] = {"used": used,
                                         "k": [tensor_digest(g.keys[j][0, :used]) for j in range(NL)],
                                         "v": [tensor_digest(g.values[j][0, :used]) for j in range(NL)]}
            if (i + 1) % 5 == 0:
                print(f"step {i+1}/{S} dt={dt:.4f}s qcalls={state['ord']}", flush=True)

    ih._quantize_activation_fast = orig_qaf
    Attention.project_qkv = orig_pq
    for hh in handles:
        hh.remove()

    # ---- quant call table ----
    qx = np.concatenate([r[2] for r in qrec]).astype(np.uint16)
    qq = np.concatenate([r[3] for r in qrec]).astype(np.int8)
    qs = np.concatenate([r[4] for r in qrec]).astype(np.float32)
    qstep = np.array([r[0] for r in qrec], dtype=np.int32)
    qord = np.array([r[1] for r in qrec], dtype=np.int32)
    qlen = np.array([len(r[2]) for r in qrec], dtype=np.int32)
    call_offsets = np.zeros(len(qrec) + 1, dtype=np.int64)
    np.cumsum(qlen, out=call_offsets[1:])
    scale_offsets = np.zeros(len(qrec) + 1, dtype=np.int64)
    np.cumsum((qlen // 128), out=scale_offsets[1:])

    np.save(out / "logits.npy", logits_arr)
    np.savez(out / "caps.npz", **caps)
    np.savez(out / "quant.npz", qx=qx, qq=qq, qs=qs, qstep=qstep, qord=qord,
             qlen=qlen, call_offsets=call_offsets, scale_offsets=scale_offsets)

    meta = {
        "schema": "yue2-v16-f02-diag-capture/1",
        "arm": args.arm, "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "eager_capture_false", "steps": S,
        "attention": ab, "va_patched": va_patched,
        "prefix_len": len(prefix), "prefix_sha256": prefix_sha,
        "sequence_len": len(seq), "sequence_sha256": seq_sha,
        "abc_tokens": len(abc_ids), "semantic_tokens": len(sem_rel),
        "tokens_fed": [int(x) for x in seq[:S]],
        "dispatch": {k: (str(v) if not isinstance(v, (str, bool, type(None), int, float)) else v) for k, v in disp.items()},
        "load_seconds": round(load_s, 4), "prefill_seconds": round(prefill_s, 6),
        "step_times_s": step_times,
        "step_time_median_s": float(np.median(step_times)) if step_times else None,
        "quant_call_counts": quant_counts,
        "quant_total_calls": len(qrec),
        "kv_hashes": kv_hashes,
        "logits_sha256": hashlib.sha256(logits_arr.tobytes()).hexdigest(),
        "gpu": {"name": torch.cuda.get_device_name(0)},
        "torch_version": torch.__version__,
        "env": {k: os.environ.get(k) for k in ("SGLANG_YUE2_INT8", "SGLANG_YUE2_INT8_FUSED_QUANT",
                                              "SGLANG_YUE2_INT8_QUANT_REF", "SGLANG_YUE2_INT8_KEEP_BF16",
                                              "SGLANG_YUE2_INT8_LM_HEAD", "SGLANG_YUE2_INT8_SCOPE")},
    }
    if b1meta is not None:
        meta["b1_build"] = {k: b1meta.get(k) for k in ("kind", "name", "source_sha256", "shared_library_sha256")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"arm": args.arm, "steps": S, "median_step_s": meta["step_time_median_s"],
                      "quant_calls": len(qrec), "logits_sha256": meta["logits_sha256"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
