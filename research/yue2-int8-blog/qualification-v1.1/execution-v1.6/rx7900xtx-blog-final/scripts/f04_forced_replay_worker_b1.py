#!/usr/bin/env python3
"""Worker: force-replay a fixed A natural token trajectory on arm A/R/B."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "R", "B"], required=True)
    ap.add_argument("--trajectory-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--int8-model", type=Path, required=True)
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--max-semantic", type=int, default=0,
                    help="0 = full A semantic token sequence")
    args = ap.parse_args()
    os.environ["SGLANG_YUE2_BASE_MODEL"] = str(args.base_model)
    os.environ["SGLANG_YUE2_VAE_DIR"] = str(args.vae_dir)
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    os.environ["SGLANG_YUE2_FAST_SAMPLER"] = "1"
    os.environ["SGLANG_YUE2_SESSION"] = "1"
    os.environ["SGLANG_YUE2_INT8_SCOPE"] = "all"
    os.environ["SGLANG_YUE2_INT8_LM_HEAD"] = "0"
    os.environ["SGLANG_YUE2_INT8_KEEP_BF16"] = "*.v,17.down,9.down,16.down"
    if args.arm == "A":
        os.environ["SGLANG_YUE2_INT8"] = "0"
        os.environ.pop("SGLANG_YUE2_INT8_FUSED_QUANT", None)
        model_dir = args.base_model
    else:
        os.environ["SGLANG_YUE2_INT8"] = "1"
        os.environ["SGLANG_YUE2_INT8_FUSED_QUANT"] = "0" if args.arm == "R" else "1"
        model_dir = args.int8_model
    import numpy as np
    import torch
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.cuda_graph import GraphAR
    from sglang.srt.models.yue2.protocol import (ABC_END, CODEC_OFFSET, MUSIC_START,
                                                 SongRequest, token_prefixes)
    from sglang.srt.models.yue2.tokenization_yue2 import YuE2TextTokenizer
    # F04 B1 trial: isolated fp64-butterfly kernel module (NOT production csrc).
    from sglang.srt.models.yue2 import int8_h128 as _m
    from torch.utils.cpp_extension import load as _cpp_load
    _arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    _b1 = _cpp_load(name='yue2_int8_block_gemv_b1_f04',
                    sources=['/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/f04/csrc/block_int8_gemv_b1.cu'],
                    extra_cflags=['-O2'],
                    extra_cuda_cflags=['-O3', '-D__HIP_PLATFORM_AMD__=1', '--offload-arch=' + _arch],
                    verbose=False)
    _m._module = lambda: _b1
    print('F04 B1 kernel monkeypatch active', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj = args.trajectory_dir
    request = SongRequest(**json.loads((traj / "request.json").read_text()))
    # Normalize optional fields to the formal protocol request.
    request = SongRequest(style=request.style, lyrics=request.lyrics,
                          cot="full", seed=831001, abc=None, cfg_scale=1.0, id="replay")
    t0 = time.perf_counter()
    rt = Yue2Runtime.from_paths(model_dir, args.vae_dir, torch.device("cuda"))
    load_s = time.perf_counter() - t0
    tokenizer = YuE2TextTokenizer(args.base_model / "qwen.tiktoken")
    prefix = token_prefixes(request, tokenizer)
    abc_ids = [int(x) for x in np.load(traj / "abc_tokens.npy", allow_pickle=False)]
    sem_rel = [int(x) for x in np.load(traj / "semantic.npy", allow_pickle=False)]
    if args.max_semantic:
        sem_rel = sem_rel[:args.max_semantic]
    seq = abc_ids + [ABC_END, MUSIC_START] + [CODEC_OFFSET + x for x in sem_rel]
    seq_sha = hashlib.sha256(json.dumps(seq).encode()).hexdigest()
    prefix_sha = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
    g = GraphAR(rt.model, [prefix], max_tokens=len(seq) + 2, capture=True)
    t_pref = time.perf_counter()
    logits = g.prefill()
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pref
    vocab = int(rt.model.config.vocab_size)
    logits_path = args.out_dir / "logits.npy"
    logits_mm = np.lib.format.open_memmap(str(logits_path), mode="w+",
                                           dtype=np.float32, shape=(len(seq), vocab))
    top_rows = []
    step_times = []
    def record(i, logit_t):
        arr = logit_t.detach().float().cpu().numpy()[0]
        logits_mm[i] = arr
        top = np.argpartition(arr, -5)[-5:]
        top = top[np.argsort(arr[top])[::-1]]
        top_rows.append({
            "index": i,
            "phase": "abc" if i < len(abc_ids) else
                     ("transition" if i < len(abc_ids) + 2 else "semantic"),
            "top1": int(top[0]), "top1_logit": float(arr[top[0]]),
            "top5_ids": [int(x) for x in top],
            "top5_logits": [float(arr[x]) for x in top],
        })
    record(0, logits)
    with torch.inference_mode():
        for i in range(0, len(seq) - 1):
            token = int(seq[i])
            torch.cuda.synchronize()
            s = time.perf_counter()
            logits = g.step(token)
            torch.cuda.synchronize()
            dt = time.perf_counter() - s
            step_times.append(round(dt, 6))
            record(i + 1, logits)
            if (i + 1) % 256 == 0:
                print(f"{args.arm} replay {i+1}/{len(seq)}", flush=True)
    logits_mm.flush()
    del logits_mm
    g.close() if hasattr(g, "close") else None
    top1_seq = [r["top1"] for r in top_rows]
    meta = {
        "schema": "yue2-qual-forced-replay/1",
        "arm": args.arm,
        "model_dir_alias": "model:base" if args.arm == "A" else "model:int8",
        "load_seconds": round(load_s, 4),
        "prefill_seconds": round(prefill_s, 6),
        "prefix_tokens": len(prefix), "prefix_sha256": prefix_sha,
        "sequence_tokens": len(seq), "sequence_sha256": seq_sha,
        "abc_tokens": len(abc_ids), "semantic_tokens": len(sem_rel),
        "vocab": vocab,
        "logits_file": "logits.npy", "logits_bytes": logits_path.stat().st_size,
        "step_times_s": step_times,
        "step_time_median_s": float(np.median(step_times)) if step_times else None,
        "step_time_mean_s": float(np.mean(step_times)) if step_times else None,
        "greedy_sequence_sha256": hashlib.sha256(json.dumps(top1_seq).encode()).hexdigest(),
        "top_rows": top_rows,
    }
    (args.out_dir / "worker_result.json").write_text(json.dumps(meta) + "\n")
    print(json.dumps({"arm": args.arm, "steps": len(seq), "median_s": meta["step_time_median_s"],
                      "load_s": meta["load_seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
