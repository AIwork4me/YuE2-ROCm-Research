#!/usr/bin/env python3
"""Capture a torch.profiler trace of real YuE2 AR decode (BF16 or INT8)."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch

from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2.cuda_graph import GraphAR
from sglang.srt.models.yue2.protocol import SongRequest, token_prefixes


def parse_prompt(path: Path) -> tuple[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    style = lines[0][len("STYLE:"):].strip()
    idx = next(i for i, line in enumerate(lines) if line.strip() == "LYRICS:")
    lyric = "\n".join(lines[idx + 1:]).strip()
    return style, lyric


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["bf16", "int8"], required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--int8-dir", default=os.environ.get("YUE2_INT8_DIR", "models/YuE2-3B-int8-h128"))
    ap.add_argument("--base-dir", default=os.environ.get("SGLANG_YUE2_BASE_MODEL", "models/YuE2-3B"))
    ap.add_argument("--vae-dir", default=os.environ.get("SGLANG_YUE2_VAE_DIR", "models/YuE2-Vae"))
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()
    os.environ.setdefault("SGLANG_YUE2_BASE_MODEL", args.base_dir)
    if args.variant == "int8":
        os.environ.setdefault("SGLANG_YUE2_INT8", "1")
        os.environ.setdefault("SGLANG_YUE2_INT8_SCOPE", "all")
        os.environ.setdefault("SGLANG_YUE2_INT8_LM_HEAD", "0")
        os.environ.setdefault("SGLANG_YUE2_INT8_KEEP_BF16", "*.v,17.down,9.down,16.down")
    else:
        os.environ["SGLANG_YUE2_INT8"] = "0"
    os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
    model_dir = args.int8_dir if args.variant == "int8" else args.base_dir
    rt = Yue2Runtime.from_paths(model_dir, args.vae_dir, torch.device("cuda"))
    model = rt.model
    style, lyric = parse_prompt(Path(args.prompt))
    req = SongRequest(style=style, lyrics=lyric, cot="full", seed=831001, id="trace")
    prefix = token_prefixes(req, rt.tokenizer)
    g = GraphAR(model, [prefix], max_tokens=args.steps + 4, capture=False)
    logits = g.prefill()
    tok = torch.tensor([[1]], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            g.step(tok)
        torch.cuda.synchronize()
        trace_path = Path(args.trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(args.steps):
                g.step(tok)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(trace_path))
    meta = {
        "schema": 1,
        "variant": args.variant,
        "device": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "decode_steps_profiled": args.steps,
        "prefix_tokens": len(prefix),
        "trace_file": trace_path.name,
        "trace_bytes": trace_path.stat().st_size,
        "model_dir": model_dir,
    }
    Path(args.meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
