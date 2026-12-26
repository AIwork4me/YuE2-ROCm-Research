#!/usr/bin/env python3
"""Minimal real INT8 AR decode run for rocprofv3 kernel tracing."""
import os, torch
from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2.cuda_graph import GraphAR
from sglang.srt.models.yue2.protocol import SongRequest, token_prefixes

rt = Yue2Runtime.from_paths(os.environ.get('YUE2_INT8_DIR', 'models/YuE2-3B-int8-h128'), os.environ.get('SGLANG_YUE2_VAE_DIR', 'models/YuE2-Vae'), torch.device('cuda'))
req = SongRequest(style="lo-fi pop", lyrics="Hello world\nSing a song", cot="full", seed=1, id="rp")
prefix = token_prefixes(req, rt.tokenizer)
g = GraphAR(rt.model, [prefix], max_tokens=8, capture=False)
g.prefill()
tok = torch.tensor([[1]], dtype=torch.long, device='cuda')
with torch.inference_mode():
    for _ in range(4):
        g.step(tok)
    torch.cuda.synchronize()
print('rocprof generate done')
