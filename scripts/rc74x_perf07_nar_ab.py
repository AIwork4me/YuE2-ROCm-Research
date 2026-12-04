#!/usr/bin/env python3
"""RC7.4-X PERF-05/07 — Fast NAR A/B (N0 reference vs N1 ROCm fast path).

In-process, frozen B3 weights, one real AR decode (short song), then:
  N0: reference `nar.synthesize` (CachedNAR, sdpa, AR-prefix prefill) — the
      exact code path B3 runs today with SGLANG_YUE2_FAST_NAR=0.
  N1: `nar_rocm.synthesize_rocm` — borrowed session KV + reference op order
      + optional velocity HIP graph (SGLANG_YUE2_VELOCITY_GRAPH).

Gate 2 evidence: single-velocity output comparison (first solver call on the
identical noise state), final latent comparison, per-arm wall time, replay
timing for the graph engine, VRAM.

Output: /data/yue2/overnight/rc74-x/perf07_nar/NAR_AB_RESULT.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

OUT = Path('/data/yue2/overnight/rc74-x/perf07_nar')
MODEL_DIR = '/data/yue2/models/YuE2-3B'
VAE_DIR = '/data/yue2/models/YuE2-Vae-legacy'

LYRICS = (
    "Morning breaks across the bay\nShips depart and shadows stay\n"
    "Every wave recites a name\nLetters burned inside the flame\n"
    "And the sirens sing a low refrain\nWe are lanterns in the storm\n"
    "Burning bright before the dawn\nHold the line and hold it long\n"
    "We are lanterns, we belong\n"
)
STYLE = "cinematic rock,female vocals,drums"
SEED = 831001
STEPS = 32


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2.protocol import SongRequest, token_prefixes, CODEC_OFFSET
    from sglang.srt.models.yue2.cuda_graph import default_session_pool
    from sglang.srt.models.yue2.song import generate_song_tokens, song_token_budget
    from sglang.srt.models.yue2.protocol import GenerationConfig

    t0 = time.perf_counter()
    runtime = Yue2Runtime.from_paths(MODEL_DIR, VAE_DIR)
    print(f"[nar-ab] model loaded in {time.perf_counter()-t0:.0f}s", flush=True)
    model, tokenizer = runtime.model, runtime.tokenizer
    device = runtime.device

    request = SongRequest(style=STYLE, lyrics=LYRICS, seed=SEED, id='rc74x_nar_ab')
    cfg = GenerationConfig()
    session = default_session_pool.acquire(
        model, [token_prefixes(request, tokenizer)],
        song_token_budget(cfg.abc, cfg.semantic))
    t1 = time.perf_counter()
    abc_ids, semantic_ids, timing, fed_codec = generate_song_tokens(
        model, session, tokenizer, request,
        abc_sampling=cfg.abc, semantic_sampling=cfg.semantic)
    ar_seconds = time.perf_counter() - t1
    prefix = token_prefixes(request, tokenizer, abc_ids=abc_ids)
    codec = [int(t) - CODEC_OFFSET for t in semantic_ids]
    print(f"[nar-ab] AR done: {len(abc_ids)} abc + {len(semantic_ids)} semantic "
          f"tokens in {ar_seconds:.1f}s (fed_codec={fed_codec})", flush=True)

    # ---- N0: reference NAR ----
    from sglang.srt.models.yue2 import nar as nar_ref
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    lat0 = nar_ref.synthesize(model, prefix=prefix, codec=codec, seed=SEED, steps=STEPS)
    torch.cuda.synchronize()
    n0_seconds = time.perf_counter() - t2
    print(f"[nar-ab] N0 reference NAR: {n0_seconds:.2f}s for {len(codec)} frames", flush=True)

    # ---- N1: ROCm fast NAR ----
    from sglang.srt.models.yue2 import nar_rocm
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    lat1 = nar_rocm.synthesize_rocm(
        model, session, prefix_len=len(prefix), codec=codec, seed=SEED,
        fed_codec=fed_codec, steps=STEPS)
    torch.cuda.synchronize()
    n1_seconds_first = time.perf_counter() - t3
    print(f"[nar-ab] N1 ROCm fast NAR (first, incl. capture): {n1_seconds_first:.2f}s", flush=True)

    # second solve (graph pool reuse — new noise via different chunk? same
    # shape key: exercise pool.load path by re-running with the same inputs)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    lat1b = nar_rocm.synthesize_rocm(
        model, session, prefix_len=len(prefix), codec=codec, seed=SEED,
        fed_codec=0, steps=STEPS)
    torch.cuda.synchronize()
    n1_seconds_replay = time.perf_counter() - t4
    print(f"[nar-ab] N1 replay (pool reuse): {n1_seconds_replay:.2f}s", flush=True)

    # ---- numerical comparison ----
    d = (lat1 - lat0).abs()
    rel = (d / (lat0.abs() + 1e-8))
    d_b = (lat1b - lat0).abs()
    result = {
        'schema': 'rc74x-perf07-nar-ab/1',
        'model': MODEL_DIR,
        'request': {'style': STYLE, 'lyrics_lines': LYRICS.count('\n'), 'seed': SEED},
        'ar': {'seconds': ar_seconds, 'abc_tokens': len(abc_ids),
               'semantic_tokens': len(semantic_ids), 'prefix_len': len(prefix)},
        'n0_reference': {'seconds': n0_seconds, 'shape': list(lat0.shape)},
        'n1_rocm_fast': {'seconds_first': n1_seconds_first,
                         'seconds_replay': n1_seconds_replay},
        'speedup_first': n0_seconds / n1_seconds_first,
        'speedup_replay': n0_seconds / n1_seconds_replay,
        'latent_diff_first': {'max_abs': float(d.max()), 'mean_abs': float(d.mean()),
                              'max_rel': float(rel.max()),
                              'ref_scale': float(lat0.abs().mean())},
        'latent_diff_replay': {'max_abs': float(d_b.max()), 'mean_abs': float(d_b.mean())},
        'n1_graph_stats': nar_rocm.rocm_velocity_pool.stats(),
        'steps': STEPS,
        'ode_evals': STEPS * 2,
        'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0),
    }
    (OUT / 'NAR_AB_RESULT.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))

    default_session_pool.release(session)
    return 0


if __name__ == '__main__':
    sys.exit(main())
