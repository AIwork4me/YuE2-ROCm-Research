#!/usr/bin/env python3
"""RC7.4-X CAUSE-02 — PER cross-evaluation of the sealed GEMV A0/B0 audio.

Sealed evidence (RC7.4 F02, untouched): two audio generated from the SAME
request (synthetic 8-line EN lyrics, seed 831001, cot=full, ode32), differing
ONLY in the lm-head/linear kernel (A0 rocBLAS vs B0 JIT yue2_gemv_amdgpu):
  A0: 41.319s, 1033 semantic tokens, sha a7893f71…
  B0: 61.559s, 1539 semantic tokens, sha 07978d24…

This driver runs the OFFICIAL PER evaluator (PERScorer: vLLM-native
Qwen3-ASR + frozen phoneme scorer, official 4 repeats) on:
  1. [batch1]  each audio alone (batch context = 1)
  2. [batch2]  both audio in one batch (the matched official batch window)
  3. [control] a historical frozen WSB audio alone (engine behavior anchor)

Scientific question: does the GEMV-induced trajectory divergence produce an
observable PER difference? (No difference is also a valid result.)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path('/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics')
OUT = Path('/data/yue2/overnight/rc74-x/cause02_per')
A0 = Path('/data/yue2/overnnight/x') if False else Path('/data/yue2/overnnight')
A0 = Path('/data/yue2/overnight/rc806-rc73c1-rc74/rc74_f02/A0_gemv0/candidate_0')
B0 = Path('/data/yue2/overnight/rc806-rc73c1-rc74/rc74_f02/B0_gemv1/candidate_0')
LYRICS = (
    "City lights are turning gold\nEvery story left untold\n"
    "We run beneath the evening sky\nLearning how to say goodbye\n"
    "Paper cranes on window sills\nCoffee gone and candles cold\n"
    "Radio plays static songs\nRain rehearses on the roof\n"
)


def row(rid, path, lang='en', seed=831001, prompt_index=-1, candidate_index=0):
    import hashlib
    return {
        'id': rid, 'prompt_index': prompt_index, 'candidate_index': candidate_index,
        'lang': lang, 'seed': seed, 'audio_path': str(path),
        'audio_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'target': {'reference_lyrics': LYRICS, 'control_prompt': LYRICS,
                   'tags_full': 'pop,steady beat,male vocals', 'genre_raw': 'pop',
                   'style_target': 'pop,steady beat,male vocals', 'title': '',
                   'source': 'rc74x-cause02 sealed F02 audio'},
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    import subprocess
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor'), str(ROOT),
                    '/tmp/opencode/per_extra']
    import os
    os.environ.setdefault('WSB_ROCM_TORCH_OVERRIDE', '1')
    from mot_infer.eval_worker import PERScorer
    config = json.loads((ROOT / 'configs/evaluation.json').read_text())

    a0_flac, b0_flac = A0 / 'audio.flac', B0 / 'audio.flac'
    # mp3 conversion like the official flow (PERScorer expects the official
    # codec path; keep original flac identity hashes in the receipt)
    import hashlib
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    receipt = {'schema': 'rc74x-cause02-per/1',
               'a0_flac_sha256': sha(a0_flac), 'b0_flac_sha256': sha(b0_flac),
               'asr_config': config['per'], 'lyrics_lines': 8}

    t0 = time.perf_counter()
    # vLLM 0.19.1 ROCm bring-up shim (same as the G03 driver rc5_asr_vllm_native):
    # the amdsmi package lives in the system _rocm_sdk_core share dir; without
    # it on sys.path the platform probe fails in the spawned EngineCore child
    # ("Device string must not be empty" / NotImplementedError).
    sys.path.insert(0, '/data/yue2/environments/per-asr-vllm/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi')
    import vllm.platforms as _vp
    from vllm.platforms import rocm as _rocm
    if type(_vp.current_platform).__name__ == 'UnspecifiedPlatform':
        _vp._current_platform = _rocm.RocmPlatform()
    scorer = PERScorer(ROOT, config)
    receipt['engine_boot_seconds'] = round(time.perf_counter() - t0, 1)
    print(f"[cause02] PERScorer ready in {receipt['engine_boot_seconds']}s", flush=True)

    a0_row = row('cause02_A0_gemv0', a0_flac)
    b0_row = row('cause02_B0_gemv1', b0_flac)

    # 1. batch-of-1 diagnostics
    for name, r in (('a0', a0_row), ('b0', b0_row)):
        t = time.perf_counter()
        res = scorer.score(dict(r))
        receipt[f'batch1_{name}'] = res
        print(f"[cause02] batch1 {name}: per={res.get('per')} edits={res.get('edits')} "
              f"ref={res.get('reference_phonemes')} ({time.perf_counter()-t:.0f}s)", flush=True)

    # 2. matched official batch window (both in one batch)
    t = time.perf_counter()
    res = scorer.score_batch([dict(a0_row), dict(b0_row)])
    receipt['batch2'] = {'a0': res[0], 'b0': res[1]}
    print(f"[cause02] batch2: a0 per={res[0].get('per')} b0 per={res[1].get('per')} "
          f"({time.perf_counter()-t:.0f}s)", flush=True)

    # 3. control: historical frozen WSB audio (engine anchor)
    ctrl_path = Path('/data/yue2/rc71/eval_full/audio/wsb_000_r0_s831001/audio.mp3')
    if ctrl_path.is_file():
        import csv
        hist = None
        # reference lyrics from the historical per receipt
        try:
            hist_row = next(json.loads(l) for l in open('/data/yue2/rc71/eval_full/receipts/wsb_000_r0_s831001/per.json') if False)
        except Exception:
            hist_row = None
        # simpler: reuse the g03 per rows for the same song (zh prompt 0)
        g03 = [json.loads(l) for l in open('/data/yue2/overnight/rc806-rc73c1-rc74/rc74_g03/per_eval/per_manifest.jsonl')]
        m = [g for g in g03 if g['id'] == 'wsb_000_r0_s831001']
        if m:
            c = dict(m[0]); c['audio_path'] = str(ctrl_path)
            t = time.perf_counter()
            res = scorer.score(c)
            receipt['control_wsb000_r0'] = res
            print(f"[cause02] control: per={res.get('per')} "
                  f"(historical g03: 0.031546) ({time.perf_counter()-t:.0f}s)", flush=True)

    (OUT / 'CAUSE02_PER_RECEIPT.json').write_text(json.dumps(receipt, indent=1, default=str))
    print('[cause02] receipt written', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
