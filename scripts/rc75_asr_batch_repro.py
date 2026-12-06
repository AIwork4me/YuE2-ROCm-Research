#!/usr/bin/env python3
"""RC7.5 F01: minimal ROCm Qwen3-ASR batch-vs-single decode reproducer.

Loads the frozen Qwen3-ASR-1.7B with the official qwen_asr transformers
wrapper, transcribes the same real WildSongBench candidates at an explicit
internal batch size, and records every raw chunk decode (text, token count,
finish reason) plus per-song transcripts. No scorer, no postprocessing.

This isolates the batch>1 cap/empty modes found in RC7.4-Y (32/32 repeats at
4096 tokens, PER 49.88%) from the rest of the evaluator.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-root", type=Path,
                    default=Path("/data/yue2/eval_downloads/asr"))
    ap.add_argument("--songs", nargs="+", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--one-by-one", action="store_true",
                    help="transcribe each song in its own call (batch 1 semantics)")
    a = ap.parse_args()

    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import (normalize_audios, split_audio_into_chunks,
                                          SAMPLE_RATE, MAX_ASR_INPUT_SECONDS)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model = Qwen3ASRModel.from_pretrained(
        str(a.asr_root), dtype=torch.bfloat16,
        max_inference_batch_size=a.batch, max_new_tokens=a.max_new_tokens)
    model.model.to("cuda")
    model.device = model.model.device

    cap = a.max_new_tokens
    raw = []
    original = model.model.generate

    def record(*args, **kwargs):
        outputs = original(*args, **kwargs)
        prompt_len = kwargs["input_ids"].shape[1]
        sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs[0]
        for row_i, row in enumerate(sequences[:, prompt_len:]):
            n = int(row.shape[0])
            ids = [int(t) for t in row.tolist()]
            text = model.processor.decode(row.tolist(), skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
            eos_positions = [i for i, t in enumerate(ids) if t in (151645, 151643)]
            raw.append({"row": row_i, "generated_tokens": n,
                        "first_eos": eos_positions[0] if eos_positions else None,
                        "n_eos": len(eos_positions),
                        "finish_reason": "length" if eos_positions and eos_positions[0] >= cap else "stop",
                        "tokens_head": ids[:48], "tokens_tail": ids[-16:],
                        "text": text})
        return outputs

    model.model.generate = record
    paths = [str(Path(s) / "audio.flac") for s in a.songs]
    counts = [len(split_audio_into_chunks(wav, SAMPLE_RATE, MAX_ASR_INPUT_SECONDS))
              for wav in normalize_audios(paths)]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if a.one_by_one:
        results = []
        for p in paths:
            results.extend(model.transcribe(audio=[p], language=None))
    else:
        results = model.transcribe(audio=paths, language=None)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "rc75-asr-batch-repro/1",
        "batch": a.batch,
        "max_new_tokens": cap,
        "songs": a.songs,
        "chunks_per_song": counts,
        "elapsed_s": elapsed,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "raw_chunks": raw,
        "transcripts": [{"song": s, "language": r.language, "text": r.text}
                        for s, r in zip(a.songs, results)],
    }
    a.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(json.dumps({"batch": a.batch, "elapsed_s": round(elapsed, 1),
                      "raw_chunks": len(raw),
                      "capped": sum(1 for r in raw if r["finish_reason"] == "length"),
                      "first_eos": [r["first_eos"] for r in raw],
                      "empty": sum(1 for r in raw if not r["text"].strip()),
                      "out": str(a.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
