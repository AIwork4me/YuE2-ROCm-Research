#!/usr/bin/env python3
"""RC7.2 M3.7/M3.13 — Q3O same-audio rescoring with vLLM-parity audio input.

ROOT CAUSE BEING FIXED (03_Q3O_ROOT_CAUSE_REPORT.md):
  The RC7.1 ROCm judge (scripts/rc5_q3o_judge.py) passed the audio through
  Qwen3OmniMoeProcessor WITHOUT `truncation=False`. transformers'
  WhisperFeatureEvaluator (sic: Extractor) then truncated every song to its
  default 30 s window (n_samples = chunk_length 30 s x 16 kHz), so the judge
  only ever heard the first 30 seconds of 3-6 minute songs — mostly
  instrumental intros. The OFFICIAL vLLM judge does NOT truncate
  (vllm/model_executor/models/qwen3_omni_moe_thinker.py: pads the waveform
  to a hop multiple, defaults truncation=False, then overrides
  feature_attention_mask with ones(num_frame)).

  Measured on wsb_112_r1 (355.0 s): RC7.1 path -> 3000 frames / 390 audio
  tokens (30 s); truncation=False -> 35496 frames / 4614 audio tokens.

This script re-runs the SAME judge (weights, prompts, decoding, MoE
placement, tie-break policy, official scorer path) on the SAME MP3 bytes
with the vLLM-parity audio input:
  1. waveform padded to a multiple of hop_length (160)
  2. processor called with truncation=False
  3. feature_attention_mask overridden to ones(num_frame) exactly as vLLM

Everything else is imported UNCHANGED from scripts/rc5_q3o_judge.py; the
run identity additionally binds this adapter's source hash and the
audio-processing mode, so receipts can never be confused with RC7.1's.

Usage (inside the official metrics venv):
  python scripts/rc72_q3o_rescore.py --evaluator-root <wsb_metrics> \
      --rows q3o_rows.jsonl --out <dir> [--ids a,b] [--gpu-layers 34]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import rc5_q3o_judge as J  # noqa: E402  (unmodified RC7.1 judge machinery)


def pad_to_hop_length(audio, hop_length: int):
    import numpy as np
    length = len(audio)
    if length % hop_length == 0:
        return audio
    pad = hop_length - (length % hop_length)
    return np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])


def vllm_audio_num_frames(audio_length: int, hop_length: int) -> int:
    """vLLM qwen3_omni_moe_thinker._call_hf_processor semantics."""
    if audio_length % hop_length == 0:
        return audio_length // hop_length
    return audio_length // hop_length - 1


def patched_generate_text(self, conversation, audio_path, max_tokens):
    """Rc5HfQwenJudge._generate_text with the vLLM-parity audio input.

    Identical to the original except the three audio-input changes; the
    timing/metadata receipt is kept so receipts stay comparable.
    """
    import numpy as np
    import torch
    prompt = self.processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True)
    audios, images, videos = self._process_mm_info(
        conversation, use_audio_in_video=False)
    if not audios:
        raise ValueError(f"failed to load audio: {audio_path}")
    hop = self.processor.feature_extractor.hop_length
    y = audios[0]
    if not isinstance(y, np.ndarray):
        y = np.asarray(y)
    y = pad_to_hop_length(y, hop)
    num_frame = vllm_audio_num_frames(len(y), hop)
    inputs = self.processor(
        text=[prompt], audio=[y], images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=False,
        truncation=False)
    # vLLM parity: authoritative frame mask, independent of the FE
    inputs["feature_attention_mask"] = torch.ones(
        (1, num_frame), dtype=torch.int32)
    meta = {"prompt_tokens": int(inputs["input_ids"].shape[1]),
            "audio_frames": int(num_frame),
            "audio_seconds_full": round(len(y) / 16000, 2),
            "audio_tokens": int(sum(
                1 for t in inputs["input_ids"][0].tolist() if t == 151675)),
            "prompt": prompt}
    model = self.model
    target = self.device
    marks = {}

    class _Timer(torch.nn.Module):
        def __call__(self, input_ids, scores):
            now = time.time()
            marks.setdefault("steps", 0)
            marks["steps"] += 1
            marks.setdefault("t_step1", now)
            marks["t_last"] = now
            return scores

    moved = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            dt = torch.bfloat16 if v.is_floating_point() else None
            moved[k] = v.to(target, dtype=dt) if dt else v.to(target)
        else:
            moved[k] = v
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**moved, do_sample=False, max_new_tokens=max_tokens,
                             use_audio_in_video=False,
                             logits_processor=[_Timer()],
                             eos_token_id=self.THINKER_EOS_TOKEN_ID)
    gen_s = time.time() - t0
    steps = marks.get("steps", 0)
    if steps > 1:
        meta["prefill_seconds"] = round(marks["t_step1"] - t0, 2)
        meta["decode_seconds"] = round(marks["t_last"] - marks["t_step1"], 2)
        meta["decode_seconds_per_token"] = round(
            (marks["t_last"] - marks["t_step1"]) / (steps - 1), 4)
    n_in = moved["input_ids"].shape[1]
    cont = out[0][n_in:] if out.dim() == 2 else out.sequences[0][n_in:]
    n_tok = int(cont.shape[0])
    meta["generated_token_ids_sha256"] = hashlib.sha256(
        json.dumps(cont.tolist()).encode()).hexdigest()
    meta["input_ids_sha256"] = hashlib.sha256(
        json.dumps(moved["input_ids"][0].tolist()).encode()).hexdigest()
    text = self.processor.batch_decode(
        cont[None], skip_special_tokens=True,
        clean_up_tokenization_spaces=False)[0]
    meta.update({"generated_tokens": n_tok,
                 "generation_seconds": round(gen_s, 2),
                 "finish_reason": "length" if n_tok >= max_tokens else "stop",
                 "tokens_per_second": round(n_tok / gen_s, 2) if gen_s else None,
                 "peak_vram_bytes": int(torch.cuda.max_memory_allocated())
                 if torch.cuda.is_available() else None})
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return text, meta


def compute_patched_identity(evaluator_root, cfg, gpu_layers, attn,
                             cpu_threads, torch_ver, hip, transformers_ver,
                             log=print):
    ident = J.compute_run_identity(
        evaluator_root, cfg, gpu_layers, attn, cpu_threads, torch_ver, hip,
        transformers_ver, log=log)
    ident["judge_source_sha256"] = J.sha_file(Path(J.__file__))
    ident["rescore_adapter_sha256"] = J.sha_file(Path(__file__))
    ident["audio_processing"] = (
        "vllm-parity-full-length: pad_to_hop_length(160) + "
        "truncation=False + feature_attention_mask=ones(num_frame) "
        "(RC7.1 defect: WhisperFE 30 s default truncation)")
    ident["equivalence_claim"] = (
        "NONE as engine; audio INPUT semantics now match the official "
        "vLLM judge (no truncation). Official engine remains vLLM 0.14.0 "
        "+ FlashAttention 2.8.3 on CUDA.")
    ident["identity_sha256"] = J.object_hash(
        {k: v for k, v in ident.items()
         if k not in ("identity_sha256", "created_at_utc")})
    return ident


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluator-root", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-layers", type=int, default=34)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    os.environ["RC5_EVALUATOR_ROOT"] = str(a.evaluator_root)
    sys.path[:0] = [str(a.evaluator_root / "src"),
                    str(a.evaluator_root / "vendor"), str(a.evaluator_root)]

    # surgical patch: only the audio-input construction changes
    J.Rc5HfQwenJudge._generate_text = patched_generate_text

    a.out.mkdir(parents=True, exist_ok=True)
    log_f = open(a.out / "judge.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    import wsb_q3o  # noqa: F401  (hash-pinned official scorer)
    probe, cfg = J.build_official_scorer(a.evaluator_root, judge=None, log=log)
    log("[q3o-rescore] official protocol checks passed "
        "(frozen weights, config, runtime hashes, revision)")
    judge = J.Rc5HfQwenJudge(a.evaluator_root, cfg, a.gpu_layers, a.attn, log=log)
    scorer, cfg = J.build_official_scorer(a.evaluator_root, judge=judge, log=log)
    identity = compute_patched_identity(
        a.evaluator_root, cfg, a.gpu_layers, a.attn,
        judge.placement["moe_placement"]["cpu_threads"],
        judge.placement["torch"], judge.placement["hip"],
        judge.placement["transformers"], log=log)
    ident_path = a.out / "identity.json"
    if ident_path.is_file():
        prev = json.loads(ident_path.read_text())
        drift = J.identity_drift(prev, identity)
        if drift:
            log("FATAL: output dir belongs to a different judge identity")
            return 3
        log("[q3o-rescore] resume: identity matches")
    else:
        J.atomic_write_json(ident_path, identity)
        log(f"[q3o-rescore] run identity {identity['identity_sha256'][:16]}")
    J.atomic_write_json(a.out / "runtime_receipt.json", {
        "schema": "rc72/q3o-rescore-runtime/1",
        "judge": "Rc5HfQwenJudge + vLLM-parity full-length audio input",
        "audio_input_contract": identity["audio_processing"],
        "placement": judge.placement,
        "q3o_config": cfg,
        "identity_sha256": identity["identity_sha256"],
        "rc71_legacy_identity": "e1f616505045e7d8c8ffc010034bc0caab8bef21df726cc0fb7ce1cc9c442286",
        "official_engine": "vLLM 0.14.0 + flash-attn 2.8.3 on an 80 GB CUDA GPU (NOT used here)",
        "evaluator_bundle_sha256": J.sha_file(a.evaluator_root / "release.json")})

    rows = [json.loads(l) for l in a.rows.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: (int(r["prompt_index"]), int(r["candidate_index"])))
    if a.ids:
        want = set(a.ids.split(","))
        rows = [r for r in rows if r["id"] in want]
    if a.limit:
        rows = rows[:a.limit]
    results, failed = [], 0
    audio_sha_cache: dict[str, str] = {}
    for n, row in enumerate(rows, 1):
        rid = row["id"]
        dest = a.out / "receipts" / rid / "q3o.json"
        audio_path = Path(row["audio_path"])
        audio_sha = audio_sha_cache.get(str(audio_path))
        if audio_sha is None and audio_path.is_file():
            audio_sha = J.sha_file(audio_path)
            audio_sha_cache[str(audio_path)] = audio_sha
        declared = row.get("audio_sha256")
        if declared and audio_sha and declared != audio_sha:
            log(f"FATAL: {rid}: audio bytes changed since prepare_inputs")
            return 3
        if dest.is_file():
            prev = json.loads(dest.read_text())
            ok, why = J.receipt_reusable(prev, identity["identity_sha256"],
                                         audio_sha or "")
            if ok:
                results.append(prev)
                log(f"{n}/{len(rows)} {rid}: reuse ({why}) "
                    f"q3o={(prev.get('scores') or {}).get('q3o')}")
                continue
            keep = dest.with_name(
                f"q3o.superseded-{time.strftime('%Y%m%dT%H%M%SZ')}-{why}.json")
            os.replace(dest, keep)
        import rc5_q3o_moe as _moe
        _moe.reset_tie_stats()
        t0 = time.time()
        try:
            res = scorer.score(row)  # official code path, full audio now
        except Exception as exc:  # noqa: BLE001
            import traceback
            res = {"status": "failed",
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(),
                   "raw_decode": list(scorer.capture or [])}
        res["seconds"] = round(time.time() - t0, 2)
        res["judge_provider"] = "rc72_hf_transformers_rocm_fullaudio"
        res["resources"] = J._proc_resources()
        res["row_id"] = rid
        res["audio_sha256"] = audio_sha
        res["identity_sha256"] = identity["identity_sha256"]
        res["judge_identity"] = {k: identity[k] for k in
                                 ("judge_source_sha256", "rescore_adapter_sha256",
                                  "moe_source_sha256", "model_revision",
                                  "prompt_sha256", "decoding_config_sha256",
                                  "audio_processing", "precision",
                                  "attention_backend", "torch_version",
                                  "placement_config", "tie_break_policy")}
        res["routing_tie_stats"] = _moe.read_tie_stats()
        J.atomic_write_json(dest, res)
        results.append(res)
        failed += res["status"] == "failed"
        score = (res.get("scores") or {}).get("q3o")
        rd = (res.get("raw_decode") or [{}])[-1]
        log(f"{n}/{len(rows)} {rid}: {res['status']} q3o={score} "
            f"audio_frames={rd.get('audio_frames')} tokens={rd.get('generated_tokens')} "
            f"prefill={rd.get('prefill_seconds')}s decode={rd.get('decode_seconds')}s "
            f"total={res['seconds']}s"
            + (f" ERR {res['error'][:100]}" if res["status"] == "failed" else ""))
    done = [r for r in results if r["status"] == "complete"
            and (r.get("scores") or {}).get("q3o") is not None]
    summary = {
        "schema": "rc72/q3o-rescore-summary/1",
        "protocol": "WSB-paper-Control-20260905-frozen-candidate-weights "
                    "(frozen weights, traditional-key MIREX override, 0-5)",
        "judge_provider": "rc72_hf_transformers_rocm_fullaudio",
        "audio_processing": identity["audio_processing"],
        "identity_sha256": identity["identity_sha256"],
        "rows": len(rows),
        "complete": sum(1 for r in results if r["status"] == "complete"),
        "failed": failed,
        "scored": len(done),
        "q3o_mean_0_5": (round(sum(r["scores"]["q3o"] for r in done) / len(done), 6)
                         if done else None),
        "mean_seconds": round(
            sum(r.get("seconds", 0) for r in results) / max(1, len(results)), 2),
        "ids": [r.get("row_id") for r in results],
    }
    J.atomic_write_json(a.out / "summary.json", summary)
    log(json.dumps({k: summary[k] for k in
                    ("rows", "complete", "failed", "scored", "q3o_mean_0_5")}))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
