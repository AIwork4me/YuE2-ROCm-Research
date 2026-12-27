#!/usr/bin/env python3
"""F03 supplementary fixed-evaluator paired validation (only if PCM24 is not bit-identical).

Encodes the V0-decoded (MIOPEN_FIND_MODE unset) audio with the frozen WSB evaluator
ffmpeg/libmp3lame-192k settings and scores it with the frozen PER scorer
(mot_infer.eval_worker.PERScorer, as used by v1.4/v1.5).  V1 audio is bit-identical
to the formal v1.4 candidate audio, so the frozen v1.4 PER values are the V1 side.

Modes: prep (CPU), probe (GPU, must be run under v15_gpu_run.sh).
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, time
from pathlib import Path

EVAL_ROOT = Path("/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm")
SCORES_B = Path("/home/rocm/yue2-int8-blog-1.4/state-v14/wsb/scores/B")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def prep(e: Path, slots: list[str]) -> int:
    A = e / "analysis" / "f03"
    out = A / "supp_per"
    mp3d = out / "v0_audio"
    mp3d.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in (A / "latents_manifest.jsonl").read_text().splitlines() if l.strip()]
    per_song = {}
    for l in (SCORES_B / "per_song.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        per_song[(r["prompt_index"], r["candidate_index"])] = r
    recs = []
    ffmpeg = str(EVAL_ROOT / "bin" / "ffmpeg")
    for m in man:
        if m["kind"] != "real":
            continue
        slot = m["source_slot"]
        if slots and slot not in slots:
            continue
        pi = int(m["prompt_index"]); ci = int(m["candidate_index"])
        base = per_song[(pi, ci)]
        flac = A / "runs" / "V0" / "start1" / f"{m['id']}.flac"
        mp3 = mp3d / f"{slot}.mp3"
        subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(flac), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
        r = dict(base)
        r["audio_path"] = str(mp3)
        r["audio_sha256"] = sha256_file(mp3)
        r["v0_latent_id"] = m["id"]
        r["v0_source_flac_sha256"] = sha256_file(flac)
        r.pop("metrics", None)
        recs.append(r)
    (out / "records_v0.json").write_text(json.dumps(recs, ensure_ascii=False))
    print(json.dumps({"records": len(recs), "slots": [r["id"] for r in recs]}))
    return 0


def probe(e: Path, out_name: str) -> int:
    import os, sys
    os.environ.setdefault("WSB_ROCM_TORCH_OVERRIDE", "1")
    os.environ.setdefault("WSB_ROCM_ASR_BATCH", "1")
    sys.path.insert(0, str(EVAL_ROOT / "src"))
    sys.path.insert(0, str(EVAL_ROOT / "vendor"))
    from mot_infer.eval_worker import configure, PERScorer
    configure(EVAL_ROOT)
    import torch
    config = json.loads((EVAL_ROOT / "configs" / "evaluation.json").read_text())
    recs = json.loads((e / "analysis" / "f03" / "supp_per" / "records_v0.json").read_text())
    torch.manual_seed(config["seed"])
    t0 = time.time()
    scorer = PERScorer(EVAL_ROOT, config)
    load_s = time.time() - t0
    t1 = time.time()
    results = scorer.score_batch(recs)
    score_s = time.time() - t1
    summary = []
    for rec, res in zip(recs, results):
        summary.append({"id": rec["id"], "slot": rec.get("v0_latent_id"),
                        "per": res["per"], "edits": res["edits"],
                        "reference_phonemes": res["reference_phonemes"],
                        "first_pass_per": res.get("first_pass_per"),
                        "selected_asr_repeat": res.get("selected_asr_repeat"),
                        "text": res["asr_repeats"][res.get("selected_asr_repeat", 0)].get("text"),
                        "truncated_repeats": res.get("truncated_repeats")})
    out = {"schema": "yue2-v15-vae-supp-per/1", "load_seconds": round(load_s, 1),
           "score_seconds": round(score_s, 1), "n": len(summary), "results": summary}
    p = e / "analysis" / "f03" / "supp_per" / out_name
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False)[:2000])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["prep", "probe"], required=True)
    ap.add_argument("--slots", nargs="*", default=None)
    ap.add_argument("--out-name", default="supp_per_v0.json")
    a = ap.parse_args()
    if a.mode == "prep":
        return prep(a.e_dir, a.slots or [])
    return probe(a.e_dir, a.out_name)


if __name__ == "__main__":
    raise SystemExit(main())