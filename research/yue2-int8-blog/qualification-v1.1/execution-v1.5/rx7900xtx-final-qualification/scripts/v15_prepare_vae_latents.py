#!/usr/bin/env python3
"""F03 (v1.5): freeze 8 real v1.4 song latents + 1023/1024/1025 boundary crops.

Selection (fixed before any V0/V1 run, deterministic):
  en short   B_p115_c1 1717f  (68.68 s)
  en short   B_p115_c0 1937f  (77.48 s)
  zh short   B_p185_c1 2874f  (114.96 s)
  en medium  B_p105_c0 3862f  (154.48 s)
  zh medium  B_p025_c1 4249f  (169.96 s)
  zh medium  B_p005_c1 5490f  (219.60 s)
  zh long    B_p059_c0 5922f  (236.88 s)  <- also the >=5922 long multi-tile anchor
  en long    B_p164_c1 9000f  (360.00 s)  <- 9-tile multi-tile sequence
Boundary crops (prefix slices) are taken from the frozen en-short B_p115_c1 latent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

REAL_SELECTION = [
    ("B_p115_c1", "short"),
    ("B_p115_c0", "short"),
    ("B_p185_c1", "short"),
    ("B_p105_c0", "medium"),
    ("B_p025_c1", "medium"),
    ("B_p005_c1", "medium"),
    ("B_p059_c0", "long"),
    ("B_p164_c1", "long"),
]
BOUNDARY_SOURCE = "B_p115_c1"
BOUNDARY_FRAMES = (1023, 1024, 1025)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-v14", type=Path,
                    default=Path("/home/rocm/yue2-int8-blog-1.4/state-v14"))
    ap.add_argument("--generation-runs", type=Path, required=True)
    ap.add_argument("--targets-languages", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir
    lat_dir = out / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)

    gen = {}
    for line in args.generation_runs.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            gen[r["slot_id"]] = r
    lang = {int(x["prompt_index"]): x["lang"]
            for x in json.loads(args.targets_languages.read_text())}

    manifest = []
    for slot_id, bucket in REAL_SELECTION:
        rec = gen[slot_id]
        pi, ci = int(rec["prompt_index"]), int(rec["candidate_index"])
        src = args.state_v14 / "wsb" / "candidates" / "B" / f"B_p{pi:03d}_c{ci}" / "latent.npy"
        arr = np.load(src, allow_pickle=False)
        assert arr.ndim == 2 and arr.shape[1] == 64, (slot_id, arr.shape)
        assert arr.dtype == np.float32, (slot_id, arr.dtype)
        T = int(arr.shape[0])
        sha = sha256_file(src)
        exp_sha = rec["artifacts"]["latent.npy"]
        assert sha == exp_sha, (slot_id, sha, exp_sha)
        a = rec["audio"]
        assert a["sample_rate"] == 48000 and a["channels"] == 2 and a["pcm24_subtype"] == "PCM_24"
        assert a["frames"] == T * 1920 - 64, (slot_id, a["frames"], T)
        assert np.isfinite(arr).all()
        lg = lang[pi]
        lid = f"real_{lg}_{bucket}_{T}f"
        dst = lat_dir / f"{lid}.npy"
        shutil.copyfile(src, dst)
        assert sha256_file(dst) == sha
        manifest.append({
            "id": lid, "kind": "real", "bucket": bucket, "language": lg,
            "frames": T, "audio_seconds": round(T * 1920 / 48000.0, 6),
            "source_slot": slot_id, "prompt_index": pi, "candidate_index": ci,
            "source_path": str(src), "path": str(dst), "sha256": sha,
            "source_latent_sha256": sha,
            "formal_audio_flac_sha256": a["flac_sha256"],
            "formal_audio_pcm24_sha256": a["pcm24_int32_samples_sha256"],
            "formal_audio_float32_sha256": a["float32_samples_sha256"],
            "formal_audio_frames": int(a["frames"]),
            "formal_vae_decode_seconds": rec.get("vae_decode_seconds"),
            "formal_vae_write_seconds": rec.get("vae_write_seconds"),
            "latent_absmax": float(np.max(np.abs(arr))),
            "latent_mean": float(arr.mean()), "latent_std": float(arr.std()),
            "multi_tile": bool(T > 1024),
            "n_tiles_core1024": int((T + 1023) // 1024),
        })
        print("REAL", lid, T, "audio_s", round(T * 0.04, 2), "sha", sha[:16])

    # Boundary crops: prefix slice [0:frames] from the frozen en-short real latent.
    base_item = next(x for x in manifest if x["source_slot"] == BOUNDARY_SOURCE)
    base_arr = np.load(base_item["path"], allow_pickle=False)
    for frames in BOUNDARY_FRAMES:
        arr = np.ascontiguousarray(base_arr[:frames], dtype=np.float32)
        assert arr.shape == (frames, 64)
        lid = f"boundary_{frames}"
        dst = lat_dir / f"{lid}.npy"
        np.save(dst, arr)
        manifest.append({
            "id": lid, "kind": "boundary", "bucket": "boundary", "language": "en",
            "frames": frames, "audio_seconds": round(frames * 1920 / 48000.0, 6),
            "source_slot": BOUNDARY_SOURCE, "prompt_index": base_item["prompt_index"],
            "candidate_index": base_item["candidate_index"],
            "source_path": base_item["path"], "path": str(dst),
            "sha256": sha256_file(dst),
            "source_latent_sha256": base_item["sha256"],
            "construction": f"prefix crop [0:{frames}] of frozen real latent {base_item['id']}",
            "multi_tile": bool(frames > 1024),
            "n_tiles_core1024": int((frames + 1023) // 1024),
            "expected_output_frames": int(frames * 1920 - 64),
        })
        print("BOUNDARY", lid, arr.shape, "expected_out", frames * 1920 - 64)

    (out / "latents_manifest.jsonl").write_text(
        "".join(json.dumps(x, sort_keys=True) + "\n" for x in manifest))
    public = {
        "schema": "yue2-v15-vae-latents/1",
        "selection_frozen_before_runs": True,
        "real_count": sum(1 for x in manifest if x["kind"] == "real"),
        "boundary_count": sum(1 for x in manifest if x["kind"] == "boundary"),
        "boundary_source": BOUNDARY_SOURCE,
        "boundary_frames": list(BOUNDARY_FRAMES),
        "language_counts": dict(Counter(x["language"] for x in manifest if x["kind"] == "real")),
        "latents": manifest,
    }
    (out / "latents_public_manifest.json").write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps({"real": public["real_count"], "boundary": public["boundary_count"],
                      "ids": [x["id"] for x in manifest]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())