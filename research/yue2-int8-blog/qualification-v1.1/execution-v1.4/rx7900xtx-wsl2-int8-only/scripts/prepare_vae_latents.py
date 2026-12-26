#!/usr/bin/env python3
"""Freeze >=8 real NAR latents from the current round + 1023/1024/1025 boundaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanism-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_root
    lat_dir = out / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    pool = []
    for run_dir in sorted(args.mechanism_root.glob("runs/*/*")):
        meta_p = run_dir / "meta.json"
        lat_p = run_dir / "artifacts" / "latent.npy"
        if not meta_p.is_file() or not lat_p.is_file():
            continue
        meta = json.loads(meta_p.read_text())
        arr = np.load(lat_p, allow_pickle=False)
        if arr.ndim != 2 or arr.shape[1] != 64:
            continue
        spec = meta.get("spec", {})
        pool.append({
            "source": "mechanism_run", "run_alias": f"{meta['arm']}/{meta['spec_id']}",
            "arm": meta["arm"], "spec_id": meta["spec_id"], "group": meta.get("group"),
            "language": spec.get("language"), "natural_case": spec.get("natural_case"),
            "frames": int(arr.shape[0]), "sha256": sha_file(lat_p),
            "path": str(lat_p), "seed": spec.get("seed"),
        })
    # include real NAR warmup latents (current round) for zh/en/long coverage
    for wdir in sorted((args.mechanism_root / "warmups").glob("*/*")):
        lat_p = wdir / "artifacts" / "latent.npy"
        resp_p = wdir / "response.json"
        if not lat_p.is_file() or not resp_p.is_file():
            continue
        try:
            resp = json.loads(resp_p.read_text())
            arr = np.load(lat_p, allow_pickle=False)
        except Exception:
            continue
        if arr.ndim != 2 or arr.shape[1] != 64:
            continue
        arm = wdir.parent.name
        group = wdir.name.rsplit("_w", 1)[0]
        lang = "zh" if "span" in json.dumps(resp) else None
        # infer language from group/warmup source: natural warmup uses first natural spec (zh_short)
        if group == "natural_ode32_4096":
            lang = "zh"
        elif group == "length_ode32_2048":
            lang = "en"
        elif group == "main_ode32_1024":
            lang = "en"
        elif group == "aux_ode2_1024":
            lang = "en"
        pool.append({
            "source": "mechanism_warmup", "run_alias": f"{arm}/{wdir.name}",
            "arm": arm, "spec_id": wdir.name, "group": "warmup_"+group,
            "language": lang, "natural_case": "warmup",
            "frames": int(arr.shape[0]), "sha256": sha_file(lat_p),
            "path": str(lat_p), "seed": 999001,
        })
    # deduplicate identical latent bytes while retaining diversity
    dedup = {}
    for item in pool:
        dedup.setdefault(item["sha256"], item)
    pool = list(dedup.values())
    chosen = []
    used = set()

    def take(pred, count=1, sort_key=None):
        cands = [x for x in pool if x["sha256"] not in used and pred(x)]
        if sort_key:
            cands.sort(key=sort_key)
        for x in cands[:count]:
            chosen.append(x); used.add(x["sha256"])

    # natural varied zh/en short/long where available
    take(lambda x: x["group"] in ("natural_ode32_4096", "warmup_natural_ode32_4096") and x.get("language") == "zh"
         and x["frames"] >= 1500, 1, lambda x: abs(x["frames"] - max(1500, x["frames"])))
    take(lambda x: x["group"] in ("natural_ode32_4096", "warmup_natural_ode32_4096") and x.get("language") == "en"
         and x["frames"] >= 1500, 1)
    take(lambda x: x["group"] in ("natural_ode32_4096", "warmup_natural_ode32_4096") and x.get("language") == "zh"
         and x["frames"] < 1500, 1)
    take(lambda x: x["group"] in ("natural_ode32_4096", "warmup_natural_ode32_4096") and x.get("language") == "en"
         and x["frames"] < 1500, 1)
    # near 1024 and near 2048 from any real runs
    take(lambda x: 950 <= x["frames"] <= 1100, 2, lambda x: (abs(x["frames"] - 1024), x["spec_id"]))
    take(lambda x: 1850 <= x["frames"] <= 2150, 2, lambda x: (abs(x["frames"] - 2048), x["spec_id"]))
    # longest multi-tile real latent
    take(lambda x: x["frames"] >= 2200, 2, lambda x: -x["frames"])
    # fill up to at least 8 with diverse frame counts
    while len(chosen) < 8:
        cands = sorted([x for x in pool if x["sha256"] not in used],
                       key=lambda x: (abs(x["frames"] - 1024), x["run_alias"]))
        if not cands:
            break
        chosen.append(cands[0]); used.add(cands[0]["sha256"])
    manifest = []
    for idx, item in enumerate(chosen):
        lid = f"real_{idx+1:02d}_{item['group']}_{item['frames']}f"
        dst = lat_dir / f"{lid}.npy"
        shutil.copyfile(item["path"], dst)
        manifest.append({
            "id": lid, "kind": "real", "frames": item["frames"],
            "group": item["group"], "language": item["language"],
            "source_run": item["run_alias"], "seed": item["seed"],
            "path": str(dst), "sha256": sha_file(dst),
        })
    # artificial exact boundaries from a fixed real 1024-frame source if present
    base_item = next((x for x in chosen if x["frames"] >= 1024), chosen[0])
    base_arr = np.load(base_item["path"], allow_pickle=False)
    for frames in (1023, 1024, 1025):
        lid = f"boundary_{frames}"
        arr = base_arr[:frames].copy()
        if arr.shape[0] < frames:
            need = frames - arr.shape[0]
            arr = np.concatenate([arr, base_arr[:need]], axis=0)
        dst = lat_dir / f"{lid}.npy"
        np.save(dst, arr.astype(np.float32))
        manifest.append({
            "id": lid, "kind": "boundary", "frames": frames,
            "source_path": base_item["path"], "construction":
                "crop/pad-1-frame from fixed real latent " + base_item["run_alias"],
            "path": str(dst), "sha256": sha_file(dst),
        })
    (out / "latents_manifest.jsonl").write_text(
        "".join(json.dumps(x, sort_keys=True) + "\n" for x in manifest))
    public = {
        "schema": "yue2-qual-vae-latents/1",
        "real_count": sum(1 for x in manifest if x["kind"] == "real"),
        "boundary_count": sum(1 for x in manifest if x["kind"] == "boundary"),
        "latents": [{k: v for k, v in x.items() if k not in {"path", "source_path"}}
                    for x in manifest],
    }
    (out / "latents_public_manifest.json").write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps({"real": public["real_count"], "boundary": public["boundary_count"],
                      "ids": [x["id"] for x in manifest]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
