#!/usr/bin/env python3
"""Build evaluation_inputs.jsonl for completed candidate dirs (A/B).

For B (INT8) an explicit schema adapter view is materialized and bound by
hashes; A uses original candidate dirs. No missing candidate is fabricated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q / "scripts"))
from make_eval_adapter import build_adapter  # noqa: E402


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter-root", type=Path)
    ap.add_argument("--adapter-manifests", type=Path)
    args = ap.parse_args()
    cand_root = args.state_root / "candidates" / args.arm
    rows = []
    adapter_entries = []
    for d in sorted(cand_root.iterdir()) if cand_root.is_dir() else []:
        if not d.is_dir() or d.name.endswith(".partial") or not (d / "result.json").is_file():
            continue
        req = json.loads((d / "request.json").read_text())
        res = json.loads((d / "result.json").read_text())
        if res.get("status") != "complete":
            continue
        parts = d.name.split("_")
        prompt_index = int(parts[1].lstrip("p"))
        candidate_index = int(parts[2].lstrip("c"))
        seed = int(req["seed"])
        if args.arm == "B":
            if args.adapter_root is None:
                raise SystemExit("--adapter-root required for arm B")
            view = args.adapter_root / d.name
            manifest = build_adapter(d, view)
            adapter_entries.append({"slot_id": d.name, **manifest})
            folder = view
        else:
            folder = d
        import os as _os
        rel = _os.path.relpath(folder.resolve(), args.out.resolve().parent)
        rows.append({"prompt_index": prompt_index, "candidate_index": candidate_index,
                     "seed": seed, "path": rel,
                     "audio_flac_sha256": sha(folder / "audio.flac"),
                     "candidate_dir_sha256": sha(folder / "result.json")})
    rows.sort(key=lambda r: (r["prompt_index"], r["candidate_index"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(args.out)
    if adapter_entries and args.adapter_manifests:
        args.adapter_manifests.parent.mkdir(parents=True, exist_ok=True)
        args.adapter_manifests.write_text(
            "".join(json.dumps(x, sort_keys=True) + "\n" for x in adapter_entries))
    print(json.dumps({"arm": args.arm, "candidates": len(rows), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
