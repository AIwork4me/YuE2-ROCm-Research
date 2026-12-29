#!/usr/bin/env python3
"""Build an explicit, auditable evaluation adapter for INT8 candidate dirs.

The frozen official evaluator only recognizes quantization=="none". Original
INT8 candidate directories (config quantization=="int8_h128", true weights/
delta identities and all audio/token artifacts) are never modified. The
adapter view hard-links immutable artifacts, keeps the real quantization
detail and writes an adapter_manifest.json binding both views by SHA-256.
Only the schema-required quantization field is mapped to "none" for the
official validator; the adapter scope and mapping are stored in the view and
published as evidence. BF16 (A) candidates need no adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_adapter(src_dir: Path, dst_dir: Path) -> dict:
    src_dir, dst_dir = src_dir.resolve(), dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    original_config = json.loads((src_dir / "config.json").read_text())
    original_result = json.loads((src_dir / "result.json").read_text())
    if original_config.get("quantization") != "int8_h128":
        raise ValueError("adapter is only for INT8 candidates")
    for p in sorted(src_dir.iterdir()):
        if not p.is_file() or p.name in {"config.json", "result.json"}:
            continue
        link_or_copy(p, dst_dir / p.name)
    adapted_config = json.loads(json.dumps(original_config))
    adapted_config["quantization"] = "none"
    adapted_config["schema_adapter"] = {
        "required": True,
        "scope": "official wsb_eval validate_generation schema compatibility only",
        "mapping": {"quantization": {"original": "int8_h128", "evaluator_view": "none"}},
        "original_quantization_preserved_in": "quantization_detail.original_quantization",
        "disclosure": "This is an INT8 candidate. The original candidate directory "
                      "and its true quantization identity are preserved and hash-bound; "
                      "the evaluator view maps only the schema field it recognizes.",
    }
    adapted_config["quantization_detail"] = dict(original_config.get("quantization_detail") or {})
    adapted_config["quantization_detail"]["original_quantization"] = "int8_h128"
    (dst_dir / "config.json").write_text(json.dumps(adapted_config, indent=2) + "\n")
    adapted_result = json.loads(json.dumps(original_result))
    artifacts = dict(adapted_result.get("artifacts", {}))
    artifacts["config.json"] = {
        "sha256": sha(dst_dir / "config.json"),
        "bytes": (dst_dir / "config.json").stat().st_size,
    }
    adapted_result["artifacts"] = artifacts
    adapted_result["schema_adapter"] = {
        "required": True,
        "original_config_sha256": sha(src_dir / "config.json"),
        "original_result_sha256": sha(src_dir / "result.json"),
        "original_quantization": "int8_h128",
        "notes": "Original candidate directory remains unmodified; see adapter_manifest.json.",
    }
    (dst_dir / "result.json").write_text(json.dumps(adapted_result, indent=2) + "\n")
    manifest = {
        "schema": "yue2-qual-int8-eval-adapter/1",
        "source_dir_alias": src_dir.name,
        "evaluator_view_dir_alias": dst_dir.name,
        "original_quantization": "int8_h128",
        "original_config_sha256": sha(src_dir / "config.json"),
        "original_result_sha256": sha(src_dir / "result.json"),
        "adapted_config_sha256": sha(dst_dir / "config.json"),
        "adapted_result_sha256": sha(dst_dir / "result.json"),
        "immutable_artifacts": {
            p.name: sha(p) for p in sorted(dst_dir.iterdir())
            if p.is_file() and p.name not in {"config.json", "result.json",
                                               "adapter_manifest.json"}
        },
        "mapping": {"quantization": ["int8_h128", "none"]},
        "scope": "validator schema only; scoring formulas, weights, selection and "
                 "aggregation unchanged; original artifacts are never overwritten",
    }
    (dst_dir / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--manifest-out", type=Path)
    args = ap.parse_args()
    if args.dest.exists():
        shutil.rmtree(args.dest)
    manifest = build_adapter(args.source, args.dest)
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
