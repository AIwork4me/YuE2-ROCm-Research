#!/usr/bin/env python3
"""Retrospective redaction of the PR #55 public JSON evidence (documented change).

Preserves all numerical/scientific fields and the fields referenced by the old
CLAIMS.csv; replaces mount lines, internal paths and host/device identifiers
with anonymous aliases. Idempotent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def redact_environment(d: dict) -> dict:
    d = dict(d)
    for key in ("workspace_mount", "nfs_mount", "persistent_root", "nfs_persistent_dir"):
        d.pop(key, None)
    d["volume_alias"] = "volume_workspace_nfs"
    d["archive_root_alias"] = "volume_archive:yue2-int8-blog-w7900-20261223"
    if "workspace_free_bytes" in d:
        d["volume_free_bytes_at_capture"] = d.pop("workspace_free_bytes")
    d["redaction_note"] = ("Retrospective redaction of mount source/DNS/IP/PVC and local paths; "
                           "numeric claims and model pins unchanged.")
    return d


def redact_nfs(d: dict) -> dict:
    d = dict(d)
    for key in ("nfs_mount", "persistent_root"):
        d.pop(key, None)
    d["volume_alias"] = "volume_workspace_nfs"
    d["archive_root_alias"] = "volume_archive:yue2-int8-blog-w7900-20261223"
    if "free_bytes" in d:
        d["volume_free_bytes_at_capture"] = d.pop("free_bytes")
    d["redaction_note"] = ("Retrospective redaction of mount line/local path; roundtrip hash "
                           "and byte counts unchanged.")
    return d


def redact_archive(d: dict) -> dict:
    d = dict(d)
    for key in ("persistent_root", "nfs_mount"):
        d.pop(key, None)
    d["volume_alias"] = "volume_workspace_nfs"
    d["archive_root_alias"] = "volume_archive:yue2-int8-blog-w7900-20261223"
    d["redaction_note"] = ("Retrospective redaction of mount line/local path; sizes and hashes unchanged.")
    return d


def redact_serve_config(d: dict) -> dict:
    text = json.dumps(d)
    for old, new in (
        ("/root/work/sglang-yue2", "runtime/sglang"),
        ("/root/work/flash-float-jit-kernels", "runtime/flash-float-jit"),
        ("/root/work/torch_extensions", "runtime/torch_extensions"),
        ("/root/work/server_out", "runtime/server_out"),
        ("/root/work/logs", "runtime/logs"),
        ("/root/work/bin", "runtime/bin"),
        ("/root/models_int8/yue2-3b", "models/int8/yue2-3b"),
        ("/root/models_int8", "models/int8"),
        ("/root/models", "models"),
    ):
        text = text.replace(old, new)
    d = json.loads(text)
    d["path_aliases_note"] = "Machine-local absolute paths replaced by logical aliases; numeric fields unchanged."
    return d


def redact_generic_paths(d: dict) -> dict:
    text = json.dumps(d)
    for old, new in (
        ("/root/models/YuE2-3B-int8-h128", "models/int8/yue2-3b"),
        ("/root/models/YuE2-3B", "models/yue2-3b"),
        ("/root/models/YuE2-Vae", "models/yue2-vae"),
        ("/sys/class/drm/card3/device/mem_info_vram_used", "drm_gpu_device:mem_info_vram_used"),
        ("/workspace/yue2-int8-blog-persistent", "volume_archive:yue2-int8-blog-w7900-20261223"),
    ):
        text = text.replace(old, new)
    return json.loads(text)


RULES = {
    "environment.json": redact_environment,
    "nfs_validation.json": redact_nfs,
    "NFS_RAW_ARCHIVE.json": redact_archive,
    "serve_config_bf16.json": redact_serve_config,
    "serve_config_int8.json": redact_serve_config,
    "trace_meta_bf16.json": redact_generic_paths,
    "trace_meta_int8.json": redact_generic_paths,
    "memory_baseline.json": redact_generic_paths,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    changed = []
    for name, fn in RULES.items():
        matches = list(args.package.rglob(name))
        for path in matches:
            if path.parent.name not in {"phase0", "manifests", "kernel"} and name != "environment.json":
                continue
            original = json.loads(path.read_text(encoding="utf-8"))
            updated = fn(original)
            if updated != original:
                changed.append(str(path.relative_to(args.package)))
                if args.write:
                    path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(json.dumps({"changed": changed, "mode": "write" if args.write else "dry-run"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
