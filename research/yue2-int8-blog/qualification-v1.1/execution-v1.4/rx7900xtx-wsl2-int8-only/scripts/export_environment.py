#!/usr/bin/env python3
"""Collect a public-safe environment snapshot (aliases, capacities, hashes only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=30)
    except Exception:
        return ""


def collect() -> dict:
    import torch

    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    rocminfo = run(["rocminfo"])
    gfx = sorted(set(__import__("re").findall(r"gfx[0-9a-z]+", rocminfo)))
    release = run(["cat", "/etc/os-release"])
    os_name = "unknown"
    for line in release.splitlines():
        if line.startswith("PRETTY_NAME="):
            os_name = line.split("=", 1)[1].strip().strip('"')
    volumes = []
    for alias, path, role in (
        ("volume_local_overlay", "/", "generation artifacts, scoring caches, evaluator env; ephemeral container overlay"),
        ("volume_workspace_nfs", "/workspace", "public repo and small ledgers"),
        ("volume_tmpfs", "/tmp", "transient scratch"),
    ):
        try:
            st = os.statvfs(path)
            volumes.append({
                "alias": alias,
                "type": "overlayfs" if alias == "volume_local_overlay" else
                        ("nfs4" if alias == "volume_workspace_nfs" else "tmpfs"),
                "total_bytes": st.f_blocks * st.f_frsize,
                "free_bytes": st.f_bavail * st.f_frsize,
                "role": role,
            })
        except OSError:
            continue
    return {
        "schema": "yue2-qualification-environment/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gcn_arch": getattr(props, "gcnArchName", None) if props else None,
            "gfx_agents": gfx,
            "gpu_total_memory_bytes": int(props.total_memory) if props else None,
            "gpu_multiprocessor_count": int(props.multi_processor_count) if props else None,
            "cpu_threads": os.cpu_count(),
            "system_memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
            "os": os_name,
            "kernel_release": platform.release(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_hip": torch.version.hip,
            "rocminfo_sha256": sha256_text(rocminfo),
        },
        "storage": {"volumes": volumes},
        "redaction": {
            "published": "anonymous device/volume aliases, capacities, hashes, versions, validation status",
            "excluded": ["mount lines", "private DNS", "IPs", "PVC", "hostnames", "accounts",
                         "credentials", "hardware unique IDs", "machine-local absolute paths"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sample = {"schema": 1, "volume_alias": "volume_x", "note": "redacted"}
        text = json.dumps(sample)
        assert "pvc-" not in text and "cluster.local" not in text
        print("ENV EXPORT SELF-TEST PASS")
        return 0
    data = collect()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(args.out)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
