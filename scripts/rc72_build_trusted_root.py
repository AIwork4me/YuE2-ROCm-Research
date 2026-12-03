#!/usr/bin/env python3
"""RC7.2 M2.2 — Build the TRUSTED ROOT manifest for independent auditing.

The root binds every layer of the evidence chain to a source that is NOT a
per-candidate receipt:

  generation identity  <- /data/yue2/rc71/generation_identity.json (frozen
                          BEFORE the campaign ran) + majority of campaign
                          receipts must equal it
  runtime tree/model   <- same frozen identity file + live model-file hashes
  prompts contract     <- WSB bundle prompts.jsonl (byte re-hashed now)
  GPU                  <- live rocm-smi/rocminfo probe of THIS host
  evaluator bundle     <- wsb_metrics release.json (byte re-hashed now)
  ASR engine identity  <- per_full/transcripts.engine.json + the canonical
                          scoring_identity object (uniformity enforced)
  metric envs          <- songbench/mulan/allmusiccaps .environment.json
  Q3O judge identity   <- q3o/identity.json (model shards content-hashed)
  selected manifest    <- byte hash of rc7_1_selected_192_manifest.json

Output: reports/w7900_rc7_2/02_TRUSTED_ROOT_MANIFEST.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def object_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def live_gpu() -> dict:
    uuid = subprocess.run(
        ["rocm-smi", "--showuniqueid", "--csv"], capture_output=True, text=True)
    line = [l for l in uuid.stdout.splitlines() if "0x" in l]
    raw = line[0].split(",")[-1].strip().replace("0x", "") if line else None
    # framework uuid form used by receipts: the ASCII sysfs unique-id string
    # hex-encoded and grouped 8-4-4-4-12 ("14588db1c8f9ccba" ->
    # "31343538-3864-6231-6338-663963636261")
    fw = None
    if raw:
        hx = raw.encode("ascii").hex()
        fw = f"{hx[:8]}-{hx[8:12]}-{hx[12:16]}-{hx[16:20]}-{hx[20:]}"
    return {"sysfs_unique_id": raw, "framework_uuid": fw}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--identity-file", type=Path,
                    default=Path("/data/yue2/rc71/generation_identity.json"))
    ap.add_argument("--run-id-file", type=Path,
                    default=Path("/data/yue2/rc71/CAMPAIGN_RUN_ID.txt"))
    ap.add_argument("--wsb", type=Path,
                    default=Path("/data/yue2/benchmark/WildSongBench"))
    ap.add_argument("--eval-dir", type=Path,
                    default=Path("/data/yue2/rc71/eval_full"))
    ap.add_argument("--campaign", type=Path,
                    default=Path("/data/yue2/rc71/runs/rc7_1_wsb_full_20261201T023021Z"))
    ap.add_argument("--models-root", type=Path, default=Path("/data/yue2/models"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or (a.repo / "reports" / "w7900_rc7_2" / "02_TRUSTED_ROOT_MANIFEST.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    ident = json.loads(a.identity_file.read_text())
    run_cfg = json.loads((a.campaign / "run_config.json").read_text())
    run_id = run_cfg.get("run_id") or a.run_id_file.read_text().strip()
    # run id must also match the campaign directory name (independent anchor)
    dir_run_id = a.campaign.name
    ev = a.eval_dir
    gpu = live_gpu()

    # receipts majority cross-check of the frozen identity
    gi_values = set()
    for f in sorted((a.campaign / "receipts").glob("wsb_*.json")):
        gi_values.add(json.loads(f.read_text()).get("generation_identity_sha256"))
    gi_majority = gi_values.pop() if len(gi_values) == 1 else None

    # live model-file hashes (independent of the identity document)
    yue2_model = a.models_root / "YuE2-3B" / "model.safetensors"
    yue2_vae = a.models_root / "YuE2-Vae-legacy" / "model.safetensors"

    # canonical PER scoring identity (uniformity checked by the auditor)
    rows = [json.loads(l) for l in (ev / "per_full" / "rows.jsonl").read_text().splitlines() if l.strip()]
    si_hashes = {object_hash(r["scoring_identity"]) for r in rows}
    si_canonical = object_hash(rows[0]["scoring_identity"]) if len(si_hashes) == 1 else None

    q3o_ident = json.loads((ev / "q3o" / "identity.json").read_text())
    man = ev / "rc7_1_selected_192_manifest.json"

    root = {
        "schema": "rc72/trusted_root/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": {
            "run_id": run_id,
            "run_id_matches_directory": run_id == dir_run_id,
            "run_config_generation_identity": run_cfg.get("generation_identity_sha256"),
            "generation_identity_sha256": ident["generation_identity_sha256"],
            "generation_identity_doc_sha256": sha256_file(a.identity_file),
            "runtime_tree_sha256": ident["runtime"]["upstream_tree"],
            "runtime_commit": ident["runtime"]["upstream_commit"],
            "patch_series_expected_tree": ident["runtime"]["series_expected_tree"],
            "model_sha256": ident["models"]["YuE2-3B"]["model.safetensors"],
            "vae_sha256": ident["models"]["YuE2-Vae-legacy"]["model.safetensors"],
            "gpu_uuid": ident["gpu"]["identity_probe"]["device"]["framework_uuid"],
            "prompts_jsonl_sha256": ident["dataset"]["prompts.jsonl"],
            "receipt_identity_uniform": gi_majority == ident["generation_identity_sha256"],
            "jit_gemv_sha256": ident["jit"]["yue2_gemv_amdgpu_sha256"],
        },
        "live_reverification": {
            "gpu": gpu,
            "gpu_matches": gpu.get("framework_uuid") ==
            ident["gpu"]["identity_probe"]["device"]["framework_uuid"],
            "prompts_jsonl_sha256": sha256_file(a.wsb / "prompts.jsonl"),
            "prompts_match": sha256_file(a.wsb / "prompts.jsonl") ==
            ident["dataset"]["prompts.jsonl"],
            "model_sha256_live": sha256_file(yue2_model),
            "model_matches": sha256_file(yue2_model) ==
            ident["models"]["YuE2-3B"]["model.safetensors"],
            "vae_sha256_live": sha256_file(yue2_vae),
            "evaluator_release_sha256": sha256_file(
                a.wsb / "evaluation" / "wsb_metrics" / "release.json"),
            "generation_identity_doc": sha256_file(a.identity_file),
        },
        "per": {
            "scoring_identity": si_canonical,
            "engine_receipt_sha256": sha256_file(ev / "per_full" / "transcripts.engine.json"),
            "rows_path": str(ev / "per_full" / "rows.jsonl"),
        },
        "metrics": {
            "songbench_environment_sha256": sha256_file(ev / "songbench.environment.json"),
            "mulan_environment_sha256": sha256_file(ev / "mulan.environment.json"),
            "allmusiccaps_environment_sha256": sha256_file(ev / "allmusiccaps.environment.json"),
        },
        "q3o": {
            "identity_sha256": q3o_ident["identity_sha256"],
            "identity_doc_sha256": sha256_file(ev / "q3o" / "identity.json"),
            "model_revision": q3o_ident["model_revision"],
            "judge_source_sha256": q3o_ident["judge_source_sha256"],
            "moe_source_sha256": q3o_ident["moe_source_sha256"],
        },
        "selection": {
            "manifest_sha256": sha256_file(man),
            "selection_rule": json.loads(man.read_text()).get("selection_rule"),
        },
        "contract": {
            "n_prompts": 192,
            "n_candidates": 384,
            "candidate_ids": "wsb_{p:03d}_r{ci}_s{seed}",
            "seed_formula": "[831001, 831019][ci] + p",
            "ode_steps": 32,
            "cot": "full",
        },
    }
    root["live_ok"] = all([
        root["live_reverification"]["gpu_matches"],
        root["live_reverification"]["prompts_match"],
        root["live_reverification"]["model_matches"],
        root["campaign"]["receipt_identity_uniform"],
        root["campaign"]["run_id_matches_directory"],
        root["campaign"]["run_config_generation_identity"] ==
        ident["generation_identity_sha256"],
        si_canonical is not None,
    ])
    out.write_text(json.dumps(root, indent=1, ensure_ascii=False))
    print(json.dumps({"trusted_root": str(out), "live_ok": root["live_ok"],
                      "generation_identity": root["campaign"]["generation_identity_sha256"][:16],
                      "gpu": gpu}, indent=1))
    return 0 if root["live_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
