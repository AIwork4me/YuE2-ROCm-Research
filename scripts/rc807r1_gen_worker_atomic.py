#!/usr/bin/env python3
"""RC807-R.1 R1-03.2 — RC806 GEN_WORKER with the atomic lease/quarantine lifecycle.

Lifecycle (single source of truth, used by every worker):

    slot_lease(parent, slot)                     # 1. lease acquisition (flock)
      -> quarantine_existing(final)              # 2. existing-output validation
      -> quarantine_existing(partial)            # 3. quarantine (no delete, no race)
      -> mkdir partial                           # 4. partial creation
      -> generate(partial)                       # 5. generation (caller-owned)
      -> verify(partial)                         # 6. output verification
      -> lease.promote()                         # 7. atomic no-clobber promotion
                                                   8. lease release (context exit)

The generation/verification bodies are pluggable: the RC806 WSB worker passes
its YuE2 pipeline calls; the test suite passes synthetic bodies. Non-Linux
kernels fail closed (NotImplementedError) — the Windows execution path is NOT
silently emulated.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc807r_atomic_quarantine import slot_lease  # noqa: E402
from rc74y_atomic_promote import promote as promote_slot  # noqa: E402


class WorkerResult(dict):
    pass


def run_slot(parent, slot, generate, verify=None, quarantines=None):
    """Run the full lifecycle for one (parent, slot). Returns WorkerResult.

    ``generate(partial: Path)`` writes the output bundle.
    ``verify(partial: Path)`` validates it (raise on failure).
    ``quarantines(list)`` optional collector for quarantine evidence paths.
    """
    parent = Path(parent)
    partial = parent / (slot + ".partial")
    final = parent / slot
    with slot_lease(parent, slot) as lease:
        # 2. existing-output validation: any pre-existing final bundle is
        # evidence — quarantine it (never delete, never clobber).
        for path in (final, partial):
            q = lease.quarantine_existing(path)
            if q is not None and quarantines is not None:
                quarantines.append(str(q))
        # 4. partial creation inside the lease: no check-then-mkdir race
        partial.mkdir(parents=False, exist_ok=False)
        # 5. generation
        generate(partial)
        # 6. output verification
        if verify is not None:
            verify(partial)
        # 7. atomic promotion (renameat2 RENAME_NOREPLACE: no clobber even
        # against a non-cooperating writer)
        promotion = promote_slot(lease)
        return WorkerResult(status="complete", slot=slot, final=str(final), promotion=promotion)


def wsb_generate_body(spec):
    """The RC806 WSB generation body, unchanged semantics, lease-wrapped.

    Returns (generate, verify) closures for ``run_slot``. The original worker
    logic (pipeline load, request contract assert, save_artifacts,
    verify_result) is preserved verbatim; only the filesystem lifecycle moved
    into ``run_slot``.
    """
    import hashlib

    def sha256_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()

    def generate(partial: Path):
        import json as _json
        row, seed, j = spec["row"], spec["seed"], spec["candidate_index"]
        ident = f"wsb_{row['prompt_index']:03d}_r{j}_s{seed}"
        sys.path.insert(0, spec["ws"] + "/benchmark/WildSongBench/evaluation/wsb_metrics")
        from yue2 import YuE2Pipeline
        from yue2.protocol import SongRequest
        with YuE2Pipeline.from_pretrained(
                "m-a-p/YuE2-3B", revision=spec["model_revision"], vae=spec["vae"],
                vae_revision=spec["vae_revision"], cache_dir=spec.get("cache_dir"),
                backend=spec["backend"], device="cuda:0",
                memory_budget_gib=spec["memory_budget_gib"]) as pipe:
            assert sha256_file(pipe.model_dir / "model.safetensors") == spec["model_sha256"]
            assert sha256_file(pipe.vae_dir / "model.safetensors") == spec["vae_sha256"]
            request = dict(id=ident, style=row["style"], lyrics=row["lyrics"],
                           cot="full", cfg_scale=1.0, seed=seed)
            assert SongRequest(**request).text() == row["generation_prompt"], \
                "request contract violated vs frozen manifest"
            song = pipe(**request)
            song.save_artifacts(partial)

    def verify(partial: Path):
        from yue2.storage import verify_result
        verify_result(partial)

    return generate, verify


def main(argv):
    """CLI entry: python rc807r1_gen_worker_atomic.py '<spec json>'.

    The spec carries the RC806 fields (ws, row, seed, candidate_index, out,
    ...) plus slot/parent derived as in the original worker.
    """
    spec = json.loads(argv[1])
    row, seed, j = spec["row"], spec["seed"], spec["candidate_index"]
    ident = f"wsb_{row['prompt_index']:03d}_r{j}_s{seed}"
    parent = Path(spec["out"]) / "songs"
    parent.mkdir(parents=True, exist_ok=True)
    generate, verify = wsb_generate_body(spec)
    result = run_slot(parent, ident, generate, verify)
    print("RESULT " + json.dumps(dict(result)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
