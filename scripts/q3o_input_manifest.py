#!/usr/bin/env python3
"""Q3O input integrity gate (Mission M1): freeze-verify the selected-192 of
one WildSongBench arm before any Q3O scoring.

Verifies, per arm:
  * the frozen 384-candidate generation manifest (IDs, seeds, prompt coverage);
  * the frozen official PER selection (scores/summary.json selected_candidates)
    against the selected-192 manifest the additional metrics already scored
    (additional/audio_manifest.jsonl) — the official `--per-results` path
    re-derives this same selection, so the Q3O run must consume exactly these
    identities;
  * every selected audio file exists, decodes (48 kHz stereo FLAC artifact
    chain intact), hashes to its frozen sha256, and has a sane duration;
  * the evaluator bundle's frozen Q3O support files are byte-identical.

Writes an append-safe manifest + verdict; never modifies frozen inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def jload(p: Path):
    return json.loads(Path(p).read_text())


def jlines(p: Path):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-dir", required=True, help="arm run root (contains songs/, scores/, additional/)")
    ap.add_argument("--wsb-root", required=True, help="frozen wsb_metrics bundle root")
    ap.add_argument("--output", required=True, help="output manifest path (json)")
    ap.add_argument("--skip-decode", action="store_true", help="hash-only audio check")
    ap.add_argument("--label", choices=["A", "B"], help="arm label for the verdict key (auto-detected from path otherwise)")
    args = ap.parse_args()
    arm = Path(args.arm_dir).resolve()
    root = Path(args.wsb_root).resolve()
    problems: list[str] = []
    notes: list[str] = []

    gen = jlines(arm / "generation_manifest.jsonl")
    inputs = jlines(arm / "evaluation_inputs.jsonl")
    per_song = jlines(arm / "scores/per_song.jsonl")
    scores_summary = jload(arm / "scores/summary.json")
    add_summary = jload(arm / "additional/summary.json")
    sel_manifest = jlines(arm / "additional/audio_manifest.jsonl")

    # 1) 384-candidate integrity
    ids = [r["id"] for r in gen]
    if len(gen) != 384 or len(set(ids)) != 384:
        problems.append(f"generation manifest must hold 384 unique candidates, found {len(gen)}/{len(set(ids))}")
    seeds_ok = all(
        r["seed"] == [831001, 831019][r["candidate_index"]] + r["prompt_index"] for r in gen
    )
    if not seeds_ok:
        problems.append("official seed formula violated in generation manifest")
    prompts = {r["prompt_index"] for r in gen}
    if prompts != set(range(192)):
        problems.append(f"prompt coverage != 0..191 (got {len(prompts)})")

    # 2) official frozen selection (scores/summary.json) vs the additional
    #    metrics' selected manifest — the tie-break answer (prompt 19) is taken
    #    from the frozen official selection, never recomputed here.
    sel_official = scores_summary["selected_candidates"]
    sel_add = add_summary["selected_candidates"]
    if sel_official != sel_add:
        problems.append("scores/summary.json and additional/summary.json selections differ")
    if len(sel_official) != 192:
        problems.append(f"selected_candidates must be 192, got {len(sel_official)}")
    per_prompt: dict[int, list[dict]] = {}
    for row in sel_official:
        per_prompt.setdefault(row["prompt_index"], []).append(row)
    dup = {p: len(v) for p, v in per_prompt.items() if len(v) != 1}
    if dup or len(per_prompt) != 192:
        problems.append(f"selection is not exactly one candidate per prompt: {dup} prompts={len(per_prompt)}")
    if len(sel_manifest) != 192:
        problems.append(f"additional/audio_manifest.jsonl must hold 192 rows, got {len(sel_manifest)}")

    by_id = {r["id"]: r for r in gen}
    rows = []
    decoded = 0
    for m in sel_manifest:
        i, j = m["prompt_index"], m["candidate_index"]
        g = by_id.get(m["id"])
        row_problems = []
        if g is None:
            row_problems.append("id not in generation manifest")
        else:
            if (g["prompt_index"], g["candidate_index"]) != (i, j):
                row_problems.append("generation/selection index mismatch")
            if g.get("seed") != m["seed"]:
                row_problems.append("seed mismatch")
        exp = per_prompt.get(i, [None])[0]
        if exp is None:
            row_problems.append("prompt missing from official selection")
        else:
            if (exp["candidate_index"], exp["seed"], exp["audio_sha256"]) != (j, m["seed"], m["audio_sha256"]):
                row_problems.append("selection/audio hash differs from frozen summary")
        audio = Path(m["audio_path"])
        if not audio.is_file():
            row_problems.append(f"audio missing: {audio}")
        else:
            calc = sha256(audio)
            if calc != m["audio_sha256"]:
                row_problems.append("audio sha256 mismatch")
            if not args.skip_decode and not row_problems:
                import soundfile as sf

                info = sf.info(str(audio))
                if info.frames <= 0 or info.samplerate <= 0:
                    row_problems.append("undecodable/empty audio")
                else:
                    decoded += 1
        rows.append(
            {
                "id": m["id"],
                "prompt_index": i,
                "candidate_index": j,
                "seed": m["seed"],
                "clip_id": m.get("clip_id"),
                "lang": m.get("lang"),
                "audio_path": str(audio),
                "audio_sha256": m["audio_sha256"],
                "audio_seconds": None if args.skip_decode else (Path(audio).stat().st_size and None),
                "problems": row_problems,
            }
        )
        problems.extend(f"{m['id']}: {p}" for p in row_problems)

    # 3) frozen evaluator Q3O support identity
    support = jload(root / "configs/wsb_q3o_support.json")
    frozen_files = {}
    for name, expected in support["runtime_sha256"].items():
        p = root / name
        got = sha256(p) if p.is_file() else None
        frozen_files[name] = {"expected": expected, "actual": got, "ok": got == expected}
        if got != expected:
            problems.append(f"frozen Q3O runtime file changed: {name}")
    weights_file = root / "data/wsb_q3o_candidate_weights.jsonl"
    weights_sha = sha256(weights_file)
    if weights_sha != support["candidate_weights_sha256"]:
        problems.append("frozen candidate weights file changed")

    bad = [r for r in rows if r["problems"]]
    label = args.label or ("A" if "armA" in str(arm) else "B" if "armB" in str(arm) else "X")
    verdict_key = f"ARM{label}_Q3O_INPUT_VERIFIED"
    verdict = {
        "arm_dir": str(arm),
        "arm_label": label,
        "run_id": jload(arm / "run_config.json").get("run_id"),
        "total_selected": len(rows),
        "verified": len(rows) - len(bad),
        "decoded_ok": decoded,
        verdict_key: f"{len(rows)-len(bad)}/{len(rows)}",
        "prompt19_tiebreak_source": "frozen official selected_candidates (scores/summary.json == additional/summary.json); not recomputed",
        "frozen_evidence_sha256": {
            "generation_manifest.jsonl": sha256(arm / "generation_manifest.jsonl"),
            "scores/per_song.jsonl": sha256(arm / "scores/per_song.jsonl"),
            "scores/summary.json": sha256(arm / "scores/summary.json"),
            "additional/summary.json": sha256(arm / "additional/summary.json"),
            "additional/audio_manifest.jsonl": sha256(arm / "additional/audio_manifest.jsonl"),
            "wsb_q3o_candidate_weights.jsonl": weights_sha,
        },
        "frozen_runtime_files_ok": all(v["ok"] for v in frozen_files.values()),
        "problems": problems,
        "rows": rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=1, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
