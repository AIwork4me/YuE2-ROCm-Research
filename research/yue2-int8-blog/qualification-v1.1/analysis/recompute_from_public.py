#!/usr/bin/env python3
"""Independent CPU recomputation from public Q files only.

Rebuilds shards -> generation views, ASR best repeat, best-of-2 selection,
micro PER numerator/denominator, metric means and content identities; compares
against committed tables and reports exact discrepancies.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obj_id(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--mode", choices=["PARTIAL", "FINAL"], default="PARTIAL")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    errors = []
    # 1. rebuild generation from shards
    idx = json.loads((root / "evidence/shards/shard_index.json").read_text()) \
        if (root / "evidence/shards/shard_index.json").is_file() else {"shards": []}
    gen = []
    for sh in idx.get("shards", []):
        p = root / "evidence/shards" / sh["shard"]
        if sha_file(p) != sh["sha256"]:
            errors.append(f"shard hash mismatch {sh['shard']}")
        rows = read_jsonl(p)
        if len(rows) != sh["rows"]:
            errors.append(f"shard row count mismatch {sh['shard']}")
        gen.extend(rows)
    # Newest immutable-shard record per unique slot key is canonical. This
    # supports disclosed regeneration/superseding of historical slots while
    # preserving older shards in history.
    slots = {}
    superseded = 0
    for r in gen:
        key = (r["arm"], r["slot_id"])
        if key in slots and slots[key] != r:
            superseded += 1
        slots[key] = r
    gen = list(slots.values())
    # verify slots.csv / runs.jsonl projections match shards
    proj_runs = read_jsonl(root / "evidence/generation/runs.jsonl")
    if len(proj_runs) != len(gen):
        errors.append("generation runs projection count mismatch")
    gen_sig = sorted((r.get("arm"), r.get("slot_id"), r.get("seed"),
                      (r.get("audio") or {}).get("flac_sha256")) for r in gen)
    proj_sig = sorted((r.get("arm"), r.get("slot_id"), r.get("seed"),
                       (r.get("audio") or {}).get("flac_sha256")) for r in proj_runs)
    if gen_sig != proj_sig:
        errors.append("generation runs.jsonl differs from shard rows")
    proj_slots = read_csv(root / "evidence/generation/slots.csv")
    if len(proj_slots) != len(gen):
        errors.append("generation slots.csv count mismatch")
    slot_sig = sorted((r.get("arm"), r.get("slot_id"), str(r.get("seed")),
                       r.get("flac_pcm24_sha256")) for r in proj_slots)
    expected_slot_sig = sorted((r.get("arm"), r.get("slot_id"), str(r.get("seed")),
                                r.get("flac_pcm24_sha256")) for r in proj_runs)
    if slot_sig != expected_slot_sig:
        errors.append("generation slots.csv differs from shard rows")
    # 2. ASR repeats -> candidate best repeat
    asr = read_jsonl(root / "evidence/scoring/asr_repeats.jsonl")
    reps_by = {}
    for r in asr:
        key = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
        reps_by.setdefault(key, []).append(r)
    cand_csv = read_csv(root / "evidence/scoring/candidate_scores.csv")
    cand = {(r["arm"], int(r["prompt_index"]), int(r["candidate_index"])): r for r in cand_csv}
    if len(cand) != len(cand_csv):
        errors.append("duplicate candidate_scores row")
    recomputed_cands = {}
    asr_selected = {}
    for key, rows in reps_by.items():
        if len(rows) != 4 or sorted(int(x["repeat_index"]) for x in rows) != [0, 1, 2, 3]:
            errors.append(f"incomplete ASR repeats {key}")
            continue
        best = min(rows, key=lambda x: (float(x["per"]), int(x["edits"]),
                                        abs(int(x["hyp_phonemes"]) - int(x["reference_phonemes"])),
                                        int(x["repeat_index"])))
        asr_selected[key] = best
        c = cand.get(key)
        if c:
            if abs(float(c["per"]) - float(best["per"])) > 1e-12 or int(c["asr_edits"]) != int(best["edits"]):
                errors.append(f"candidate best-repeat mismatch {key}")
            # audio hash binding
            if c["audio_sha256"] != best["audio_sha256"]:
                errors.append(f"ASR/candidate audio hash mismatch {key}")
            if (key[0], c["slot_id"]) in slots:
                g = slots[(key[0], c["slot_id"])]
                if g.get("flac_pcm24_sha256") != c["audio_sha256"]:
                    errors.append(f"generation/candidate audio hash mismatch {key}")
            recomputed_cands[key] = c
    # 3. metric results and content identity
    mres = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    m_by = {}
    units = {"PER": "fraction", "SongBench": "0-10", "MuQ-MuLan": "cosine",
             "AllMusicCaps": "cosine", "Q3O": "0-5"}
    valid_m = set()
    for r in mres:
        key = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]), r["metric"])
        if key in m_by:
            errors.append(f"duplicate metric result {key}")
        m_by[key] = r
        if r.get("metric") not in units:
            errors.append(f"unknown metric {r.get('metric')}")
            continue
        if r.get("unit") != units[r["metric"]]:
            errors.append(f"metric unit mismatch {key}: {r.get('unit')!r}")
        expect_id = obj_id({"audio": r["audio_sha256"], "metric": r["metric"],
                            "cfg": r["config_id"]})
        if r.get("content_identity") != expect_id:
            errors.append(f"metric content identity mismatch {key}")
        v = r.get("value")
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = math.nan
            if not math.isfinite(fv):
                errors.append(f"metric non-finite value {key}")
            if r.get("status") != "complete":
                errors.append(f"metric value with non-complete status {key}")
            else:
                valid_m.add(key)
        elif r.get("status") == "complete":
            errors.append(f"metric complete with empty value {key}")
        if r.get("metric") == "PER" and v is not None:
            if r.get("numerator") is not None and r.get("denominator"):
                if abs(float(r["value"]) - r["numerator"] / r["denominator"]) > 1e-12:
                    errors.append(f"PER numerator/denominator mismatch {key}")
            else:
                errors.append(f"PER missing numerator/denominator {key}")
        if r.get("metric") == "Q3O" and v is not None:
            aud = (r.get("sub_scores") or {}).get("audio_seconds")
            if aud is None or not isinstance(aud, (int, float)) or float(aud) <= 30.0:
                errors.append(f"Q3O truncated/invalid audio duration {key}: {aud}")
    # candidate table must agree with metric results
    col_for = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
               "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
    for key, c in cand.items():
        for metric, col in col_for.items():
            cv = c.get(col)
            mr = m_by.get((*key, metric))
            mv = mr.get("value") if mr else None
            cvf = float(cv) if cv not in ("", "None", None) else None
            mvf = float(mv) if mv not in ("", "None", None) else None
            if cvf is not None and (mvf is None or abs(cvf - mvf) > 1e-9):
                errors.append(f"candidate/metric result mismatch {key}:{metric}")
            if cvf is not None and (*key, metric) not in valid_m:
                errors.append(f"candidate has value but metric result incomplete {key}:{metric}")
        present = all(c.get(col) not in ("", "None", None) for col in col_for.values())
        if present and c.get("status") != "complete":
            errors.append(f"candidate all metrics present but status not complete {key}")
        if c.get("status") == "complete" and not present:
            errors.append(f"candidate marked complete with missing metric {key}")
    # 4. independent arm selection
    selection = {"A": {}, "B": {}}
    selected_valid = {a: {m: set() for m in units} for a in ("A", "B")}
    for arm in ("A", "B"):
        by_prompt = {}
        for (a, i, j), r in cand.items():
            if a == arm:
                by_prompt.setdefault(i, {})[j] = r
        for i, opts in by_prompt.items():
            if set(opts) != {0, 1} or any(opts[j]["per"] in ("", "None") for j in (0, 1)):
                continue
            win = min((opts[0], opts[1]), key=lambda x: (
                float(x["per"]), int(x["asr_edits"]),
                abs(int(x["asr_hyp_phonemes"]) - int(x["asr_ref_phonemes"])),
                int(x["candidate_index"])))
            selection[arm][i] = int(win["candidate_index"])
        committed = read_csv(root / "evidence/scoring" / f"selected_192_{arm}.csv")
        com_map = {}
        for r in committed:
            if int(r["prompt_index"]) in com_map:
                errors.append(f"duplicate selected prompt {arm}:{r['prompt_index']}")
            com_map[int(r["prompt_index"])] = int(r["candidate_index"])
        if com_map != selection[arm]:
            errors.append(f"selection differs from public recomputation for arm {arm}")
        # selected micro PER and other metric means
        edits = ref = 0
        per_count = 0
        means = {m: [] for m in ("SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")}
        for i, j in selection[arm].items():
            best = asr_selected.get((arm, i, j))
            if best:
                edits += int(best["edits"]); ref += int(best["reference_phonemes"])
                per_count += 1
                selected_valid[arm]["PER"].add(i)
            for m, col in (("SongBench", "songbench"), ("MuQ-MuLan", "mulan"),
                           ("AllMusicCaps", "allmusiccaps"), ("Q3O", "q3o")):
                r = m_by.get((arm, i, j, m))
                if r and r.get("value") not in (None, "") and (arm, i, j, m) in valid_m:
                    means[m].append(float(r["value"]))
                    selected_valid[arm][m].add(i)
        recomputed_cands[f"selected_metrics_{arm}"] = {
            "n_selected": len(selection[arm]),
            "per_micro": (100.0 * edits / ref) if ref else None,
            "per_edits": edits, "per_reference_phonemes": ref,
            "means": {m: (sum(v) / len(v) if v else None) for m, v in means.items()},
        }
        # compare selected rows per metric values
        for r in committed:
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
            for m, col in (("SongBench", "songbench"), ("MuQ-MuLan", "mulan"),
                           ("AllMusicCaps", "allmusiccaps"), ("Q3O", "q3o")):
                mr = m_by.get((arm, i, j, m))
                if mr and mr.get("value") not in (None, "") and r.get(col) not in ("", "None"):
                    if abs(float(mr["value"]) - float(r[col])) > 1e-9:
                        errors.append(f"selected metric mismatch {arm}:{i}:{m}")
            if r["audio_sha256"] != cand[(arm, i, j)]["audio_sha256"]:
                errors.append(f"selected audio hash mismatch {arm}:{i}")
    # 5. count-based and per-metric-complete FINAL gate
    counts = {
        "generation": len(gen), "asr_repeats": len(asr),
        "candidates_with_4_repeats": len(asr_selected),
        "candidate_rows": len(cand), "metric_results": len(mres),
        "metric_results_valid": len(valid_m),
        "selected_A": len(selection["A"]), "selected_B": len(selection["B"]),
        "mechanism": len(read_jsonl(root / "evidence/performance/mechanism_runs.jsonl")),
    }
    for m in units:
        counts[f"metric_{m}_valid"] = sum(1 for k in valid_m if k[3] == m)
        counts[f"selected_A_{m}_valid"] = len(selected_valid["A"][m])
        counts[f"selected_B_{m}_valid"] = len(selected_valid["B"][m])
        counts[f"paired_selected_{m}"] = len(selected_valid["A"][m] & selected_valid["B"][m])
    if args.mode == "FINAL":
        for k, want in (("generation", 768), ("asr_repeats", 3072),
                        ("candidates_with_4_repeats", 768), ("candidate_rows", 768),
                        ("metric_results", 3840), ("metric_results_valid", 3840),
                        ("selected_A", 192), ("selected_B", 192), ("mechanism", 93)):
            if counts[k] != want:
                errors.append(f"FINAL coverage {k}={counts[k]} != {want}")
        for m in units:
            if counts[f"metric_{m}_valid"] != 768:
                errors.append(f"FINAL metric {m} valid {counts[f'metric_{m}_valid']} != 768")
            if counts[f"paired_selected_{m}"] != 192:
                errors.append(f"FINAL paired selected {m} {counts[f'paired_selected_{m}']} != 192")
    out = {"schema": "yue2-qual-independent-recompute/1", "mode": args.mode,
           "passed": not errors, "counts": counts,
           "selected_summary": {a: recomputed_cands.get(f"selected_metrics_{a}")
                                 for a in ("A", "B")},
           "errors": errors[:200]}
    dest = args.out or (root / "analysis" / "recomputed_summary.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
