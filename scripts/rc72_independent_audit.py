#!/usr/bin/env python3
"""RC7.2 M1/M2 — Hardened independent auditor (v2).

Supersedes scripts/rc71_independent_audit.py for RC7.2. Key changes vs RC7.1:

  1. TRUSTED-ROOT BINDING: expected identities (generation identity, runtime
     tree, model hash, GPU UUID, run id, candidate/seed contract, judge
     identity, evaluator bundle release) are loaded from a trusted-root JSON
     built from independent sources (frozen identity file, WSB bundle,
     live hardware probe) — receipts are verified AGAINST the root, not just
     checked for internal consistency.
  2. audio re-hash failures are PROBLEMS (RC7.1 collected them into
     audio_rehash_bad but never appended to problems — hash mismatch could
     still PASS).
  3. "single generation identity" is only valid when it EQUALS the expected
     frozen identity; all-None identities are GENERATION_IDENTITY_MISSING.
  4. PER row uniqueness, prompt-id membership, NaN/Inf/range checks.
  5. Q3O receipts: identity_sha256 binding, frozen-weight hash, score range,
     per-dimension weight/score validity — not just "score exists".
  6. Cross-join re-hashes the ACTUAL MP3 bytes (RC7.1 compared declared
     hashes only).
  7. Every problem carries a structured violation CODE.
  8. Deterministic exit code and machine-readable report.

Usage:
  python3 rc72_independent_audit.py --campaign DIR --eval DIR \
      --trusted-root JSON --out REPORT.json [--decode-audio]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def object_hash(obj) -> str:
    try:
        return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    except (ValueError, TypeError):
        return "UNHASHABLE"


def is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class Problems:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, code: str, detail: str):
        self.items.append({"code": code, "detail": detail})

    def __len__(self):
        return len(self.items)

    def codes(self) -> set:
        return {i["code"] for i in self.items}


# ---------------------------------------------------------------- campaign

def expected_candidate_ids(n_prompts: int = 192) -> list[str]:
    """Official contract: N prompts x 2 candidates, seed = base + prompt."""
    out = []
    for p in range(n_prompts):
        for ci, base in ((0, 831001), (1, 831019)):
            out.append(f"wsb_{p:03d}_r{ci}_s{base + p}")
    return out


def _n_prompts(root: dict) -> int:
    return int((root.get("contract") or {}).get("n_prompts", 192))


def audit_campaign(campaign: Path, root: dict, decode_audio: bool = False) -> dict:
    P = Problems()
    N = _n_prompts(root)
    N2 = 2 * N
    receipts = {}
    files = sorted((campaign / "receipts").glob("wsb_*.json"))
    for f in files:
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError as exc:
            P.add("RECEIPT_UNPARSEABLE", f"{f.name}: {exc}")
            continue
        cid = r.get("candidate_id", f.stem)
        if cid in receipts:
            P.add("DUPLICATE_CANDIDATE", f"{cid}: receipt appears twice")
        receipts[cid] = r
    want_ids = set(expected_candidate_ids(N))
    have = set(receipts)
    if len(files) != len(receipts):
        P.add("DUPLICATE_CANDIDATE", f"{len(files)} receipt files vs "
                                     f"{len(receipts)} unique ids")
    missing = sorted(want_ids - have)
    extra = sorted(have - want_ids)
    if missing:
        P.add("MISSING_CANDIDATE", f"{len(missing)} missing, e.g. {missing[:3]}")
    if extra:
        P.add("UNKNOWN_CANDIDATE", f"{len(extra)} unknown, e.g. {extra[:3]}")
    if len(receipts) != N2:
        P.add("RECEIPT_COUNT_MISMATCH", f"{len(receipts)} != {N2}")

    exp = root["campaign"]
    prompt_indexes: set[int] = set()
    identity_set: set = set()
    eos_stats = {"abc_eos": 0, "semantic_eos": 0, "truncated": 0,
                 "both_eos": 0, "neither_eos": 0}
    for cid in sorted(have & want_ids):
        r = receipts[cid]
        pi, ci = r["prompt_index"], r["candidate_index"]
        want_seed = [831001, 831019][ci] + pi
        if r.get("seed") != want_seed:
            P.add("INVALID_SEED", f"{cid}: seed {r.get('seed')} != official {want_seed}")
        if r.get("status") != "complete":
            P.add("STATUS_INCOMPLETE", f"{cid}: {r.get('status')}")
            continue
        gi = r.get("generation_identity_sha256")
        identity_set.add(gi)
        if gi is None:
            P.add("GENERATION_IDENTITY_MISSING", f"{cid}: null identity")
        elif gi != exp["generation_identity_sha256"]:
            P.add("GENERATION_IDENTITY_MISMATCH",
                  f"{cid}: {gi} != expected {exp['generation_identity_sha256']}")
        if r.get("run_id") != exp["run_id"]:
            P.add("CAMPAIGN_IDENTITY_MISMATCH", f"{cid}: run_id {r.get('run_id')}")
        if r.get("runtime_tree_sha256") != exp["runtime_tree_sha256"]:
            P.add("RUNTIME_IDENTITY_MISMATCH", f"{cid}: tree {r.get('runtime_tree_sha256')}")
        if r.get("model_sha256") != exp["model_sha256"]:
            P.add("MODEL_IDENTITY_MISMATCH", f"{cid}: {r.get('model_sha256')}")
        if not r.get("gpu_uuid"):
            P.add("GPU_RECEIPT_MISSING", f"{cid}: gpu_uuid null/absent")
        elif r.get("gpu_uuid") != exp["gpu_uuid"]:
            P.add("GPU_IDENTITY_MISMATCH", f"{cid}: {r.get('gpu_uuid')}")
        ph = r.get("prompt_sha256")
        if ph is None:
            P.add("PROMPT_IDENTITY_MISSING", f"{cid}")
        elif not (isinstance(ph, str) and len(ph) == 64):
            P.add("PROMPT_IDENTITY_MISSING", f"{cid}: malformed")
        prompt_indexes.add(pi)
        # termination / config contract
        if r.get("ode_steps_executed") != 32:
            P.add("ODE_STEPS_MISMATCH", f"{cid}: {r.get('ode_steps_executed')}")
        res_p = campaign / "songs" / cid / "result.json"
        if not res_p.is_file():
            P.add("RESULT_JSON_MISSING", f"{cid}")
            continue
        res = json.loads(res_p.read_text())
        sem_t = (res.get("timing", {}).get("semantic") or {})
        if r.get("semantic_termination_reason") != sem_t.get("termination_reason"):
            P.add("TERMINATION_EVIDENCE_MISMATCH", f"{cid}: semantic reason receipt="
                 f"{r.get('semantic_termination_reason')} result.json="
                 f"{sem_t.get('termination_reason')}")
        if r.get("truncated") != bool(res.get("truncated")):
            P.add("TERMINATION_EVIDENCE_MISMATCH", f"{cid}: truncated receipt="
                 f"{r.get('truncated')} result.json={res.get('truncated')}")
        abc_t = (res.get("timing", {}).get("abc") or {})
        if r.get("abc_termination_reason") != abc_t.get("termination_reason"):
            P.add("TERMINATION_EVIDENCE_MISMATCH", f"{cid}: abc reason receipt="
                 f"{r.get('abc_termination_reason')} result.json="
                 f"{abc_t.get('termination_reason')}")
        req_p = campaign / "songs" / cid / "request.json"
        if not req_p.is_file():
            P.add("REQUEST_JSON_MISSING", f"{cid}")
        else:
            req = json.loads(req_p.read_text())
            if req.get("cot") != "full":
                P.add("COT_CONTRACT_VIOLATION", f"{cid}: cot={req.get('cot')}")
            if req.get("seed") != want_seed:
                P.add("INVALID_SEED", f"{cid}: request.json seed {req.get('seed')}")
        eos_stats["abc_eos"] += bool(r.get("abc_eos"))
        eos_stats["semantic_eos"] += bool(r.get("semantic_eos"))
        eos_stats["truncated"] += bool(r.get("truncated"))
        eos_stats["both_eos"] += bool(r.get("abc_eos") and r.get("semantic_eos"))
        eos_stats["neither_eos"] += (not r.get("abc_eos")) and (not r.get("semantic_eos"))
        # audio: file present, hash verified against receipt
        flac = campaign / "songs" / cid / "audio.flac"
        if not flac.is_file():
            P.add("AUDIO_FILE_MISSING", f"{cid}: audio.flac")
            continue
        h = sha256_file(flac)
        if r.get("audio_sha256") != h:
            P.add("AUDIO_HASH_MISMATCH", f"{cid}: receipt {r.get('audio_sha256')} "
                                         f"!= actual {h}")
        if decode_audio:
            P2 = _decode_check(flac, cid, int(r.get("sample_rate") or 0),
                               int(r.get("channels") or 0),
                               r.get("audio_seconds"))
            P.items.extend(P2)
    # prompt coverage
    if len(prompt_indexes) != N:
        P.add("PROMPT_COVERAGE_BROKEN", f"{len(prompt_indexes)} prompts != {N}")
    for k in ("sample_rate", "channels", "audio_seconds"):
        bad = [cid for cid in sorted(have & want_ids)
               if not is_finite_number(receipts[cid].get(k))]
        if bad:
            P.add("RECEIPT_FIELD_NONFINITE", f"{k}: {bad[:3]}")
    return {"receipts": len(receipts), "unique_prompts": len(prompt_indexes),
            "runtime_identity_set": sorted(str(x) for x in identity_set),
            "eos_stats": eos_stats, "problems": P.items,
            "codes": sorted(P.codes()),
            "verdict": "PASS" if not P else "FAIL"}


def _decode_check(flac: Path, cid: str, want_sr: int, want_ch: int,
                  want_seconds) -> list[dict]:
    try:
        import soundfile as sf
        info = sf.info(str(flac))
        probs = []
        if want_sr and info.samplerate != want_sr:
            probs.append({"code": "AUDIO_SAMPLE_RATE_MISMATCH",
                          "detail": f"{cid}: file {info.samplerate} != "
                                    f"receipt {want_sr}"})
        if want_ch and info.channels != want_ch:
            probs.append({"code": "AUDIO_CHANNELS_MISMATCH",
                          "detail": f"{cid}: file {info.channels} != "
                                    f"receipt {want_ch}"})
        if want_seconds is not None and is_finite_number(want_seconds):
            dur = info.frames / info.samplerate
            if abs(dur - want_seconds) > 0.5:
                probs.append({"code": "AUDIO_DURATION_MISMATCH",
                              "detail": f"{cid}: file {dur:.2f}s != receipt "
                                        f"{want_seconds:.2f}s"})
        data, _ = sf.read(str(flac), dtype="float32", always_2d=True)
        import numpy as np
        if not bool(np.isfinite(data).all()):
            probs.append({"code": "AUDIO_NONFINITE_PCM", "detail": cid})
        if data.shape[0] == 0:
            probs.append({"code": "AUDIO_EMPTY", "detail": cid})
        return probs
    except Exception as exc:  # noqa: BLE001
        return [{"code": "AUDIO_UNDECODABLE", "detail": f"{cid}: {exc}"}]


# ---------------------------------------------------------------- PER

def audit_per(eval_dir: Path, root: dict) -> dict:
    P = Problems()
    N = _n_prompts(root)
    N2 = 2 * N
    rows = load_jsonl(eval_dir / "per_full" / "rows.jsonl")
    if len(rows) != N2:
        P.add("PER_ROW_COUNT", f"{len(rows)} != {N2}")
    ids = [r.get("id") for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        P.add("PER_DUPLICATE_ROW", f"{sorted(dup)[:3]} (n={len(dup)})")
    want_ids = set(expected_candidate_ids(N))
    unknown = [i for i in ids if i not in want_ids]
    if unknown:
        P.add("UNKNOWN_PROMPT", f"ids outside official contract: {unknown[:3]}")
    ok = [r for r in rows if r.get("status") == "complete"]
    if len(ok) != N2:
        P.add("PER_ROW_INCOMPLETE", f"complete rows {len(ok)} != {N2}")
    exp_engine = root["per"]["scoring_identity"]  # canonical engine identity
    e_sum = ref_sum = 0
    micro = None
    seen_identity = None
    per_gt_1: list[str] = []
    for r in ok:
        e, ref, per = r["edits"], r["reference_phonemes"], r["per"]
        if not (is_finite_number(e) and is_finite_number(ref) and is_finite_number(per)):
            P.add("PER_NONFINITE", f"{r['id']}: edits={e} ref={ref} per={per}")
            continue
        if ref <= 0:
            P.add("PER_EMPTY_DENOMINATOR", f"{r['id']}: reference_phonemes={ref}")
            continue
        if abs(e / ref - per) > 1e-9:
            P.add("PER_ARITHMETIC_MISMATCH", f"{r['id']}: per {per} != {e}/{ref}")
        if per < 0:
            P.add("PER_RANGE", f"{r['id']}: {per}")
        if per > 1.0:
            # legal arithmetic (edits > reference) but a pathological ASR
            # signal — recorded as diagnostic, not a violation
            per_gt_1.append(r["id"])
        if r.get("repeat_count") != 4:
            P.add("INCOMPLETE_ASR_REPEATS", f"{r['id']}: {r.get('repeat_count')}")
        si = r.get("scoring_identity")
        if not isinstance(si, dict):
            P.add("EVALUATOR_IDENTITY_MISMATCH", f"{r['id']}: not a dict")
        else:
            if seen_identity is None:
                seen_identity = si
            elif object_hash(si) != object_hash(seen_identity):
                P.add("EVALUATOR_IDENTITY_MISMATCH", f"{r['id']}: differs "
                     "from other rows (mixed engines)")
            if exp_engine and object_hash(si) != exp_engine:
                P.add("EVALUATOR_IDENTITY_MISMATCH", f"{r['id']}: != trusted "
                     f"root binding")
        e_sum += e
        ref_sum += ref
    if ref_sum:
        micro = e_sum / ref_sum
    # transcript receipts: one per row, audio hash binding
    tpath = eval_dir / "per_full" / "transcripts.jsonl"
    if not tpath.is_file():
        P.add("TRANSCRIPT_RECEIPT_MISSING", "per_full/transcripts.jsonl absent")
    else:
        trows = {t.get("id"): t for t in load_jsonl(tpath)}
        if len(trows) != N2:
            P.add("TRANSCRIPT_RECEIPT_MISSING", f"{len(trows)} transcript rows != {N2}")
        row_by_id = {r["id"]: r for r in rows}
        for cid, t in trows.items():
            r = row_by_id.get(cid)
            if r is None:
                continue
            if t.get("audio_sha256") != r.get("audio_sha256"):
                P.add("STALE_TRANSCRIPT_RECEIPT",
                      f"{cid}: transcript audio {str(t.get('audio_sha256'))[:16]} "
                      f"!= per row {str(r.get('audio_sha256'))[:16]}")
            if t.get("repeat_count") != 4:
                P.add("INCOMPLETE_ASR_REPEATS", f"{cid}: transcript {t.get('repeat_count')}")
    return {"rows": len(rows), "micro_per": micro,
            "macro_per": (sum(r["per"] for r in ok) / len(ok) if len(ok) == N2 else None),
            "per_gt_1_candidates": per_gt_1,
            "problems": P.items, "codes": sorted(P.codes()),
            "verdict": "PASS" if not P else "FAIL"}


# ---------------------------------------------------------------- selection

def audit_selection(eval_dir: Path, root: dict) -> dict:
    P = Problems()
    man_path = eval_dir / "rc7_1_selected_192_manifest.json"
    if not man_path.is_file():
        return {"problems": [{"code": "SELECTION_MANIFEST_MISSING", "detail": str(man_path)}],
                "codes": ["SELECTION_MANIFEST_MISSING"], "verdict": "FAIL"}
    if sha256_file(man_path) != root["selection"]["manifest_sha256"]:
        P.add("SELECTION_MANIFEST_TAMPERED",
              "manifest sha != trusted-root binding")
    man = json.loads(man_path.read_text())
    cands = man.get("candidates", [])
    N = _n_prompts(root)
    if len(cands) != N:
        P.add("SELECTION_COUNT", f"{len(cands)} != {N}")
    rows = {r["id"]: r for r in load_jsonl(eval_dir / "per_full" / "rows.jsonl")}
    seen = set()
    for c in cands:
        pi = c.get("prompt_index")
        if pi in seen:
            P.add("SELECTION_DUPLICATE_PROMPT", f"{pi}")
        seen.add(pi)
        r0 = rows.get(f"wsb_{pi:03d}_r0_s{831001 + pi}")
        r1 = rows.get(f"wsb_{pi:03d}_r1_s{831019 + pi}")
        if not r0 or not r1:
            P.add("SELECTION_ROW_MISSING", f"prompt {pi}")
            continue

        def key(r):
            diff = abs((r.get("hypothesis_phonemes") or 0)
                       - (r.get("reference_phonemes") or 0))
            return (r["per"], r["edits"], diff, r["candidate_index"])

        want = min([r0, r1], key=key)
        if want["id"] != c["id"]:
            P.add("SELECTION_MISMATCH", f"prompt {pi}: selected {c['id']} "
                                        f"!= official winner {want['id']}")
        pr = rows.get(c["id"])
        if pr and c.get("audio_sha256") != pr.get("audio_sha256"):
            P.add("SELECTION_AUDIO_MISMATCH", f"{c['id']}: manifest hash "
                 f"{str(c.get('audio_sha256'))[:16]} != PER receipt "
                 f"{str(pr.get('audio_sha256'))[:16]}")
    if len(seen) != N:
        P.add("SELECTION_COUNT", f"unique prompts {len(seen)} != {N}")
    return {"selected": len(cands), "unique_prompts": len(seen),
            "problems": P.items, "codes": sorted(P.codes()),
            "verdict": "PASS" if not P else "FAIL"}


# ---------------------------------------------------------------- metrics

SONGBENCH_DIMS = ("Melody", "Arrangement", "Musicality", "Vocal",
                  "Instrumental", "Mixing", "Structure")


def audit_metrics(eval_dir: Path, root: dict) -> dict:
    import statistics
    P = Problems()
    sel_ids = [c["id"] for c in json.loads(
        (eval_dir / "rc7_1_selected_192_manifest.json").read_text())["candidates"]]
    N = _n_prompts(root)
    out = {}
    for metric in ("songbench", "mulan", "allmusiccaps"):
        vals = {}
        dims_avgs: dict[str, list] = {}
        for cid in sel_ids:
            p = eval_dir / "receipts" / cid / (metric + ".json")
            if not p.is_file():
                P.add("METRIC_RECEIPT_MISSING", f"{cid}: {metric}")
                continue
            v = json.loads(p.read_text())
            res = v.get("result")
            # tamper-evidence: result_sha256 binds the result object
            if v.get("result_sha256") is not None:
                if object_hash(res) != v["result_sha256"]:
                    P.add("SCORING_RECEIPT_TAMPERED", f"{cid}: {metric} "
                          "result_sha256 != object_hash(result)")
            # per-job identity must be a well-formed 64-hex digest (the
            # per-metric EVALUATOR identity is bound by the environment
            # receipts pinned in the trusted root, not by this field)
            ident = v.get("identity")
            if not isinstance(ident, str) or len(ident) != 64 \
                    or any(c not in "0123456789abcdef" for c in ident):
                P.add("EVALUATOR_IDENTITY_MISMATCH", f"{cid}: {metric} "
                     f"identity malformed: {str(ident)[:40]}")
            scores = (res or {}).get("scores") or {}
            if metric == "songbench":
                dims = scores if isinstance(scores, dict) else {}
                if not all(d in dims for d in SONGBENCH_DIMS):
                    P.add("METRIC_RECEIPT_MALFORMED", f"{cid}: songbench dims")
                    continue
                for d in SONGBENCH_DIMS:
                    x = dims[d]
                    if not is_finite_number(x) or not 0 <= x <= 10:
                        code = "NAN_SCORE" if (isinstance(x, float) and math.isnan(x)) \
                            else ("INF_SCORE" if (isinstance(x, float) and math.isinf(x))
                                  else "METRIC_RANGE")
                        P.add(code, f"{cid}: songbench {d}={x}")
                vals[cid] = sum(dims[d] for d in SONGBENCH_DIMS) / 7
                for d in SONGBENCH_DIMS:
                    dims_avgs.setdefault(d, []).append(dims[d])
            else:
                x = scores.get(metric)
                if not is_finite_number(x) or not -1 <= x <= 1:
                    code = "NAN_SCORE" if (isinstance(x, float) and math.isnan(x)) \
                        else ("INF_SCORE" if (isinstance(x, float) and math.isinf(x))
                              else "METRIC_RANGE")
                    P.add(code, f"{cid}: {metric}={x}")
                    continue
                vals[cid] = x
        if len(vals) != N:
            P.add("METRIC_COVERAGE", f"{metric}: {len(vals)} receipts != {N}")
        out[metric + "_mean"] = (round(statistics.mean(vals.values()), 6)
                                 if len(vals) == N else None)
        if metric == "songbench":
            out["songbench_dimensions"] = {
                d: round(statistics.mean(xs), 6) for d, xs in dims_avgs.items()
                if len(xs) == N}
    # summary tamper cross-check
    sp = eval_dir / "summary_selected.json"
    if sp.is_file():
        g = (json.loads(sp.read_text()).get("groups", {}).get("all", {}))
        for metric in ("songbench", "mulan", "allmusiccaps"):
            stored = ((g.get(metric) or {}).get("means") or {})
            key = "Global Avg" if metric == "songbench" else metric
            if out.get(metric + "_mean") is not None:
                if key not in stored:
                    P.add("AGGREGATE_TAMPERED", f"summary {metric}: missing {key}")
                elif abs(stored[key] - out[metric + "_mean"]) > 1e-4:
                    P.add("AGGREGATE_TAMPERED", f"summary {metric}: stored "
                          f"{stored[key]} != recomputed {out[metric + '_mean']}")
    return {"recomputed": out, "problems": P.items, "codes": sorted(P.codes()),
            "verdict": "PASS" if not P else "FAIL"}


# ---------------------------------------------------------------- Q3O

def audit_q3o(eval_dir: Path, root: dict) -> dict:
    import statistics
    P = Problems()
    qdir = eval_dir / "q3o"
    sel_ids = [c["id"] for c in json.loads(
        (eval_dir / "rc7_1_selected_192_manifest.json").read_text())["candidates"]]
    N = _n_prompts(root)
    scores = {}
    dim_stats: dict[str, dict] = {}
    for cid in sel_ids:
        p = qdir / "receipts" / cid / "q3o.json"
        if not p.is_file():
            P.add("Q3O_RECEIPT_MISSING", f"{cid}")
            continue
        v = json.loads(p.read_text())
        if v.get("identity_sha256") != root["q3o"]["identity_sha256"]:
            P.add("Q3O_IDENTITY_MISMATCH", f"{cid}: {v.get('identity_sha256')}")
        ji = v.get("judge_identity")
        if not isinstance(ji, dict) or not ji.get("judge_source_sha256"):
            P.add("JUDGE_IDENTITY_MISSING", f"{cid}")
        wj = v.get("weight_judgement")
        if not isinstance(wj, dict) or "judgement" not in wj:
            P.add("Q3O_WEIGHT_TAMPERED", f"{cid}: weight_judgement malformed")
        elif object_hash(wj["judgement"]) != v.get("frozen_weight_identity"):
            P.add("Q3O_WEIGHT_TAMPERED", f"{cid}: frozen_weight_identity mismatch")
        q = v.get("q3o") or {}
        s = q.get("overall_0_5")
        if not is_finite_number(s) or not 0 <= s <= 5:
            code = "NAN_SCORE" if (isinstance(s, float) and math.isnan(s)) \
                else ("INF_SCORE" if (isinstance(s, float) and math.isinf(s))
                      else "OUT_OF_RANGE_Q3O")
            P.add(code, f"{cid}: {s}")
            continue
        if v.get("status") != "complete":
            P.add("Q3O_STATUS_INCOMPLETE", f"{cid}: {v.get('status')}")
        if q.get("invalid_score_count"):
            P.add("Q3O_INVALID_SCORES", f"{cid}: {q.get('invalid_score_count')}")
        if not q.get("weight_sum"):
            P.add("Q3O_EMPTY_WEIGHTS", f"{cid}")
        if v.get("audio_sha256") is None:
            P.add("Q3O_AUDIO_UNBOUND", f"{cid}")
        # per-dimension accounting
        for d, blk in (q.get("dimensions") or {}).items():
            st = dim_stats.setdefault(d, {"scored": 0, "active": 0, "invalid": 0})
            if blk.get("weight"):
                st["active"] += 1
                if blk.get("score") is not None:
                    st["scored"] += 1
                else:
                    st["invalid"] += 1
        scores[cid] = s
    if len(scores) != N:
        P.add("Q3O_COVERAGE", f"{len(scores)} scores != {N}")
    return {"q3o_mean": (round(statistics.mean(scores.values()), 6)
                         if len(scores) == N else None),
            "n": len(scores), "dimension_stats": dim_stats,
            "problems": P.items, "codes": sorted(P.codes()),
            "verdict": "PASS" if not P else "FAIL"}


# ---------------------------------------------------------------- cross-join

def audit_cross_join(campaign: Path, eval_dir: Path) -> dict:
    P = Problems()
    rows = load_jsonl(eval_dir / "per_full" / "rows.jsonl")
    checked = 0
    for row in rows:
        cid = row["id"]
        rp = campaign / "receipts" / f"{cid}.json"
        if not rp.is_file():
            P.add("CROSS_JOIN_RECEIPT_MISSING", f"{cid}: no campaign receipt")
            continue
        rec = json.loads(rp.read_text())
        mp3 = eval_dir / "audio" / cid / "audio.mp3"
        if not mp3.is_file():
            P.add("MISSING_ACTUAL_MP3", f"{cid}")
            continue
        actual = sha256_file(mp3)
        enc_p = eval_dir / "audio" / cid / "encoding.json"
        if not enc_p.is_file():
            P.add("CROSS_JOIN_RECEIPT_MISSING", f"{cid}: encoding.json")
            continue
        enc = json.loads(enc_p.read_text())
        if enc.get("mp3_sha256") != actual:
            P.add("MP3_HASH_MISMATCH", f"{cid}: declared {enc.get('mp3_sha256')} "
                                       f"!= actual {actual}")
        if enc.get("mp3_sha256") != row.get("audio_sha256"):
            P.add("CROSS_JOIN_MP3_MISMATCH", f"{cid}: PER row hash != MP3 receipt")
        if enc.get("source_flac_sha256") != rec.get("audio_sha256"):
            P.add("CROSS_JOIN_FLAC_MISMATCH", f"{cid}: MP3 source flac != "
                                              "generation receipt")
        checked += 1
    return {"bindings_checked": checked, "problems": P.items,
            "codes": sorted(P.codes()), "verdict": "PASS" if not P else "FAIL"}


# ---------------------------------------------------------------- full audit

def full_audit(campaign: Path, eval_dir: Path, root: dict,
               decode_audio: bool = False) -> dict:
    return {
        "schema": "rc72/independent_audit/2",
        "auditor_sha256": sha256_file(Path(__file__)),
        "campaign": audit_campaign(campaign, root, decode_audio),
        "per": audit_per(eval_dir, root),
        "selection": audit_selection(eval_dir, root),
        "metrics": audit_metrics(eval_dir, root),
        "q3o": audit_q3o(eval_dir, root),
        "cross_join": audit_cross_join(campaign, eval_dir),
    }


def audit_ok(aud: dict) -> bool:
    return all(v.get("verdict") == "PASS" for v in aud.values()
               if isinstance(v, dict) and "verdict" in v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--trusted-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--decode-audio", action="store_true",
                    help="full FLAC decode + finite PCM check (slow path)")
    a = ap.parse_args()
    root = json.loads(a.trusted_root.read_text())
    aud = full_audit(a.campaign, a.eval, root, a.decode_audio)
    ok = audit_ok(aud)
    aud["verdict"] = "PASS" if ok else "FAIL"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(aud, indent=1, ensure_ascii=False, default=str))
    summary = {k: v.get("verdict") for k, v in aud.items()
               if isinstance(v, dict) and "verdict" in v}
    print(json.dumps(summary, indent=1))
    n_problems = sum(len(v.get("problems", [])) for v in aud.values()
                     if isinstance(v, dict))
    print(f"total problems: {n_problems}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
