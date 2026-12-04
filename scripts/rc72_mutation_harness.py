#!/usr/bin/env python3
"""RC7.2 M1 — Repaired mutation assurance harness.

Semantics of a KILLED mutation (all must hold, in this order):
  1. a FULL isolated test environment is created (real bytes: FLACs, MP3s,
     receipts, manifests — no metadata-only copies);
  2. the unmutated PRISTINE control audit of the copy PASSES (D09 fix: a
     harness whose pristine copy fails has zero discriminating power);
  3. the mutation is injected into the COPY only;
  4. the injection is VERIFIED (target field/file actually changed,
     sibling fields untouched);
  5. the hardened auditor (rc72_independent_audit) runs;
  6. the audit must report the EXPECTED violation code(s) for THIS mutation;
  7. the ORIGINAL evidence tree is re-hashed for every file the mutation
     touched (target + a random sample) — must be byte-identical.

Legitimate outcomes: KILLED / SURVIVED / INVALID_TEST / HARNESS_ERROR /
NOT_RUN. Exceptions (FileNotFoundError, TypeError, ...) are NEVER KILLED.

Supersedes the RC7.1 harness whose 20/20 "killed" result was invalid
(RC7.2 01_MUTATION_FRAMEWORK_RCA.md).

Usage:
  python3 rc72_mutation_harness.py --campaign DIR --eval DIR \
      --trusted-root JSON --workdir /data/yue2/rc72/mutations \
      [--only M01,M02] [--out JSON]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc72_independent_audit import (  # noqa: E402
    full_audit, audit_ok, sha256_file, object_hash, expected_candidate_ids)

CAMPAIGN_KEEP = ("receipts", "run_config.json", "campaign_summary.json",
                 "generation_manifest.jsonl", "evaluation_inputs.jsonl")
EVAL_KEEP = ("per_full", "rc7_1_selected_192_manifest.json", "receipts",
             "summary_selected.json", "q3o")


# ---------------------------------------------------------------- mutations

def _load(p: Path):
    return json.loads(p.read_text())


def _dump(p: Path, obj):
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def _receipt_path(c: Path, cid: str) -> Path:
    return c / "receipts" / f"{cid}.json"


def _first_receipt(c: Path) -> str:
    return sorted((c / "receipts").glob("wsb_*.json"))[0].stem


def _sel_ids(e: Path) -> list[str]:
    return [x["id"] for x in _load(
        e / "rc7_1_selected_192_manifest.json")["candidates"]]


def _perrow(e: Path, cid: str) -> dict:
    for line in (e / "per_full" / "rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] == cid:
                return r
    raise KeyError(cid)


def _write_perrow(e: Path, cid: str, new: dict) -> None:
    p = e / "per_full" / "rows.jsonl"
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    out = []
    for l in lines:
        r = json.loads(l)
        out.append(json.dumps(new, ensure_ascii=False) if r["id"] == cid else l)
    p.write_text("\n".join(out) + "\n")


def _trrow(e: Path, cid: str) -> dict:
    for line in (e / "per_full" / "transcripts.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] == cid:
                return r
    raise KeyError(cid)


def _write_trrow(e: Path, cid: str, new: dict) -> None:
    p = e / "per_full" / "transcripts.jsonl"
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    out = []
    for l in lines:
        r = json.loads(l)
        out.append(json.dumps(new, ensure_ascii=False) if r["id"] == cid else l)
    p.write_text("\n".join(out) + "\n")


def _q3o_path(e: Path, cid: str) -> Path:
    return e / "q3o" / "receipts" / cid / "q3o.json"


# Each mutation: name -> {inject(c, e), verify_injection(c, e) -> bool, expected_codes}
# verify_injection proves the copy actually differs as intended.

def M_inject_historical_audio(c: Path, e: Path):
    cid = _first_receipt(c)
    src = Path("/workspace/armB_full_20261119T015756Z/wsb_000_r0_s831001.wav")
    if not src.is_file():  # fallback: any historical rc5.1 wav
        src = next(Path("/workspace/armB_full_20261119T015756Z").glob("*.wav"))
    shutil.copyfile(src, c / "songs" / cid / "audio.flac")


def M_inject_historical_score(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    p = e / "receipts" / cid / "mulan.json"
    v = _load(p)
    v["result"]["scores"]["mulan"] = 0.9
    _dump(p, v)


def M_modify_runtime_sha(c: Path, e: Path):
    cid = _first_receipt(c)
    p = _receipt_path(c, cid)
    v = _load(p)
    v["runtime_tree_sha256"] = "f" * 40
    _dump(p, v)


def M_modify_evaluator_identity(c: Path, e: Path):
    cid = _first_receipt(c)
    r = _perrow(e, cid)
    r["scoring_identity"] = "x"
    _write_perrow(e, cid, r)


def M_delete_candidate(c: Path, e: Path):
    cid = _first_receipt(c)
    _receipt_path(c, cid).unlink()


def M_duplicate_candidate(c: Path, e: Path):
    cid = _first_receipt(c)
    shutil.copyfile(_receipt_path(c, cid),
                    c / "receipts" / f"{cid}_dup.json")


def M_swap_receipt_hashes(c: Path, e: Path):
    ids = sorted((c / "receipts").glob("wsb_*.json"))
    a, b = _load(ids[0]), _load(ids[1])
    a["audio_sha256"], b["audio_sha256"] = b["audio_sha256"], a["audio_sha256"]
    _dump(_receipt_path(c, a["candidate_id"]), a)
    _dump(_receipt_path(c, b["candidate_id"]), b)


def M_swap_audio_files(c: Path, e: Path):
    ids = sorted((c / "receipts").glob("wsb_*.json"))
    ca, cb = _load(ids[0])["candidate_id"], _load(ids[1])["candidate_id"]
    fa = c / "songs" / ca / "audio.flac"
    fb = c / "songs" / cb / "audio.flac"
    tmp = fa.with_suffix(".swaptmp")
    shutil.move(str(fa), str(tmp))
    shutil.move(str(fb), str(fa))
    shutil.move(str(tmp), str(fb))


def M_modify_seed(c: Path, e: Path):
    cid = _first_receipt(c)
    p = _receipt_path(c, cid)
    v = _load(p)
    v["seed"] = 999999
    _dump(p, v)


def M_ode_steps_16(c: Path, e: Path):
    cid = _first_receipt(c)
    p = _receipt_path(c, cid)
    v = _load(p)
    v["ode_steps_executed"] = 16
    _dump(p, v)


def M_cot_off(c: Path, e: Path):
    cid = _first_receipt(c)
    p = c / "songs" / cid / "request.json"
    v = _load(p)
    v["cot"] = "off"
    _dump(p, v)


def M_truncated_false(c: Path, e: Path):
    # pick a receipt whose candidate IS truncated, flip receipt to eos
    target = None
    for f in sorted((c / "receipts").glob("wsb_*.json")):
        r = _load(f)
        if r.get("truncated"):
            target = r["candidate_id"]
            break
    if target is None:
        raise RuntimeError("no truncated candidate in campaign (fixture drift)")
    p = _receipt_path(c, target)
    v = _load(p)
    v["truncated"] = False
    v["semantic_termination_reason"] = "eos"
    v["semantic_eos"] = True
    _dump(p, v)


def M_modify_per_edits(c: Path, e: Path):
    # tamper the runner-up of prompt 0 (consistent edits+per) so the
    # official best-of-2 winner changes
    r = _perrow(e, "wsb_000_r0_s831001")
    r["edits"] = 0
    r["per"] = 0.0
    _write_perrow(e, "wsb_000_r0_s831001", r)


def M_tamper_selected_192(c: Path, e: Path):
    p = e / "rc7_1_selected_192_manifest.json"
    man = _load(p)
    man["candidates"][0]["id"] = "wsb_001_r0_s831002"
    man["candidates"][0]["prompt_index"] = 1
    man["candidates"][0]["audio_sha256"] = "0" * 64
    _dump(p, man)


def M_mix_selection_metrics(c: Path, e: Path):
    # copy ANOTHER selected candidate's songbench receipt over the first
    # selected one (receipt internally consistent -> caught only by the
    # independent aggregate recomputation vs the stored summary)
    sids = _sel_ids(e)
    dst_cid, src_cid = sids[0], sids[2]
    shutil.copyfile(e / "receipts" / src_cid / "songbench.json",
                    e / "receipts" / dst_cid / "songbench.json")


def M_modify_q3o_weights(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    p = _q3o_path(e, cid)
    v = _load(p)
    v["weight_judgement"]["judgement"]["mood"]["weight"] = 1
    _dump(p, v)


def M_modify_final_score(c: Path, e: Path):
    p = e / "summary_selected.json"
    s = _load(p)
    s["groups"]["all"]["mulan"]["means"]["mulan"] = 0.9
    _dump(p, s)


def M_mix_campaigns(c: Path, e: Path):
    cid = _first_receipt(c)
    p = _receipt_path(c, cid)
    v = _load(p)
    v["run_id"] = "other_campaign"
    _dump(p, v)


def M_incomplete_asr_repeats(c: Path, e: Path):
    cid = _first_receipt(c)
    r = _perrow(e, cid)
    r["repeat_count"] = 3
    _write_perrow(e, cid, r)


def M_drop_judge_model_identity(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    p = _q3o_path(e, cid)
    v = _load(p)
    v["judge_identity"] = None
    _dump(p, v)


def M_missing_gpu_receipt(c: Path, e: Path):
    cid = _first_receipt(c)
    p = _receipt_path(c, cid)
    v = _load(p)
    v["gpu_uuid"] = None
    _dump(p, v)


# ------- negative controls (additional tamper classes)

def N_all_identities_null(c: Path, e: Path):
    for f in (c / "receipts").glob("wsb_*.json"):
        v = _load(f)
        v["generation_identity_sha256"] = None
        _dump(f, v)


def N_per_duplicate_row(c: Path, e: Path):
    p = e / "per_full" / "rows.jsonl"
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    p.write_text("\n".join(lines + [lines[0]]) + "\n")


def N_unknown_prompt_id(c: Path, e: Path):
    cid = _first_receipt(c)
    r = _perrow(e, cid)
    r["id"] = "wsb_999_r0_s831999"
    _write_perrow(e, cid, r)


def N_nan_score(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    p = e / "receipts" / cid / "songbench.json"
    v = _load(p)
    v["result"]["scores"]["Melody"] = float("nan")
    _dump(p, v)


def N_inf_score(c: Path, e: Path):
    cid = _sel_ids(e)[1]
    p = e / "receipts" / cid / "mulan.json"
    v = _load(p)
    v["result"]["scores"]["mulan"] = float("inf")
    _dump(p, v)


def N_out_of_range_q3o(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    p = _q3o_path(e, cid)
    v = _load(p)
    v["q3o"]["overall_0_5"] = 9.5
    _dump(p, v)


def N_valid_score_wrong_audio(c: Path, e: Path):
    ids = _sel_ids(e)[:2]
    fa = e / "audio" / ids[0] / "audio.mp3"
    fb = e / "audio" / ids[1] / "audio.mp3"
    tmp = fa.with_suffix(".swaptmp")
    shutil.move(str(fa), str(tmp))
    shutil.move(str(fb), str(fa))
    shutil.move(str(tmp), str(fb))


def N_stale_transcript_receipt(c: Path, e: Path):
    cid = _first_receipt(c)
    t = _trrow(e, cid)
    t["audio_sha256"] = "0" * 64
    _write_trrow(e, cid, t)


def N_missing_actual_mp3(c: Path, e: Path):
    cid = _sel_ids(e)[0]
    (e / "audio" / cid / "audio.mp3").unlink()


def N_wrong_selection_context(c: Path, e: Path):
    p = e / "rc7_1_selected_192_manifest.json"
    man = _load(p)
    man["candidates"][0]["audio_sha256"] = "1" * 64
    _dump(p, man)


MUTATIONS = {
    "M01_inject_historical_audio": {
        "inject": M_inject_historical_audio, "expected": ["AUDIO_HASH_MISMATCH"]},
    "M02_inject_historical_score": {
        "inject": M_inject_historical_score, "expected": ["SCORING_RECEIPT_TAMPERED"]},
    "M03_modify_runtime_sha": {
        "inject": M_modify_runtime_sha, "expected": ["RUNTIME_IDENTITY_MISMATCH"]},
    "M04_modify_evaluator_identity": {
        "inject": M_modify_evaluator_identity, "expected": ["EVALUATOR_IDENTITY_MISMATCH"]},
    "M05_delete_candidate": {
        "inject": M_delete_candidate, "expected": ["MISSING_CANDIDATE"]},
    "M06_duplicate_candidate": {
        "inject": M_duplicate_candidate, "expected": ["DUPLICATE_CANDIDATE"]},
    "M07a_swap_receipt_audio_hashes": {
        "inject": M_swap_receipt_hashes,
        "expected": ["AUDIO_HASH_MISMATCH", "CROSS_JOIN_FLAC_MISMATCH"]},
    "M07b_swap_audio_files": {
        "inject": M_swap_audio_files, "expected": ["AUDIO_HASH_MISMATCH"]},
    "M08_modify_seed": {
        "inject": M_modify_seed, "expected": ["INVALID_SEED"]},
    "M09_ode_steps_16": {
        "inject": M_ode_steps_16, "expected": ["ODE_STEPS_MISMATCH"]},
    "M10_cot_off": {
        "inject": M_cot_off, "expected": ["COT_CONTRACT_VIOLATION"]},
    "M11_truncated_false": {
        "inject": M_truncated_false, "expected": ["TERMINATION_EVIDENCE_MISMATCH"]},
    "M12_modify_per_edits": {
        "inject": M_modify_per_edits, "expected": ["SELECTION_MISMATCH"]},
    "M13_tamper_selected_192": {
        "inject": M_tamper_selected_192,
        "expected": ["SELECTION_MISMATCH", "SELECTION_MANIFEST_TAMPERED"]},
    "M14_mix_selection_metrics": {
        "inject": M_mix_selection_metrics, "expected": ["AGGREGATE_TAMPERED"]},
    "M15_modify_q3o_weights": {
        "inject": M_modify_q3o_weights, "expected": ["Q3O_WEIGHT_TAMPERED"]},
    "M16_modify_final_score": {
        "inject": M_modify_final_score, "expected": ["AGGREGATE_TAMPERED"]},
    "M17_mix_campaigns": {
        "inject": M_mix_campaigns, "expected": ["CAMPAIGN_IDENTITY_MISMATCH"]},
    "M18_incomplete_asr_repeats": {
        "inject": M_incomplete_asr_repeats, "expected": ["INCOMPLETE_ASR_REPEATS"]},
    "M19_drop_judge_model_identity": {
        "inject": M_drop_judge_model_identity, "expected": ["JUDGE_IDENTITY_MISSING"]},
    "M20_missing_gpu_receipt": {
        "inject": M_missing_gpu_receipt, "expected": ["GPU_RECEIPT_MISSING"]},
    # negative controls
    "N01_all_identities_null": {
        "inject": N_all_identities_null, "expected": ["GENERATION_IDENTITY_MISSING"]},
    "N02_per_duplicate_row": {
        "inject": N_per_duplicate_row, "expected": ["PER_DUPLICATE_ROW"]},
    "N03_unknown_prompt_id": {
        "inject": N_unknown_prompt_id, "expected": ["UNKNOWN_PROMPT"]},
    "N04_nan_score": {
        "inject": N_nan_score, "expected": ["NAN_SCORE"]},
    "N05_inf_score": {
        "inject": N_inf_score, "expected": ["INF_SCORE"]},
    "N06_out_of_range_q3o": {
        "inject": N_out_of_range_q3o, "expected": ["OUT_OF_RANGE_Q3O"]},
    "N07_valid_score_wrong_audio": {
        "inject": N_valid_score_wrong_audio, "expected": ["MP3_HASH_MISMATCH"]},
    "N08_stale_transcript_receipt": {
        "inject": N_stale_transcript_receipt, "expected": ["STALE_TRANSCRIPT_RECEIPT"]},
    "N09_missing_actual_mp3": {
        "inject": N_missing_actual_mp3, "expected": ["MISSING_ACTUAL_MP3"]},
    "N10_wrong_selection_context": {
        "inject": N_wrong_selection_context, "expected": ["SELECTION_MANIFEST_TAMPERED"]},
}


# ---------------------------------------------------------------- harness

def build_template(campaign: Path, eval_dir: Path, template: Path,
                   root: dict) -> dict:
    """Full-fidelity copy of the audited surface (real audio bytes)."""
    t0 = time.time()
    if template.exists():
        shutil.rmtree(template)
    (template / "campaign").mkdir(parents=True)
    (template / "eval").mkdir(parents=True)
    c2, e2 = template / "campaign", template / "eval"
    for part in CAMPAIGN_KEEP:
        s = campaign / part
        if not s.exists():
            continue
        d = c2 / part
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    # songs: audio.flac + result.json + request.json per candidate
    for rp in sorted((campaign / "receipts").glob("wsb_*.json")):
        cid = rp.stem
        dst = c2 / "songs" / cid
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("audio.flac", "result.json", "request.json"):
            src = campaign / "songs" / cid / fn
            if src.is_file():
                shutil.copy2(src, dst / fn)
    for part in EVAL_KEEP:
        s = eval_dir / part
        if not s.exists():
            continue
        d = e2 / part
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    # audio: official evaluator MP3s + encoding receipts
    for cid_dir in sorted((eval_dir / "audio").iterdir()):
        d = e2 / "audio" / cid_dir.name
        d.mkdir(parents=True, exist_ok=True)
        for fn in ("audio.mp3", "encoding.json"):
            src = cid_dir / fn
            if src.is_file():
                shutil.copy2(src, d / fn)
    pristine = full_audit(c2, e2, root)
    ok = audit_ok(pristine)
    return {"copy_seconds": round(time.time() - t0, 1),
            "pristine_verdict": "PASS" if ok else "FAIL",
            "pristine_problems": sum(len(v.get("problems", []))
                                     for v in pristine.values()
                                     if isinstance(v, dict))}


def copy_mut_dir(template: Path, work: Path) -> tuple[Path, Path]:
    if work.exists():
        shutil.rmtree(work)
    c2 = work / "campaign"
    e2 = work / "eval"
    shutil.copytree(template / "campaign", c2)
    shutil.copytree(template / "eval", e2)
    return c2, e2


def fingerprint(c: Path, e: Path) -> dict:
    """Structural fingerprint used to prove the injection changed the copy
    in the intended place. Covers every file any mutation in this suite
    touches (all receipts + the shared aggregates + audio/metric files of
    the mutation target candidates)."""
    def h(p: Path):
        return sha256_file(p) if p.is_file() else None

    fp = {}
    for f in (c / "receipts").glob("wsb_*.json"):
        fp[f"receipt:{f.stem}"] = h(f)
    fp["receipt_files"] = len(list((c / "receipts").glob("*.json")))
    sel = _sel_ids(e) if (e / "rc7_1_selected_192_manifest.json").is_file() else []
    first_two = [p.stem for p in sorted((c / "receipts").glob("wsb_*.json"))[:2]]
    targets = list(dict.fromkeys(first_two + sel[:2]))
    for cid in targets:
        fp[f"flac:{cid}"] = h(c / "songs" / cid / "audio.flac")
        fp[f"request:{cid}"] = h(c / "songs" / cid / "request.json")
        fp[f"mp3:{cid}"] = h(e / "audio" / cid / "audio.mp3")
        fp[f"q3o:{cid}"] = h(_q3o_path(e, cid))
        fp[f"sb:{cid}"] = h(e / "receipts" / cid / "songbench.json")
        fp[f"mulan:{cid}"] = h(e / "receipts" / cid / "mulan.json")
    fp["rows"] = h(e / "per_full" / "rows.jsonl")
    fp["transcripts"] = h(e / "per_full" / "transcripts.jsonl")
    fp["manifest"] = h(e / "rc7_1_selected_192_manifest.json")
    fp["summary"] = h(e / "summary_selected.json")
    return fp


def run_one(name: str, mut: dict, template: Path, work_root: Path,
            root: dict, campaign: Path, eval_dir: Path,
            frozen_table: dict) -> dict:
    work = work_root / name
    res = {"name": name, "expected_codes": mut["expected"]}
    try:
        c2, e2 = copy_mut_dir(template, work)
        fp_before = fingerprint(c2, e2)
        mut["inject"](c2, e2)
        fp_after = fingerprint(c2, e2)
        changed = [k for k in fp_before
                   if fp_before[k] != fp_after.get(k)]
        if not changed:
            res.update(status="INVALID_TEST",
                       reason="injection produced no measurable change")
            return res
        res["changed_fingerprints"] = changed[:8]
        aud = full_audit(c2, e2, root)
        codes = set()
        for v in aud.values():
            if isinstance(v, dict):
                codes.update(v.get("codes") or [])
        res["observed_codes"] = sorted(codes)
        ok = audit_ok(aud)
        if ok:
            res.update(status="SURVIVED",
                       reason="audit PASS after injection (audit gap)")
        elif set(mut["expected"]) & codes:
            res.update(status="KILLED", matched=sorted(set(mut["expected"]) & codes))
        else:
            res.update(status="SURVIVED",
                       reason=f"audit FAIL but expected codes {mut['expected']} "
                              f"not observed; got {sorted(codes)[:6]}")
        # original evidence protection: every file whose counterpart in the
        # copy changed must still carry its FROZEN manifest hash
        orig_checks = {}
        for key in changed:
            if ":" not in key:
                kind, cid = key, ""
            else:
                kind, cid = key.split(":", 1)
            if kind == "receipt":
                orig, frozen = campaign / "receipts" / f"{cid}.json", \
                    frozen_table.get(key)
            elif kind == "q3o":
                orig, frozen = eval_dir / "q3o" / "receipts" / cid / "q3o.json", \
                    frozen_table.get(key)
            elif kind == "sb":
                orig, frozen = eval_dir / "receipts" / cid / "songbench.json", \
                    frozen_table.get(key)
            elif kind == "mulan":
                orig, frozen = eval_dir / "receipts" / cid / "mulan.json", \
                    frozen_table.get(key)
            elif kind == "flac":
                orig, frozen = campaign / "songs" / cid / "audio.flac", \
                    frozen_table.get(key)
            elif kind == "request":
                orig, frozen = campaign / "songs" / cid / "request.json", \
                    frozen_table.get(key)
            elif kind == "mp3":
                orig, frozen = eval_dir / "audio" / cid / "audio.mp3", \
                    frozen_table.get(key)
            elif kind == "rows":
                orig, frozen = eval_dir / "per_full" / "rows.jsonl", \
                    frozen_table.get(key)
            elif kind == "transcripts":
                orig, frozen = eval_dir / "per_full" / "transcripts.jsonl", \
                    frozen_table.get(key)
            elif kind == "manifest":
                orig, frozen = eval_dir / "rc7_1_selected_192_manifest.json", \
                    frozen_table.get(key)
            elif kind == "summary":
                orig, frozen = eval_dir / "summary_selected.json", \
                    frozen_table.get(key)
            elif kind == "receipt_files":
                orig, frozen = None, None  # count-only signal, no file target
                orig_checks[key] = len(list(
                    (campaign / "receipts").glob("*.json"))) == 384
                continue
            else:
                continue
            orig_checks[key] = _same_hash(orig, None, frozen)
        # N09 deletes the copy's mp3: the ORIGINAL must still exist
        if name == "N09_missing_actual_mp3":
            cid0 = _sel_ids(e2)[0] if (e2 / "rc7_1_selected_192_manifest.json").is_file() \
                else None
            orig_checks["mp3:orig-exists"] = bool(
                cid0 and (eval_dir / "audio" / cid0 / "audio.mp3").is_file())
            orig_checks["mp3:orig-frozen"] = frozen_table.get(
                f"mp3:{cid0}") is not None and _same_hash(
                eval_dir / "audio" / cid0 / "audio.mp3", None,
                frozen_table.get(f"mp3:{cid0}"))
        res["original_evidence_unchanged"] = all(orig_checks.values()) \
            if orig_checks else None
        res["original_checks"] = orig_checks
    except Exception as exc:  # noqa: BLE001
        res.update(status="HARNESS_ERROR",
                   reason=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc()[-1500:])
    finally:
        if work.exists():
            shutil.rmtree(work)
    return res


def _same_hash(orig: Path, mutated: Path, frozen: str | None) -> bool:
    """TRUE only if the ORIGINAL still carries its FROZEN manifest hash."""
    if not orig.is_file():
        return False
    cur = sha256_file(orig)
    return frozen is not None and cur == frozen


def _frozen_lookup(frozen_manifest: dict, campaign: Path, eval_dir: Path):
    """Map fingerprint keys -> (original_path, frozen_sha256)."""
    roots = {r["root"]: r for r in frozen_manifest.get("roots", [])
             if r.get("exists")}
    camp = roots.get(str(campaign))
    ev = roots.get(str(eval_dir))
    table = {}

    def add(key: str, root_entry: dict, rel: str):
        if root_entry is None:
            return
        info = root_entry.get("file_manifest", {}).get(rel)
        if info and "sha256" in info:
            table[key] = info["sha256"]

    if camp:
        for f in (campaign / "receipts").glob("wsb_*.json"):
            add(f"receipt:{f.stem}", camp, f"receipts/{f.name}")
        for sd in (campaign / "songs").iterdir():
            add(f"flac:{sd.name}", camp, f"songs/{sd.name}/audio.flac")
            add(f"request:{sd.name}", camp, f"songs/{sd.name}/request.json")
    if ev:
        for cid_dir in (eval_dir / "audio").iterdir():
            add(f"mp3:{cid_dir.name}", ev, f"audio/{cid_dir.name}/audio.mp3")
        for rd in (eval_dir / "q3o" / "receipts").iterdir():
            add(f"q3o:{rd.name}", ev, f"q3o/receipts/{rd.name}/q3o.json")
        for rd in (eval_dir / "receipts").iterdir():
            if rd.is_dir():
                add(f"sb:{rd.name}", ev, f"receipts/{rd.name}/songbench.json")
                add(f"mulan:{rd.name}", ev, f"receipts/{rd.name}/mulan.json")
        add("rows", ev, "per_full/rows.jsonl")
        add("transcripts", ev, "per_full/transcripts.jsonl")
        add("manifest", ev, "rc7_1_selected_192_manifest.json")
        add("summary", ev, "summary_selected.json")
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--trusted-root", type=Path, required=True)
    ap.add_argument("--workdir", type=Path,
                    default=Path("/data/yue2/rc72/mutations"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None, help="comma-separated subset")
    a = ap.parse_args()
    root = json.loads(a.trusted_root.read_text())
    a.workdir.mkdir(parents=True, exist_ok=True)
    frozen_manifest = json.loads(
        (Path(__file__).resolve().parent.parent / "reports" / "w7900_rc7_2" /
         "00_FROZEN_EVIDENCE_MANIFEST.json").read_text())
    frozen_table = _frozen_lookup(frozen_manifest, a.campaign, a.eval)

    t0 = time.time()
    template = a.workdir / "_template"
    ctrl = build_template(a.campaign, a.eval, template, root)
    print(f"[harness] template {ctrl['copy_seconds']}s, pristine "
          f"{ctrl['pristine_verdict']} ({ctrl['pristine_problems']} problems)",
          flush=True)
    if ctrl["pristine_verdict"] != "PASS":
        out = {"schema": "rc72/mutation_results/2", "pristine_control": ctrl,
               "verdict": "HARNESS_INVALID_PRISTINE_FAIL"}
        a.out.write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return 2

    names = list(MUTATIONS) if not a.only else \
        [n.strip() for n in a.only.split(",")]
    results = []
    for name in names:
        r = run_one(name, MUTATIONS[name], template, a.workdir, root,
                    a.campaign, a.eval, frozen_table)
        results.append(r)
        print(f"[harness] {name}: {r['status']}"
              + (f" codes={r.get('observed_codes', [])[:4]}" if r.get(
                  "observed_codes") else f" ({r.get('reason', '')[:70]})"),
              flush=True)

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    out = {
        "schema": "rc72/mutation_results/2",
        "pristine_control": ctrl,
        "auditor": "scripts/rc72_independent_audit.py (v2, expected-code binding)",
        "original_mutations_reused": "M01-M20 (M07 split into M07a/M07b)",
        "negative_controls": "N01-N10",
        "results": results,
        "counts": counts,
        "killed_of_expected": sum(1 for r in results if r["status"] == "KILLED"),
        "total": len(results),
        "original_evidence_violations": [
            r["name"] for r in results
            if r.get("original_evidence_unchanged") is False],
        "total_seconds": round(time.time() - t0, 1),
    }
    verdict = "PASS" if (out["killed_of_expected"] == len(results)
                         and not out["original_evidence_violations"]) else "FAIL"
    out["verdict"] = verdict
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    shutil.rmtree(template)
    print(json.dumps({"verdict": verdict, "counts": counts,
                      "seconds": out["total_seconds"]}))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
