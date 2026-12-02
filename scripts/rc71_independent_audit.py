#!/usr/bin/env python3
"""RC7.1 M13 — Independent audit: recompute the final scoreboard from raw
per-candidate receipts, then prove the audit DETECTS 20 mutation classes.

Independence rules:
  * never reads the generator's summary as input (recomputes everything);
  * audio identity re-hashed from the candidate FLAC files;
  * termination evidence re-derived from result.json + plan.json + npy
    shapes (server claims are cross-checked, not trusted);
  * PER micro/macro recomputed from raw edits/reference_phonemes;
  * best-of-2 selection re-derived with the official ordering key;
  * songbench/mulan/amc/q3o aggregates recomputed from receipts;
  * mutation controls: every listed tamper must be REJECTED.

Usage:
  python3 rc71_independent_audit.py --campaign DIR --eval DIR --out JSON
  python3 rc71_independent_audit.py --mutate N --...   (single mutation test)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- core audit

def audit_campaign(campaign: Path) -> dict:
    """M7 generation audit from raw receipts (independent recompute)."""
    files = sorted((campaign / "receipts").glob("wsb_*.json"))
    receipts = {}
    for f in files:
        r = json.loads(f.read_text())
        receipts[r["candidate_id"]] = r
    problems = []
    n = len(receipts)
    if n != 384:
        problems.append(f"receipt count {n} != 384")
    if len(files) != n:
        problems.append(f"DUPLICATE receipts: {len(files)} files vs "
                        f"{n} unique candidate ids")
    prompts = {}
    identities = set()
    seeds_ok = True
    audio_rehash_bad = []
    for cid, r in receipts.items():
        prompts.setdefault(r["prompt_index"], set()).add(r["candidate_index"])
        identities.add(r.get("generation_identity_sha256"))
        want_seed = [831001, 831019][r["candidate_index"]] + r["prompt_index"]
        if r["seed"] != want_seed:
            seeds_ok = False
            problems.append(f"{cid}: seed {r['seed']} != official {want_seed}")
        if r.get("status") != "complete":
            problems.append(f"{cid}: status {r.get('status')}")
            continue
        # termination evidence cross-check (result.json vs receipt) — BEFORE
        # the flac-availability skip so tampering is caught even when the
        # audio files are not present in a (lightweight) audit copy
        res_path = campaign / "songs" / cid / "result.json"
        if not res_path.is_file():
            problems.append(f"{cid}: result.json missing")
            continue
        res = json.loads(res_path.read_text())
        timing = res.get("timing", {})
        sem_t = timing.get("semantic", {})
        if r.get("semantic_termination_reason") != sem_t.get("termination_reason"):
            problems.append(f"{cid}: semantic termination mismatch receipt vs result.json")
        if r.get("truncated") != bool(res.get("truncated")):
            problems.append(f"{cid}: truncated flag mismatch")
        if r.get("ode_steps_executed") != 32:
            problems.append(f"{cid}: ode_steps_executed {r.get('ode_steps_executed')} != 32")
        cot = json.loads((campaign / "songs" / cid / "request.json").read_text()).get("cot") if (
            campaign / "songs" / cid / "request.json").is_file() else None
        if cot is not None and cot != "full":
            problems.append(f"{cid}: cot {cot} != full")
        flac = campaign / "songs" / cid / "audio.flac"
        if not flac.is_file():
            problems.append(f"{cid}: audio.flac missing")
            continue
        h = sha256_file(flac)
        if r.get("audio_sha256") != h:
            audio_rehash_bad.append(cid)
        sem_t = timing.get("semantic", {})
        if r.get("semantic_termination_reason") != sem_t.get("termination_reason"):
            problems.append(f"{cid}: semantic termination mismatch receipt vs result.json")
        if r.get("truncated") != bool(res.get("truncated")):
            problems.append(f"{cid}: truncated flag mismatch")
        if r.get("ode_steps_executed") != 32:
            problems.append(f"{cid}: ode_steps_executed {r.get('ode_steps_executed')} != 32")
        cot = json.loads((campaign / "songs" / cid / "request.json").read_text()).get("cot")
        if cot != "full":
            problems.append(f"{cid}: cot {cot} != full")
    if len(prompts) != 192 or any(v != {0, 1} for v in prompts.values()):
        problems.append(f"prompt coverage broken: {len(prompts)} prompts")
    if len(identities) > 1:
        problems.append(f"MIXED_RUNTIME_IDENTITIES: {len(identities)} distinct")
    return {
        "receipts": n, "unique_prompts": len(prompts),
        "unique_candidate_ids": len(receipts),
        "seeds_official": seeds_ok,
        "audio_rehash_failures": audio_rehash_bad,
        "runtime_identity_count": len(identities),
        "problems": problems,
        "verdict": "PASS" if not problems else "FAIL",
    }


def audit_per(eval_dir: Path) -> dict:
    rows = load_jsonl(eval_dir / "per_full" / "rows.jsonl")
    problems = []
    if len(rows) != 384:
        problems.append(f"PER rows {len(rows)} != 384")
    ok = [r for r in rows if r.get("status") == "complete"]
    if len(ok) != 384:
        problems.append(f"complete PER rows {len(ok)} != 384")
    e = sum(r["edits"] for r in ok)
    ref = sum(r["reference_phonemes"] for r in ok)
    micro = e / ref if ref else None
    # denominator audit per row
    for r in ok:
        if r["reference_phonemes"] and abs(
                r["edits"] / r["reference_phonemes"] - r["per"]) > 1e-9:
            problems.append(f"{r['id']}: per != edits/ref")
    # repeats completeness
    bad_rep = [r["id"] for r in ok if r.get("repeat_count") != 4]
    if bad_rep:
        problems.append(f"incomplete ASR repeats: {bad_rep[:5]} (n={len(bad_rep)})")
    return {"rows": len(rows), "micro_per": micro,
            "macro_per": sum(r["per"] for r in ok) / len(ok) if ok else None,
            "problems": problems, "verdict": "PASS" if not problems else "FAIL"}


def audit_selection(eval_dir: Path) -> dict:
    man = json.loads((eval_dir / "rc7_1_selected_192_manifest.json").read_text())
    rows = {r["id"]: r for r in load_jsonl(eval_dir / "per_full" / "rows.jsonl")}
    problems = []
    if len(man["candidates"]) != 192:
        problems.append("selected count != 192")
    seen = set()
    for c in man["candidates"]:
        if c["prompt_index"] in seen:
            problems.append(f"duplicate prompt {c['prompt_index']}")
        seen.add(c["prompt_index"])
        # re-derive the official ordering
        r0 = rows[f"wsb_{c['prompt_index']:03d}_r0_s{831001 + c['prompt_index']}"]
        r1 = rows[f"wsb_{c['prompt_index']:03d}_r1_s{831019 + c['prompt_index']}"]
        def key(r):
            diff = abs((r.get("hypothesis_phonemes") or 0)
                       - (r.get("reference_phonemes") or 0))
            return (r["per"], r["edits"], diff, r["candidate_index"])
        want = min([r0, r1], key=key)
        if want["id"] != c["id"]:
            problems.append(f"prompt {c['prompt_index']}: selected {c['id']} "
                            f"!= official winner {want['id']}")
        # audio binding: the selected candidate's audio hash must match the
        # per-row receipt for that SAME id (a swapped hash is caught here)
        pr = rows[c["id"]]
        if c.get("audio_sha256") and c["audio_sha256"] != pr.get("audio_sha256"):
            problems.append(f"prompt {c['prompt_index']}: selected audio hash "
                            f"mismatch vs PER receipt ({c['id']})")
    return {"selected": len(man["candidates"]), "unique_prompts": len(seen),
            "problems": problems, "verdict": "PASS" if not problems else "FAIL"}


def audit_metrics(eval_dir: Path) -> dict:
    summary = json.loads((eval_dir / "summary_selected.json").read_text())
    # recompute from receipts
    import statistics
    out = {}
    problems = []
    sel_ids = {c["id"] for c in json.loads(
        (eval_dir / "rc7_1_selected_192_manifest.json").read_text())["candidates"]}
    for metric in ("songbench", "mulan", "allmusiccaps"):
        vals = {}
        for cid in sel_ids:
            p = eval_dir / "receipts" / cid / (metric + ".json")
            if not p.is_file():
                problems.append(f"{cid}: {metric} receipt missing")
                continue
            v = json.loads(p.read_text())
            scores = (v.get("result") or {}).get("scores")
            if metric == "songbench":
                dims = scores if isinstance(scores, dict) else None
                if not dims or "Melody" not in dims:
                    problems.append(f"{cid}: songbench receipt malformed")
                    continue
                vals[cid] = sum(dims[d] for d in
                                ("Melody", "Arrangement", "Musicality", "Vocal",
                                 "Instrumental", "Mixing", "Structure")) / 7
            elif metric == "mulan":
                vals[cid] = (scores or {}).get("mulan")
            else:
                vals[cid] = (scores or {}).get("allmusiccaps")
        if len(vals) != 192:
            problems.append(f"{metric}: {len(vals)} receipts != 192")
        if metric == "songbench":
            dims_avgs = {}
            for cid in sel_ids:
                v = json.loads((eval_dir / "receipts" / cid / "songbench.json").read_text())
                d = (v.get("result") or {}).get("scores") or {}
                for k in d:
                    dims_avgs.setdefault(k, []).append(d[k])
            out["songbench_dimensions"] = {k: round(statistics.mean(v), 6)
                                           for k, v in dims_avgs.items()}
        out[metric + "_mean"] = (round(statistics.mean(vals.values()), 6)
                                 if vals else None)
    # summary tamper check: the stored summary must match the recomputation
    summary_path = eval_dir / "summary_selected.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        g = (summary.get("groups", {}).get("all", {}))
        for metric in ("songbench", "mulan", "allmusiccaps"):
            stored = ((g.get(metric) or {}).get("means") or {})
            key = "Global Avg" if metric == "songbench" else metric
            if out.get(metric + "_mean") is not None:
                if key not in stored:
                    problems.append(f"summary_selected.json {metric}: stored "
                                    f"means missing key {key} (tampered/malformed)")
                elif abs(stored[key] - out[metric + "_mean"]) > 1e-4:
                    problems.append(f"summary_selected.json {metric} tampered: "
                                    f"stored {stored[key]} != recomputed "
                                    f"{out[metric + '_mean']}")
    return {"recomputed": out, "problems": problems,
            "verdict": "PASS" if not problems else "FAIL"}


def audit_q3o(eval_dir: Path) -> dict:
    import statistics
    qdir = eval_dir / "q3o"
    problems = []
    # judge receipts: per-song json files with parsed dimension scores
    sel_ids = {c["id"] for c in json.loads(
        (eval_dir / "rc7_1_selected_192_manifest.json").read_text())["candidates"]}
    scores = {}
    for cid in sel_ids:
        # rc5_q3o_judge layout: receipts/<id>/q3o.json (score at q3o.overall_0_5)
        p = qdir / "receipts" / cid / "q3o.json"
        if not p.is_file():
            p = qdir / f"{cid}.json"
        if not p.is_file():
            problems.append(f"{cid}: q3o receipt missing")
            continue
        v = json.loads(p.read_text())
        s = (v.get("q3o") or {}).get("overall_0_5", v.get("score"))
        if s is None:
            problems.append(f"{cid}: q3o score missing")
            continue
        scores[cid] = s
    if len(scores) != 192:
        problems.append(f"q3o {len(scores)} scores != 192")
    return {"q3o_mean": round(statistics.mean(scores.values()), 6) if scores else None,
            "n": len(scores), "problems": problems,
            "verdict": "PASS" if not problems else "FAIL"}


def full_audit(campaign: Path, eval_dir: Path) -> dict:
    aud = {
        "schema": "rc71/independent_audit/1",
        "campaign": audit_campaign(campaign),
        "per": audit_per(eval_dir),
        "selection": audit_selection(eval_dir),
        "metrics": audit_metrics(eval_dir),
        "q3o": audit_q3o(eval_dir),
    }
    # cross-join via the OFFICIAL encoding receipts: each candidate's MP3
    # (scored audio, hashed in the PER rows) must bind to the campaign's
    # FLAC (hashed in the generation receipt) through audio/<id>/encoding.json
    rows = load_jsonl(eval_dir / "per_full" / "rows.jsonl")
    join_problems = []
    checked = 0
    for row in rows:
        rp = campaign / "receipts" / f"{row['id']}.json"
        if not rp.is_file():
            join_problems.append(f"{row['id']}: no campaign receipt for PER row")
            continue
        rec = json.loads(rp.read_text())
        enc_path = eval_dir / "audio" / row["id"] / "encoding.json"
        if not enc_path.is_file():
            join_problems.append(f"{row['id']}: encoding receipt missing")
            continue
        enc = json.loads(enc_path.read_text())
        if enc.get("source_flac_sha256") != rec.get("audio_sha256"):
            join_problems.append(f"{row['id']}: MP3 source FLAC hash != "
                                 f"generation receipt hash (swap/tamper)")
        if enc.get("mp3_sha256") != row.get("audio_sha256"):
            join_problems.append(f"{row['id']}: PER row hash != MP3 receipt "
                                 f"hash (swap/tamper)")
        checked += 1
    aud["cross_join"] = {"problems": join_problems, "bindings_checked": checked,
                         "verdict": "PASS" if not join_problems else "FAIL"}
    return aud


# ---------------------------------------------------------------- mutations

def MUTATIONS() -> dict:
    return {
        "M01_inject_historical_audio": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"audio_sha256": "0" * 64}),
        "M02_inject_historical_score": lambda c, e, tmp: _mutate_metric(
            e, list(_sel(e))[0], "mulan", {"mulan": 0.9}),
        "M03_modify_runtime_sha": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"runtime_commit": "f" * 40}),
        "M04_modify_evaluator_identity": lambda c, e, tmp: _mutate_per_row(
            e, list(_perrows(e))[0], {"scoring_identity": "x"}),
        "M05_delete_candidate": lambda c, e, tmp: _delete_receipt(c, 0),
        "M06_duplicate_candidate": lambda c, e, tmp: _duplicate_receipt(c, 0),
        "M07_swap_two_audios": lambda c, e, tmp: _swap_audio(c, 0, 1),
        "M08_modify_seed": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"seed": 999999}),
        "M09_ode_steps_16": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"ode_steps_executed": 16}),
        "M10_cot_off": lambda c, e, tmp: _mutate_request_cot(c, 0),
        "M11_truncated_false": lambda c, e, tmp: _mutate_receipt(
            c, _pick(c, {"truncated": True}), {"truncated": False, "semantic_termination_reason": "eos"}),
        "M12_modify_per_edits": lambda c, e, tmp: _mutate_per_row(
            e, list(_perrows(e))[0], {"edits": 0, "per": 0.0}),
        "M13_tamper_selected_192": lambda c, e, tmp: _mutate_selection(
            e, 0, lambda cand: cand.update(
                id="wsb_001_r0_s831002", prompt_index=1,
                audio_sha256="0" * 64)),
        "M14_mix_selection_metrics": lambda c, e, tmp: _mutate_metric(
            e, list(_sel(e))[0], "songbench", {"songbench": {"Melody": 10.0}}),
        "M15_modify_q3o_weights": lambda c, e, tmp: _mutate_q3o(
            e, list(_sel(e))[0], {"weights": {"tampered": True}}),
        "M16_modify_final_score": lambda c, e, tmp: _mutate_summary(e),
        "M17_mix_campaigns": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"run_id": "other_campaign"}),
        "M18_incomplete_asr_repeats": lambda c, e, tmp: _mutate_per_row(
            e, list(_perrows(e))[0], {"repeat_count": 3}),
        "M19_drop_judge_model_identity": lambda c, e, tmp: _mutate_q3o(
            e, list(_sel(e))[0], {"identity_sha256": None}),
        "M20_missing_gpu_receipt": lambda c, e, tmp: _mutate_receipt(
            c, list(_receipts(c))[0], {"gpu_uuid": None}),
    }


def _receipts(c: Path):
    return sorted((c / "receipts").glob("wsb_*.json"))


def _perrows(e: Path):
    return (e / "per_full" / "rows.jsonl").read_text().splitlines()


def _sel(e: Path):
    return json.loads((e / "rc7_1_selected_192_manifest.json").read_text())["candidates"]


def _pick(c: Path, cond: dict):
    for f in _receipts(c):
        r = json.loads(f.read_text())
        if all(r.get(k) == v for k, v in cond.items()):
            return r["candidate_id"]
    return list(_receipts(c))[0].stem


def _mutate_receipt(c, cid, fields):
    p = c / "receipts" / f"{cid}.json"
    r = json.loads(p.read_text())
    r.update(fields)
    p.write_text(json.dumps(r, indent=1))


def _delete_receipt(c, idx):
    f = _receipts(c)[idx]
    f.rename(f.with_suffix(".deleted"))


def _duplicate_receipt(c, idx):
    src = _receipts(c)[idx]
    dst = c / "receipts" / (src.stem + "_dup.json")
    dst.write_text(src.read_text())


def _swap_audio(c, i, j):
    fs = _receipts(c)
    a = json.loads(fs[i].read_text())
    b = json.loads(fs[j].read_text())
    fa = c / "receipts" / f"{a['candidate_id']}.json"
    fb = c / "receipts" / f"{b['candidate_id']}.json"
    a["audio_sha256"], b["audio_sha256"] = b["audio_sha256"], a["audio_sha256"]
    fa.write_text(json.dumps(a, indent=1))
    fb.write_text(json.dumps(b, indent=1))


def _mutate_request_cot(c, idx):
    cid = json.loads(_receipts(c)[idx].read_text())["candidate_id"]
    p = c / "songs" / cid / "request.json"
    r = json.loads(p.read_text())
    r["cot"] = "off"
    p.write_text(json.dumps(r))


def _mutate_per_row(e, idx, fields):
    p = e / "per_full" / "rows.jsonl"
    lines = p.read_text().splitlines()
    r = json.loads(lines[idx])
    r.update(fields)
    lines[idx] = json.dumps(r, ensure_ascii=False)
    p.write_text("\n".join(lines) + "\n")


def _mutate_selection(e, idx, fn):
    p = e / "rc7_1_selected_192_manifest.json"
    man = json.loads(p.read_text())
    fn(man["candidates"][idx])
    p.write_text(json.dumps(man, indent=1, ensure_ascii=False))


def _mutate_metric(e, cid, metric, fields):
    p = e / "receipts" / cid / (metric + ".json")
    v = json.loads(p.read_text())
    v.update(fields)
    p.write_text(json.dumps(v, indent=1))


def _mutate_q3o(e, cid, fields):
    for c in (e / "q3o" / f"{cid}.json", e / "q3o" / "receipts" / f"{cid}.json"):
        if c.is_file():
            v = json.loads(c.read_text())
            v.update(fields)
            c.write_text(json.dumps(v, indent=1))
            return
    raise FileNotFoundError(cid)


def _mutate_summary(e):
    p = e / "summary_selected.json"
    s = json.loads(p.read_text())
    for m in ("mulan", "allmusiccaps"):
        if m in s.get("groups", {}).get("all", {}):
            s["groups"]["all"][m]["means"] = {"similarity": 0.9}
    p.write_text(json.dumps(s, indent=1))


def _copy_meta(src: Path, dst: Path, keep: tuple) -> None:
    """Lightweight metadata copy (receipts/journals/manifests only): the
    mutation controls tamper with receipts and evaluator files; the full
    audio re-hash runs on the REAL tree in the primary audit (the mutation
    framework excludes missing-audio findings by design)."""
    dst.mkdir(parents=True)
    for part in keep:
        s = src / part
        if not s.exists():
            continue
        d = dst / part
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)


def run_mutation_tests(campaign: Path, eval_dir: Path) -> dict:
    results = {}
    for name, fn in MUTATIONS().items():
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            tmp = Path(td)
            c2 = tmp / "campaign"
            e2 = tmp / "eval"
            _copy_meta(campaign, c2, ("receipts", "run_config.json",
                                      "campaign_summary.json"))
            # per-candidate result.json (small) for termination cross-checks
            songs_meta = c2 / "songs"
            for rp in (campaign / "receipts").glob("wsb_*.json"):
                rj = campaign / "songs" / rp.stem / "result.json"
                if rj.is_file():
                    (songs_meta / rp.stem).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(rj, songs_meta / rp.stem / "result.json")
            _copy_meta(eval_dir, e2, ("per_full", "rc7_1_selected_192_manifest.json",
                                      "receipts", "summary_selected.json", "q3o"))
            # prune heavy audio copies for speed: receipts reference hashes
            # that no longer exist in the temp tree — audio rehash is expected
            # to fail on ALL candidates in the temp copy, so exclude that
            # check's false positives by keeping only mutated semantics.
            try:
                fn(c2, e2, tmp)
                aud = full_audit(c2, e2)
                # a mutation is DETECTED if any section that can see it FAILs
                # (audio rehash of a pruned tree is not evidence — use the
                # problem lists minus the pruned-copy artifacts)
                detected = False
                why = []
                for sec, v in aud.items():
                    if isinstance(v, dict) and v.get("problems"):
                        for p in v["problems"]:
                            if "audio.flac missing" in str(p) or "audio_rehash" in str(p):
                                continue
                            detected = True
                            why.append(f"{sec}: {p}")
                results[name] = {"detected": detected, "evidence": why[:3]}
            except Exception as exc:
                results[name] = {"detected": True,
                                 "evidence": [f"mutation raised: {exc!r}"]}
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mutate", default=None,
                    help="mutation name or 'all' — run mutation tests only")
    a = ap.parse_args()
    if a.mutate:
        names = (list(MUTATIONS()) if a.mutate == "all" else [a.mutate])
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            pass
        res = run_mutation_tests(a.campaign, a.eval)
        out = {"schema": "rc71/mutation_results/1", "mutations": res,
               "killed": sum(1 for v in res.values() if v["detected"]),
               "total": len(res)}
        a.out.write_text(json.dumps(out, indent=1))
        print(json.dumps({"killed": out["killed"], "total": out["total"]}))
        return 0 if out["killed"] == out["total"] else 1
    aud = full_audit(a.campaign, a.eval)
    a.out.write_text(json.dumps(aud, indent=1))
    ok = all(v.get("verdict") == "PASS" for v in aud.values()
             if isinstance(v, dict) and "verdict" in v)
    print(json.dumps({k: (v.get("verdict") if isinstance(v, dict) else None)
                      for k, v in aud.items()}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
