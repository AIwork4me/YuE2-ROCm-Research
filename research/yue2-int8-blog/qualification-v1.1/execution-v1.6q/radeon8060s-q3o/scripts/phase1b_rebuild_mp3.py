#!/usr/bin/env python3
"""Phase 1b (path B): rebuild the Q3O MP3 inputs from the user-copied FLAC with
the FROZEN WildSongBench prepare_inputs + frozen ffmpeg, and verify every MP3
SHA256 against Q3O_AUDIO_TRANSFER_MANIFEST.csv.

Steps
  1. build INT8 evaluator adapter views (frozen make_eval_adapter.build_adapter)
     for all 384 slots on ext4 (the originals on the Windows desktop are read-only)
  2. build evaluation_inputs_B.jsonl exactly like build_eval_inputs.py
  3. run frozen wsb_eval.prepare_inputs(source, report, mode='shard')
  4. verify sha256(audio.mp3) == manifest q3o_audio_sha256 for all 384
  5. write INPUT_RECONSTRUCTION_REPORT.md + path remap
"""
import argparse, csv, hashlib, json, os, shutil, sys, time
from pathlib import Path


def sha256_file(p: Path, bufsize=8 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-dir", required=True, help="user's read-only B directory (384 slot dirs)")
    ap.add_argument("--eval-root", required=True, help="rebuilt wsb_eval_rocm bundle")
    ap.add_argument("--repo-scripts", required=True, help="dir with make_eval_adapter.py (Q/scripts)")
    ap.add_argument("--state", required=True, help="state root (eval_views/, evaluation_inputs_B.jsonl, scores/)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="F dir for outputs")
    ap.add_argument("--slots", default="", help="comma list of slot ids for a quick subset test")
    ap.add_argument("--skip-views", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    b_dir, eval_root, state, out = Path(a.b_dir), Path(a.eval_root), Path(a.state), Path(a.out)
    repo_scripts = Path(a.repo_scripts)
    out.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo_scripts))
    from make_eval_adapter import build_adapter  # frozen repo script

    man_rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    want = {r["slot_id"]: r for r in man_rows}
    only = set(x for x in a.slots.split(",") if x)

    # ---- 1. adapter views -------------------------------------------------
    views = state / "eval_views" / "B"
    adapter_manifest_path = state / "eval_views" / "adapter_manifests_B.jsonl"
    if not a.skip_views:
        views.mkdir(parents=True, exist_ok=True)
        entries = []
        n = 0
        for slot in sorted(want):
            if only and slot not in only:
                continue
            src, view = b_dir / slot, views / slot
            marker = view / "adapter_manifest.json"
            if marker.is_file() and (view / "audio.flac").is_file():
                m = json.loads(marker.read_text())
                if m.get("original_result_sha256") == sha256_file(src / "result.json"):
                    entries.append({"slot_id": slot, **m}); n += 1; continue
            if view.exists():
                shutil.rmtree(view)
            m = build_adapter(src, view)
            entries.append({"slot_id": slot, **m}); n += 1
            if n % 16 == 0:
                print(f"  views {n} {time.time()-t0:.0f}s", flush=True)
        adapter_manifest_path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in entries))
        print(f"adapter views: {n}", flush=True)

    # ---- 2. evaluation_inputs_B.jsonl (build_eval_inputs.py logic) ---------
    inp = state / "evaluation_inputs_B.jsonl"
    rows = []
    for slot in sorted(want):
        if only and slot not in only:
            continue
        d = b_dir / slot
        view = views / slot
        res = json.loads((d / "result.json").read_text())
        if res.get("status") != "complete":
            continue
        parts = slot.split("_")
        pi, ci = int(parts[1].lstrip("p")), int(parts[2].lstrip("c"))
        req = json.loads((d / "request.json").read_text())
        rel = os.path.relpath(view.resolve(), inp.resolve().parent)
        rows.append({"prompt_index": pi, "candidate_index": ci, "seed": int(req["seed"]), "path": rel,
                     "audio_flac_sha256": sha256_file(view / "audio.flac"),
                     "candidate_dir_sha256": sha256_file(view / "result.json")})
    rows.sort(key=lambda r: (r["prompt_index"], r["candidate_index"]))
    tmp = inp.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(inp)
    print(f"evaluation_inputs rows={len(rows)} sha256={sha256_file(inp)}", flush=True)

    # ---- 3. frozen prepare_inputs ----------------------------------------
    sys.path[:0] = [str(eval_root), str(eval_root / "src"), str(eval_root / "vendor")]
    import wsb_eval
    rel = wsb_eval.verify_release()
    print("verify_release ok:", len(rel["code_files"]), "code files", flush=True)
    report = state / "scores" / "B"
    report.mkdir(parents=True, exist_ok=True)
    am = wsb_eval.prepare_inputs(inp, report, "shard")
    print(f"prepare_inputs rows={len(am)} audio_manifest sha256={sha256_file(report/'audio_manifest.jsonl')}", flush=True)

    # ---- 4. verify MP3 sha256 against the authoritative transfer manifest --
    ident, mism = [], []
    for r in am:
        slot = f"B_p{r['prompt_index']:03d}_c{r['candidate_index']}"
        w = want[slot]
        got = sha256_file(Path(r["audio_path"]))
        enc = json.loads((Path(r["audio_path"]).parent / "encoding.json").read_text())
        rec = {"slot_id": slot, "prompt_index": r["prompt_index"], "candidate_index": r["candidate_index"], "seed": r["seed"],
               "language": r["lang"], "control_lang": r["control_lang"], "clip_id": r["clip_id"], "id": r["id"],
               "flac_sha256_manifest": w["flac_sha256"], "flac_sha256_view": enc.get("source_flac_sha256"),
               "mp3_sha256_manifest": w["q3o_audio_sha256"], "mp3_sha256_local": got,
               "mp3_bytes_manifest": int(w["q3o_audio_bytes"]), "mp3_bytes_local": Path(r["audio_path"]).stat().st_size,
               "mp3_path_historical": w["q3o_audio_path"], "mp3_path_local": r["audio_path"],
               "mp3_match": "MATCH" if got == w["q3o_audio_sha256"] else "MISMATCH",
               "flac_match": "MATCH" if enc.get("source_flac_sha256") == w["flac_sha256"] else "MISMATCH",
               "same_audio_h_ref": w["same_audio_h_ref"], "h_ref_q3o_value": w["h_ref_q3o_value"]}
        ident.append(rec)
        if rec["mp3_match"] != "MATCH" or rec["flac_match"] != "MATCH":
            mism.append(rec)
    n_ok = sum(1 for x in ident if x["mp3_match"] == "MATCH")
    with open(out / "AUDIO_IDENTITY_384.csv", "a", newline="", encoding="utf-8") as f:
        pass  # separate file below; identity is merged in the final report step
    with open(out / "Q3O_MP3_RECONSTRUCTION.csv", "w", newline="", encoding="utf-8") as f:
        wri = csv.DictWriter(f, fieldnames=list(ident[0].keys())); wri.writeheader(); wri.writerows(ident)
    with open(out / "AUDIO_MISSING_OR_MISMATCH.csv", "w", newline="", encoding="utf-8") as f:
        if mism:
            wri = csv.DictWriter(f, fieldnames=list(mism[0].keys())); wri.writeheader(); wri.writerows(mism)
        else:
            f.write("slot_id,prompt_index,candidate_index,seed,language,control_lang,clip_id,id,flac_sha256_manifest,flac_sha256_view,mp3_sha256_manifest,mp3_sha256_local,mp3_bytes_manifest,mp3_bytes_local,mp3_path_historical,mp3_path_local,mp3_match,flac_match,same_audio_h_ref,h_ref_q3o_value\n")
    total_mp3 = sum(x["mp3_bytes_local"] for x in ident)
    summary = {
        "schema": "yue2-v16q-q3o-mp3-reconstruction/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "frozen wsb_eval.prepare_inputs (shard) + frozen bin/ffmpeg 7.1.1 libmp3lame 192k from verified FLAC",
        "evaluator_root": str(eval_root), "evaluator_code_files": len(rel["code_files"]),
        "wsb_eval_sha256": sha256_file(eval_root / "wsb_eval.py"),
        "ffmpeg_manifest_sha256": sha256_file(eval_root / "configs/ffmpeg_manifest.json"),
        "evaluation_inputs_path": str(inp), "evaluation_inputs_sha256": sha256_file(inp), "evaluation_inputs_rows": len(rows),
        "audio_manifest_path": str(report / "audio_manifest.jsonl"), "audio_manifest_sha256": sha256_file(report / "audio_manifest.jsonl"),
        "audio_manifest_rows": len(am),
        "mp3_match": n_ok, "mp3_mismatch": len(ident) - n_ok, "rows_checked": len(ident),
        "mp3_bytes_total": total_mp3, "mp3_bytes_expected": 2082032832, "mp3_bytes_match": total_mp3 == 2082032832,
        "historical_audio_manifest_sha256": "83e178ae9b180a0658d60afefcbbb74b2d1dbde221b1759804d5902656130492",
        "historical_evaluation_inputs_sha256": "3a02eea640c925cdc1c3fab88cd259db61244142f0c59b4a67130846637df9e6",
        "note": "local manifests carry remapped absolute paths so their file hashes differ from the historical /home/<user>/... files; per-row identity is verified by MP3/FLAC SHA256",
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    json.dump(summary, open(out / "Q3O_MP3_RECONSTRUCTION.json", "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("mp3_match", "mp3_mismatch", "mp3_bytes_total", "mp3_bytes_match", "evaluation_inputs_rows", "audio_manifest_rows", "elapsed_seconds")}), flush=True)
    print("PHASE1B_DONE", flush=True)
    return 0 if n_ok == len(ident) else 1


if __name__ == "__main__":
    raise SystemExit(main())
