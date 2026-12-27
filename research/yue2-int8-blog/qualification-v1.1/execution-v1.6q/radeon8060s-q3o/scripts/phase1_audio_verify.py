#!/usr/bin/env python3
"""Phase 1: verify the 384 user-copied FLAC files against the authoritative
Q3O_AUDIO_TRANSFER_MANIFEST.csv by SHA256 (never by filename/seed alone).

Outputs (into --out):
  AUDIO_INVENTORY.json         raw scan of the B directory
  AUDIO_IDENTITY_384.csv       per-slot identity (manifest fields + local verification)
  AUDIO_HASH_VERIFICATION.json summary
  AUDIO_MISSING_OR_MISMATCH.csv rows that failed
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path


def sha256_file(p: Path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ffprobe(p: Path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
           "stream=sample_rate,channels,codec_name,bits_per_raw_sample,duration_ts,nb_frames:format=duration",
           "-of", "json", str(p)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr.strip()}
    d = json.loads(out.stdout or "{}")
    s = (d.get("streams") or [{}])[0]
    fmt = d.get("format") or {}
    return {
        "codec": s.get("codec_name"),
        "sample_rate": int(s["sample_rate"]) if s.get("sample_rate") else None,
        "channels": s.get("channels"),
        "bits_per_raw_sample": s.get("bits_per_raw_sample"),
        "duration_ts": int(s["duration_ts"]) if s.get("duration_ts") else None,
        "duration": float(fmt["duration"]) if fmt.get("duration") else None,
    }


def scan_inventory(b_dir: Path):
    inv = {"root": str(b_dir), "slot_dirs": [], "file_types": {}, "total_files": 0, "total_bytes": 0}
    for d in sorted(b_dir.iterdir()):
        if not d.is_dir():
            continue
        files = sorted(p for p in d.rglob("*") if p.is_file())
        entry = {"slot_dir": d.name, "files": [p.name for p in files], "n_files": len(files),
                 "bytes": sum(p.stat().st_size for p in files),
                 "has_flac": any(p.suffix == ".flac" for p in files),
                 "has_mp3": any(p.suffix == ".mp3" for p in files),
                 "has_wav": any(p.suffix == ".wav" for p in files),
                 "json_files": [p.name for p in files if p.suffix == ".json"]}
        inv["slot_dirs"].append(entry)
        inv["total_files"] += len(files)
        inv["total_bytes"] += entry["bytes"]
        for p in files:
            inv["file_types"][p.suffix] = inv["file_types"].get(p.suffix, 0) + 1
    inv["n_slot_dirs"] = len(inv["slot_dirs"])
    return inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b_dir, man, out = Path(a.b_dir), Path(a.manifest), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man_sha = sha256_file(man)
    rows = list(csv.DictReader(open(man, newline="", encoding="utf-8")))
    print(f"manifest sha256={man_sha} rows={len(rows)}", flush=True)
    inv = scan_inventory(b_dir)
    inv["manifest_sha256"] = man_sha
    inv["manifest_rows"] = len(rows)
    json.dump(inv, open(out / "AUDIO_INVENTORY.json", "w"), indent=1)
    print(f"inventory: {inv['n_slot_dirs']} slot dirs, {inv['total_files']} files, {inv['total_bytes']} B", flush=True)

    by_slot_local = {d["slot_dir"] for d in inv["slot_dirs"]}
    man_slots = [r["slot_id"] for r in rows]
    assert len(man_slots) == len(set(man_slots)), "duplicate slot_id in manifest"
    extra_local = sorted(by_slot_local - set(man_slots))
    missing_dirs = sorted(set(man_slots) - by_slot_local)

    ident, bad = [], []
    n_match = n_mismatch = 0
    flac_bytes_total = 0
    mp3_bytes_total = 0
    langs = {}
    seeds = set()
    for i, r in enumerate(rows):
        slot = r["slot_id"]
        rec = {
            "slot_id": slot, "prompt_index": int(r["prompt_index"]), "candidate_index": int(r["candidate_index"]),
            "seed": int(r["seed"]), "language": r["lang"],
            "flac_sha256_manifest": r["flac_sha256"], "flac_bytes_manifest": int(r["flac_bytes"]),
            "flac_seconds_manifest": float(r["flac_seconds"]), "flac_samplerate_manifest": int(r["flac_samplerate"]),
            "flac_channels_manifest": int(r["flac_channels"]),
            "q3o_audio_sha256_manifest": r["q3o_audio_sha256"], "q3o_audio_bytes_manifest": int(r["q3o_audio_bytes"]),
            "same_audio_h_ref": r["same_audio_h_ref"], "h_ref_slot_id": r["h_ref_slot_id"],
            "h_ref_q3o_value": r["h_ref_q3o_value"],
            "flac_sha256_local": "", "flac_bytes_local": 0, "flac_seconds_local": None,
            "flac_samplerate_local": None, "flac_channels_local": None, "flac_codec_local": None,
            "local_flac_path": "", "flac_match": "MISSING", "probe": "",
        }
        langs[r["lang"]] = langs.get(r["lang"], 0) + 1
        seeds.add(int(r["seed"]))
        p = b_dir / slot / "audio.flac"
        if p.exists():
            rec["local_flac_path"] = str(p)
            rec["flac_bytes_local"] = p.stat().st_size
            rec["flac_sha256_local"] = sha256_file(p)
            pr = ffprobe(p)
            rec["flac_seconds_local"] = round(pr.get("duration") or 0, 3)
            rec["flac_samplerate_local"] = pr.get("sample_rate")
            rec["flac_channels_local"] = pr.get("channels")
            rec["flac_codec_local"] = pr.get("codec")
            ok = (rec["flac_sha256_local"] == r["flac_sha256"] and rec["flac_bytes_local"] == int(r["flac_bytes"]))
            rec["flac_match"] = "MATCH" if ok else "MISMATCH"
            if ok:
                n_match += 1; flac_bytes_total += rec["flac_bytes_local"]
            else:
                n_mismatch += 1
                rec["probe"] = json.dumps(pr)
                bad.append({k: rec[k] for k in ("slot_id", "flac_sha256_manifest", "flac_sha256_local", "flac_bytes_manifest", "flac_bytes_local", "flac_match")})
        else:
            bad.append({"slot_id": slot, "flac_sha256_manifest": r["flac_sha256"], "flac_sha256_local": "", "flac_bytes_manifest": r["flac_bytes"], "flac_bytes_local": 0, "flac_match": "MISSING"})
        ident.append(rec)
        if (i + 1) % 32 == 0:
            print(f"  {i+1}/{len(rows)} match={n_match} mismatch={n_mismatch} {time.time()-t0:.0f}s", flush=True)
    mp3_bytes_total = sum(int(r["q3o_audio_bytes"]) for r in rows)
    cols = list(ident[0].keys())
    with open(out / "AUDIO_IDENTITY_384.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(ident)
    with open(out / "AUDIO_MISSING_OR_MISMATCH.csv", "w", newline="", encoding="utf-8") as f:
        if bad:
            w = csv.DictWriter(f, fieldnames=list(bad[0].keys())); w.writeheader(); w.writerows(bad)
        else:
            f.write("slot_id,flac_sha256_manifest,flac_sha256_local,flac_bytes_manifest,flac_bytes_local,flac_match\n")
    n_prompts = len({r["prompt_index"] for r in rows})
    per_prompt = {}
    for r in rows:
        per_prompt.setdefault(r["prompt_index"], []).append(r["candidate_index"])
    two_each = all(sorted(v) == ["0", "1"] for v in per_prompt.values())
    summary = {
        "schema": "yue2-v16q-audio-hash-verification/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": str(man), "manifest_sha256": man_sha,
        "manifest_sha256_expected": "16671f965ee77382c18574a3b91de71d9b7794e3a7da22fcf2794f9e5e1dd2bb",
        "manifest_sha256_match": man_sha == "16671f965ee77382c18574a3b91de71d9b7794e3a7da22fcf2794f9e5e1dd2bb",
        "manifest_rows": len(rows), "manifest_prompts": n_prompts,
        "manifest_two_candidates_per_prompt": two_each,
        "manifest_languages": langs, "manifest_unique_seeds": len(seeds),
        "local_b_dir": str(b_dir), "local_slot_dirs": inv["n_slot_dirs"],
        "local_extra_slot_dirs": extra_local, "local_missing_slot_dirs": missing_dirs,
        "local_file_types": inv["file_types"], "local_has_mp3": any(d["has_mp3"] for d in inv["slot_dirs"]),
        "local_has_wav": any(d["has_wav"] for d in inv["slot_dirs"]),
        "flac_match": n_match, "flac_mismatch": n_mismatch,
        "flac_bytes_total_matched": flac_bytes_total,
        "flac_bytes_expected": 16989125066,
        "flac_bytes_total_match": flac_bytes_total == 16989125066,
        "q3o_mp3_bytes_manifest_total": mp3_bytes_total,
        "q3o_mp3_bytes_expected": 2082032832,
        "q3o_mp3_bytes_match": mp3_bytes_total == 2082032832,
        "flac_identity_verified": n_match == 384 and n_mismatch == 0,
        "same_source_h_ref_count": sum(1 for r in rows if r["same_audio_h_ref"] == "1"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "matching_method": "SHA256 of local audio.flac vs manifest flac_sha256 (no filename/seed matching)",
    }
    json.dump(summary, open(out / "AUDIO_HASH_VERIFICATION.json", "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("flac_match", "flac_mismatch", "flac_bytes_total_matched", "flac_bytes_total_match", "q3o_mp3_bytes_match", "same_source_h_ref_count", "manifest_languages", "manifest_unique_seeds", "elapsed_seconds")}, indent=1), flush=True)
    print("PHASE1_HASH_DONE", flush=True)


if __name__ == "__main__":
    main()
