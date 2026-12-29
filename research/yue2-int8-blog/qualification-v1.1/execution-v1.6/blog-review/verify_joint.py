#!/usr/bin/env python3
"""Read-only by default. Independently reconcile the RX ledger and Windows R3 judge."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import io
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
RX = HERE.parent / "closeout-rx7900xtx-final" / "public_evidence"
NUM = HERE / "numeric"
DIMS = ("vocal_timbre", "vocal_gender", "genre", "mood", "inst", "tempo", "key")
METRICS = ("per", "songbench", "mulan", "allmusiccaps", "q3o")
SOURCE = ("Q3O_RESULTS_B.jsonl", "Q3O_EXPECTED_AUDIO_LENGTHS.json", "WSB_BOOTSTRAP_CI.csv",
          "Q3O_CROSS_DEVICE_COMPARISON.csv", "Q3O_THINKER_GPU_VS_CPU.json")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def unique(rows, n):
    table = {r["slot_id"]: r for r in rows}
    require(len(table) == len(rows) == n, "duplicate or missing candidate")
    return table


def weighted(row):
    total = mass = 0
    for d in DIMS:
        w = int(row[d + "_weight"])
        value = row[d]
        require(0 <= w <= 5 and (w == 0) == (value in (None, "")), "invalid dimension applicability")
        if w:
            x = float(value)
            require(0 <= x <= 5 and (d == "key" or x.is_integer()), "invalid dimension score")
            total += x * w
            mass += w
    require(mass and abs(total / mass - float(row["q3o"])) < 1e-12, "invalid Q3O weighted score")
    return total / mass


def project(r3, candidates, repeats):
    src = [json.loads(line) for line in (r3 / SOURCE[0]).read_text().splitlines()]
    rows = unique(src, 384)
    lengths = json.loads((r3 / SOURCE[1]).read_text())["slots"]
    require(rows.keys() == candidates.keys() == lengths.keys(), "R3 candidate sets")
    for field in ("runtime_fingerprint_sha256", "engine_variant"):
        require(len({x[field] for x in src}) == 1 and src[0][field], "mixed or absent judge identity")
    output = []
    for key in sorted(rows):
        r, c, audio = rows[key], candidates[key], lengths[key]
        require(all(r[k] == int(c[k]) for k in ("seed", "prompt_index", "candidate_index")), "slot identity")
        require(r["flac_sha256"] == c["audio_sha256"], "FLAC identity")
        require(r["audio_sha256_mp3"] == audio["mp3_sha256"] and r["pcm_sha256"] == audio["pcm_sha256"],
                "MP3/PCM identity")
        require(all(t["prepared_mp3_sha256"] == r["audio_sha256_mp3"] for t in repeats[key]), "ASR/Q3O MP3 mismatch")
        require(r["input_samples"] == audio["samples"] > 0 and not audio["nonfinite"] and
                r["feature_frames"] == (audio["samples"] + 159) // 160, "audio coverage")
        require(r["status"] == "complete" and r["finish_reason"] == "stop" and r["truncated"] is False
                and r["platform_canary_all_ok"] is True and r["full_audio_no_truncation"] is True
                and r["invalid_score_count"] == 0, "invalid receipt")
        require(set(r["dimensions"]) == set(DIMS), "dimension names")
        d = {k: r[k] for k in ("slot_id", "language", "input_samples", "feature_frames", "inference_seconds")}
        d["q3o"] = r["score"]
        for name in DIMS:
            u = r["dimensions"][name]
            require(type(u["weight"]) is int and (u["score"] is None or type(u["score"]) in (int, float)),
                    "non-numeric subscore")
            d[name], d[name + "_weight"] = u["score"], u["weight"]
        weighted(d)
        output.append(d)
    return csv_bytes(output)


def score_rows(candidates, generation, repeats, qrows):
    require(candidates.keys() == generation.keys() == repeats.keys() == qrows.keys(), "slot keys")
    all_rows = []
    for key in sorted(candidates):
        c, g, q = candidates[key], generation[key], qrows[key]
        p, i = int(c["prompt_index"]), int(c["candidate_index"])
        require(key == f"B_p{p:03d}_c{i}" and i in (0, 1) and 0 <= p < 192, "slot format")
        require(c["audio_sha256"] == g["flac_sha256"] and c["seed"] == g["seed"], "generation identity")
        require(sorted(int(r["repeat_index"]) for r in repeats[key]) == [0, 1, 2, 3], "four ASR repeats")
        require(all(t["audio_sha256"] == c["audio_sha256"] and t["status"] == "complete" for t in repeats[key]),
                "repeat identity or missing PER")
        best = min(repeats[key], key=lambda x: (float(x["per"]), int(x["edits"]),
                   abs(int(x["hyp_phonemes"]) - int(x["reference_phonemes"])), int(x["repeat_index"])))
        e, n, h = [int(best[k]) for k in ("edits", "reference_phonemes", "hyp_phonemes")]
        require(n > 0 and abs(e/n - float(c["per"])) < 1e-12 and int(c["asr_edits"]) == e and
                int(c["asr_ref_phonemes"]) == n and int(c["asr_hyp_phonemes"]) == h and
                c["asr_best_repeat"] == best["repeat_index"], "candidate PER mismatch")
        require(q["language"] in ("zh", "en") and int(q["feature_frames"]) == (int(q["input_samples"])+159)//160,
                "language or length")
        values = [float(c[m]) for m in METRICS[1:4]]
        require(all(math.isfinite(x) for x in values), "missing quality metric")
        all_rows.append(dict(key=key, p=p, i=i, lang=q["language"], rank=(e/n, e, abs(h-n), i),
                             selected=c["selected"] == "True", data=[e, n, *values, weighted(q), 1]))
    for p in range(192):
        pair = [r for r in all_rows if r["p"] == p]
        require(len(pair) == 2 and pair[0]["lang"] == pair[1]["lang"], "incomplete prompt pair")
        require([r["key"] for r in pair if r["selected"]] == [min(pair, key=lambda x: x["rank"])["key"]],
                "selection drift")
    return all_rows


def estimate(rows, name):
    """Language-stratified paired bootstrap. Reinitialize the RNG separately for each population."""
    rng = np.random.default_rng(74074)
    blocks = defaultdict(dict)
    for r in rows:
        per_lang = blocks[r["lang"]]
        per_lang.setdefault(r["p"], np.zeros(7))
        per_lang[r["p"]] += r["data"]
    totals = np.zeros((20000, 7))
    sums = np.zeros(7)
    for prompts in blocks.values():
        x = np.stack([prompts[p] for p in sorted(prompts)])
        sums += x.sum(0)
        draws = rng.integers(len(x), size=(20000, len(x)))
        for j in range(7):
            totals[:, j] += x[:, j][draws].sum(1)
    def reduce(x):
        return np.column_stack((100*x[:, 0]/x[:, 1], x[:, 2:6]/x[:, 6:7]))
    points = reduce(sums[None, :])[0]
    lo, hi = np.percentile(reduce(totals), [2.5, 97.5], axis=0)
    return [dict(population=name, metric=m, candidates=len(rows), point=points[i],
                 ci95_low=lo[i], ci95_high=hi[i]) for i, m in enumerate(METRICS)]


def side_checks(source, candidates, qrows):
    """Audit the non-pooled comparison separately from the five measured scores."""
    pairs = unique(read(source/"Q3O_CROSS_DEVICE_COMPARISON.csv"), 223)
    for k, row in pairs.items():
        require(row["flac_sha256"] == candidates[k]["audio_sha256"] and row["h_ref_slot_id"] == k
                and row["seed"] == candidates[k]["seed"] and float(row["q3o_8060s"]) == float(qrows[k]["q3o"]),
                "historical pairing")
    delta = np.array([float(r["q3o_8060s"]) - float(r["q3o_w7900d"]) for r in pairs.values()])
    sampled = np.random.default_rng(74074).choice(delta, size=(20000, len(delta)), replace=True)
    ci = np.percentile(sampled.mean(axis=1), [2.5, 97.5])
    require(np.sum(delta == 0) == 177 and ci[0] < 0 < ci[1], "historical comparison")
    steps = json.loads((source/"Q3O_THINKER_GPU_VS_CPU.json").read_text())["steps_detail"]
    require(len(steps) == 7 and all(r["gpu_argmax"] == r["cpu_argmax"] for r in steps), "thinker check")
    ordered = sum(s["gpu_top5"] == s["cpu_top5"] for s in steps)
    same_set = sum(sorted(s["gpu_top5"]) == sorted(s["cpu_top5"]) for s in steps)
    require((ordered, same_set) == (6, 7), "thinker ranks")
    return dict(paired_audio=len(pairs), equal_scores=int(np.sum(delta==0)), mean_absolute_change=float(np.abs(delta).mean()),
                mean_delta=float(delta.mean()), paired_ci95=ci.tolist(), thinker_steps=len(steps),
                same_argmax=7, ordered_top5=ordered, unordered_top5=same_set,
                min_cosine=min(s["cosine"] for s in steps))


def check(source, build):
    pins = json.loads((HERE/"sources.json").read_text())
    require(all(sha(RX/f) == h for f, h in pins["rx_files"].items()), "RX source checksum")
    candidates = unique(read(RX/"candidates_384.csv"), 384)
    generation = unique(read(RX/"generation_384.csv"), 384)
    repeats = defaultdict(list)
    for r in read(RX/"asr_repeats_1536.csv"):
        repeats[r["slot_id"]].append(r)
    if source:
        require(all(sha(source/f) == pins["r3_files"][f] for f in SOURCE), "unexpected R3 input")
        data = project(source, candidates, repeats)
        if build:
            (NUM/"q3o_384.csv").write_bytes(data)
        require(data == (NUM/"q3o_384.csv").read_bytes(), "R3 projection drift")
    qrows = unique(read(NUM/"q3o_384.csv"), 384)
    require(all(sha(NUM/f) == h for f,h in pins["derived_files"].items() if f != "five_metrics_ci.csv"), "numeric input checksum")
    auxiliary = side_checks(source, candidates, qrows) if source else None
    rows = score_rows(candidates, generation, repeats, qrows)
    selected = [r for r in rows if r["selected"]]
    groups = {"all_384": rows, "selected_192": selected}
    for lang, count in (("zh", 188), ("en", 196)):
        groups[f"{lang}_all_{count}"] = [r for r in rows if r["lang"] == lang]
        groups[f"{lang}_selected"] = [r for r in selected if r["lang"] == lang]
    for i in (0, 1):
        groups[f"candidate_{i}_all"] = [r for r in rows if r["i"] == i]
    require([len(v) for v in groups.values()] == [384, 192, 188, 94, 196, 98, 192, 192], "population counts")
    computed = [r for name, pop in groups.items() for r in estimate(pop, name)]
    dest = NUM/"five_metrics_ci.csv"
    if build:
        dest.write_bytes(csv_bytes(computed))
    require(sha(dest) == pins["derived_files"][dest.name], "CI table checksum")
    for f in [dest] + ([source/SOURCE[2]] if source else []):
        expected = read(f)
        lookup = {(r["population"], r["metric"]): r for r in expected}
        require(len(lookup) == len(expected) == len(computed) == 40, "missing CI row")
        for r in computed:
            ref = lookup[(r["population"], r["metric"])]
            require(all(abs(r[k]-float(ref[k])) < 1e-12 for k in ("point", "ci95_low", "ci95_high")),
                    f"bootstrap mismatch {r['population']} {r['metric']}")
    active = [r for r in qrows.values() if int(r["key_weight"])]
    require(len(active)==20 and all(int(r["key_weight"])==5 for r in active), "key weights")
    total_audio = sum(int(r["audio_frames"])/int(r["sample_rate"]) for r in generation.values())
    wall = sum(float(r["client_wall_s"]) for r in generation.values())
    require(abs(wall/total_audio - 0.938151952953704) < 1e-12, "weighted RTF")
    print(json.dumps({"status":"PASS", "supplemental_source_checks":auxiliary, "full_source_binding":bool(source), "candidates":len(rows),
                      "selected":len(selected), "all_cells":len(rows)*5, "selected_cells":len(selected)*5,
                      "bootstrap_rows":len(computed), "weighted_offline_rtf":wall/total_audio,
                      "q3o_key_applicable":len(active), "key_mean":sum(float(r["key"]) for r in active)/len(active),
                      "all":{r["metric"]:r["point"] for r in computed[:5]},
                      "winners":{r["metric"]:r["point"] for r in computed[5:10]}}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r3", type=Path, help="directory containing the pinned Windows R3 evidence")
    p.add_argument("--build", action="store_true", help="regenerate the two public numeric tables")
    args = p.parse_args()
    require(not args.build or args.r3, "--build requires --r3")
    check(args.r3, args.build)
