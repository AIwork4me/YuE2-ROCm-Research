#!/usr/bin/env python3
"""RC7.1 M6 — Pre-registered quality-pilot prompt selection (20 prompts).

Deterministic, frozen BEFORE any pilot generation (this script's output is
committed with its sha256). Selection rule:

  1. 10 zh + 10 en from the frozen evaluation targets;
  2. INCLUDE the 5 historically-hard candidates (RC5.1 RCA: empty-transcript
     / repetition-loop ASR candidates + RC6 determinism non-identical):
     prompt indexes 77, 86, 120, 164, 171 (covers historical high PER);
  3. INCLUDE the longest-lyrics prompt per language (22 zh, 101 en);
  4. FILL the remainder by even index stride within each language, sorted;
  5. record dataset_genre for coverage disclosure.

Pilot identity: 20 prompts x 2 candidates (official seeds) x 2 arms
(A0 reference / B3 performance) = 80 fresh candidates; NEVER counted into
the formal M7 campaign results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROWS = Path("/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics/"
            "data/evaluation_targets.jsonl")


def main() -> None:
    rows = [json.loads(l) for l in ROWS.read_text().splitlines() if l.strip()]
    assert len(rows) == 192
    hard = [77, 86, 120, 164, 171]
    longest = {22, 101}
    sel = set(hard) | longest
    out = {"schema": "rc71/quality_pilot_selection/1",
           "rule": ("5 historical hard PER/determinism prompts (77,86,120,164,171) "
                    "+ longest lyrics per lang (22 zh, 101 en) + even-stride fill to "
                    "10 zh + 10 en"),
           "hard_ids": hard, "longest_lyrics_ids": sorted(longest)}
    for lang, want in (("zh", 10), ("en", 10)):
        pool = [r["prompt_index"] for r in rows if r["lang"] == lang]
        chosen = [i for i in pool if i in sel]
        rest = [i for i in pool if i not in sel]
        stride = max(1, len(rest) // max(1, want - len(chosen)))
        k = want - len(chosen)
        if k > 0:
            chosen += rest[::stride][:k]
        chosen = sorted(chosen)[:want]
        assert len(chosen) == want, (lang, len(chosen))
        out[lang] = chosen
        sel |= set(chosen)
    prompts = []
    for lang in ("zh", "en"):
        for i in out[lang]:
            r = rows[i]
            prompts.append({"prompt_index": i, "lang": r["lang"],
                            "dataset_genre": r["dataset_genre"],
                            "lyrics_chars": len(r["lyrics"]),
                            "title": r.get("title", "")})
    out["prompts"] = prompts
    text = json.dumps(out, indent=1, ensure_ascii=False)
    dst = Path(__file__).resolve().parent.parent / "examples/rc71_pilot/quality_pilot_20.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text + "\n")
    sha = hashlib.sha256((text + "\n").encode()).hexdigest()
    (dst.with_suffix(".sha256")).write_text(sha + "\n")
    print(json.dumps({"out": str(dst), "sha256": sha,
                      "zh": out["zh"], "en": out["en"]}, indent=1))


if __name__ == "__main__":
    main()
