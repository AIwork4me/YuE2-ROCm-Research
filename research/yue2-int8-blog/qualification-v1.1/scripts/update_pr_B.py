#!/usr/bin/env python3
"""Update PR #55 top block to B-only results while preserving historical text.

The block is bounded by HTML markers so repeated publishes replace only the
top B-only status and never duplicate the historical two-arm material below.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
D = Q / D_REL
sys.path.insert(0, str(Q / "scripts"))
import remote_readback as rr  # noqa: E402

REPO_NAME = "AIwork4me/YuE2-ROCm-Research"
PR_NUMBER = 55
START = "<!-- B-ONLY-TOP-START -->"
END = "<!-- B-ONLY-TOP-END -->"
D_REL = f"research/yue2-int8-blog/qualification-v1.1/{D_REL}"


def api(method: str, path: str, payload=None, timeout: int = 120) -> dict:
    token = rr._read_token()
    headers = {"Accept": "application/vnd.github+json",
               "User-Agent": "yue2-b-only-pr-updater",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    req = urllib.request.Request(f"https://api.github.com/{path.lstrip('/')}",
                                 data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None)
    ap.add_argument("--title", default="[DRAFT] YuE2 INT8 1.3 — ROCm 10.1.0 Restored B-only (W7900D)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    status = json.loads((D / "STATUS.json").read_text())
    summary = json.loads((D / "SUMMARY_B.json").read_text())
    rv_path = D / "REMOTE_VERIFICATION_B.json"
    rv = json.loads(rv_path.read_text()) if rv_path.is_file() else {}
    commit = args.commit or rv.get("data_commit") or rr.remote_branch_sha()
    cov = status["coverage"]
    gates = status["gates"]
    ag = summary["aggregates"]
    def pct(x): return "PENDING" if x is None else f"{x:.4f}%"
    def f6(x): return "PENDING" if x is None else f"{x:.6f}"
    link = lambda name: f"https://github.com/{REPO_NAME}/blob/{commit}/{D_REL}/{name}"
    sel = ag["selected_192"]; allx = ag["all_384"]
    block = f"""{START}
## ACTIVE B-ONLY CAMPAIGN — YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate (`execution-v1.3/rocm101-int8-only`)

**Scope:** only arm **B** = YuE2-3B base + published INT8 H128 delta (`039ec60a`) + fused HIP activation quantization (`quantize_act_h128`). **New A/R/mechanism jobs: 0.** Historical two-arm material below is retained only for traceability and is not counted in B-only denominators, ETA or verdict.

**Pinned top links:** [Scope]({link('SCOPE.md')}) · [Live progress]({link('LIVE_PROGRESS.md')}) · [Status]({link('STATUS.json')}) · [Scoreboard]({link('SCOREBOARD.md')}) · [Candidate CSV]({link('candidate_scores_B.csv')}) · [Selected CSV]({link('selected_192_B.csv')}) · [Acceleration audit]({link('ACCELERATION_AUDIT.md')}) · [Blog claims]({link('BLOG_CLAIMS.md')}) · [Evidence index]({link('EVIDENCE_INDEX.md')})

### B-only coverage (missing = PENDING, never 0)

| Field | Coverage / planned |
|---|---:|
| Formal B generation (local valid / public unique) | {cov.get('generation_local_valid_B')}/384 · public {cov.get('generation_public_unique_B')}/384 |
| ASR real repeats (B) | {cov.get('asr_repeats_B')}/1536 · backends `{cov.get('asr_by_backend')}` |
| Candidate metric values | {cov.get('candidate_metric_values_B')}/1920 |
| Selected B rows / five-metric complete | {cov.get('selected_B_rows')}/192 · complete-five {cov.get('selected_complete_five_B')}/192 |
| Selected metric values | {cov.get('selected_metric_values_B')}/960 |
| New A jobs | **0** |

### Provisional B-only scores (missing = PENDING)

| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Selected 192 complete rows | {sel['n']} | {pct(sel.get('PER_micro_pct'))} | {f6(sel.get('SongBench_mean'))} | {f6(sel.get('MuQ-MuLan_mean'))} | {f6(sel.get('AllMusicCaps_mean'))} | {f6(sel.get('Q3O_mean'))} |
| All 384 candidates | {allx['n']} | {pct(allx.get('PER_micro_pct'))} | {f6(allx.get('SongBench_mean'))} | {f6(allx.get('MuQ-MuLan_mean'))} | {f6(allx.get('AllMusicCaps_mean'))} | {f6(allx.get('Q3O_mean'))} |

**Gates:** `{json.dumps(gates, sort_keys=True)}`

**Explicit non-claims:** B full scoring is not complete; native vLLM PER is not qualified (`transformers-rocm-fallback` disclosed); numerical lossless thresholds fail/are separately rechecked; old BF16 B4-Safe rows=1/fused projections are not active in INT8 B; no A/B speedup or non-inferiority claim; Blog claims remain blocked until their bound gates pass.

**Public-only B acceptance:** `python3 scripts/validate_public_B.py --root research/yue2-int8-blog/qualification-v1.1/execution-v1.2/int8-only --mode PARTIAL|FINAL` · **Independent recompute:** `python3 analysis/recompute_public_B.py --root <same-dir> --mode PARTIAL|FINAL`.

{END}"""
    pr = api("GET", f"repos/{REPO_NAME}/pulls/{PR_NUMBER}")
    old = pr.get("body") or ""
    if END in old:
        rest = old.split(END, 1)[1].lstrip()
    else:
        rest = old
    rest = ("\n\n---\n\n## Historical Q material (two-arm; retained, not B-only denominators)\n\n" + rest) if rest.strip() else ""
    new_body = block + rest
    if args.dry_run:
        print(new_body[:4000])
        return 0
    out = api("PATCH", f"repos/{REPO_NAME}/pulls/{PR_NUMBER}",
              {"title": args.title, "body": new_body})
    print(json.dumps({"updated": True, "title": out.get("title"),
                      "commit_links": commit, "body_bytes": len(new_body)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
