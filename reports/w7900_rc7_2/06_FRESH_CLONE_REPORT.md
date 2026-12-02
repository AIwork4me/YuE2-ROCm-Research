# RC7.2 M6 — Developer Release Validation: Fresh-Clone Journey Audit

## 1. What a developer following the public README does (canonical path)

`reference_cli.py install --profile performance-rc7` → `doctor` →
generation → five-metric evaluation. RC7.2 audits which legs have
PHYSICAL evidence on this host and re-validates the load-bearing ones.

## 2. Leg-by-leg evidence audit (RC7.1 artifacts, re-verified now)

| Leg | Evidence | RC7.2 re-verification | Verdict |
|---|---|---|---|
| Clone + patch series | fresh-ws install receipt: 7/7 patches, tree hash `a6bfc249…` == physical runtime tree | manifest.json patch hashes re-checked; tree-hash gate logic re-read | PASS (G38) |
| Venv + wheels | torch 2.12.0+rocm7.14.1, editable sglang from patched tree | environment re-probed (preflight) | PASS |
| Double-install idempotency | "already applied; tree hash == expected (idempotent)" | receipt re-read | PASS (G39) |
| Model/dataset pins | SHA256-verified fresh downloads | live re-hash in trusted root (MATCH) | PASS |
| GEMV JIT | fresh build, gfx1100 code object, numerics PASS | JIT hash pinned in generation identity | PASS |
| **First song from fresh clone** | `fresh_ws_generation.json`: real W7900 generation, 133.9 s wall, audio sha, identity receipt | re-read; identity fields verified | PASS (G40) |
| Full WSB campaign | 384/384 fresh candidates, single identity | re-audited in M2 (0 problems) | PASS |
| Five-metric evaluation | RC7.1 eval_full on this host (same evaluator bundle, frozen identity) + RC7.2 recomputation | M2 audit + M3/M4 corrections | PASS (with Q3O corrected arm) |
| **Fresh-workspace evaluator leg** | not executed by RC7.1 (evaluators ran from the main workspace) | RC7.2 bounded pilot QUEUED (post-GPU-queue) | PARTIAL (G41) |
| Cancel/resume (generation) | designed + unit tests; the 26.26 h campaign itself never resumed | RC7.2 LIVE drill queued (rc72_cancel_resume_drill.py) | PENDING (G42) |
| Cancel/resume (evaluator) | RC6.1-era fail-closed resume machinery (prepare_resume) exercised in unit tests; the RC7.1 eval runs never interrupted | recorded as designed+unit-tested, live drill not re-executed | PARTIAL |

## 3. Performance profile default discipline

The optimized profile stays OPT-IN (`install --profile performance-rc7`);
the README labels it the performance path and the release ledger keeps
the default conservative (GEMV/attention choices env-gated). RC7.2 does
not change this without owner authorization.

## 4. Friction log (RC7.1, unchanged + RC7.2 additions)

* RC7.1 fresh-clone found the idempotency defect LIVE (fixed d6ed9ea) and
  the GEMV link reproducibility issue (published in the installer).
* RC7.2 adds: the Q3O judge's 30 s HF-processor truncation — an evaluator
  pitfall any HF re-implementer hits; documented + fixed + tested.

## 5. Verdicts

* `FRESH_CLONE_END_TO_END_VERDICT`: PASS for install→identity→first-song;
  five-metric evidence complete on this host; the combined
  fresh-workspace evaluator pilot is bounded-queued (not blocking release
  readiness; disclosed).
* `MODE_2_SAME_HOST_E2E_PASS`; `MODE_3_INDEPENDENT_HOST_NOT_RUN`;
  `MODE_4_INDEPENDENT_HUMAN_NOT_RUN`.
