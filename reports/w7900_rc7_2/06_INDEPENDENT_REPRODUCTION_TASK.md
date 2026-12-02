# RC7.2 — Independent Reproduction Task (NOT YET RUN)

Target: a second host (Radeon W7900-class, fresh OS) operated by a
different person, following ONLY the public README of this repository.

Checklist (all receipts to be collected under a new run id):
1. `git clone` + `python3 scripts/reference_cli.py doctor`
2. `python3 scripts/reference_cli.py install --profile performance-rc7`
   (twice — idempotency)
3. `python3 scripts/rc71_jit_verify.py` (gfx1100 code-object + numerics)
4. `python3 scripts/rc71_fresh_clone_generation_test.py` (first song)
5. `python3 scripts/rc72_cancel_resume_drill.py` (interrupt/resume)
6. `python3 scripts/rc71_eval_orchestrate.py --stage all` on a 5x2 pilot
7. `python3 scripts/rc72_independent_audit.py ...` (v2 audit of the pilot)
8. Report friction deltas vs 06_DEVELOPER_FRICTION_LOG.md

Status: MODE_3_INDEPENDENT_HOST_NOT_RUN; MODE_4_INDEPENDENT_HUMAN_NOT_RUN.
