# EVIDENCE_INDEX — execution-v1.3/rocm101-int8-only

| File | Purpose |
|---|---|
| `PRE_MIGRATION_AUDIT.md` / `PRE_MIGRATION_MANIFEST.json` | Phase 0 stop + protected historical assets + platform audit |
| `STORAGE_PLAN.md` / `RECOVERY_CHECKPOINT.json` | storage layout and restart checkpoint |
| `ENVIRONMENT_RESTORATION.md` / `INSTALLATION_GUIDE.md` / `environment_rebuild.md` | ROCm 10.1 restoration, reproducible install, rebuild runbook |
| `install_rocm101.sh` / `activate_rocm101.sh` / `env_v13.sh` | reusable environment scripts (no old system-site paths) |
| `requirements-generator.lock` / `requirements-evaluator.lock` / `wheel_manifest.json` / `pypi_wheel_manifest.json` | pinned dependency + wheel hash manifests |
| `ENVIRONMENT_MANIFEST.json` / `DYNAMIC_LIBRARY_AUDIT.json` / `RUNTIME_FINGERPRINT.json` | versions, library provenance, stable runtime fingerprint |
| `verify_rocm101_runtime.py` / `evidence/ENVIRONMENT_VERIFICATION.json` | automated PASS/FAIL runtime verification |
| `FLASH_ATTENTION_VERIFICATION.md` / `INT8_ISA_VERIFICATION.md` / `NAR_VERIFICATION.md` / `VAE_VERIFICATION.md` | component qualification |
| `HIP_GRAPH_VERIFICATION.md` / `ACCELERATION_AUDIT.md` / `evidence/isa/INT8_ISA_VERIFICATION.json` | acceleration proofs |
| `MISSION.md` / `SCOPE.md` / `campaign_mode.json` / `protocol/` | frozen B-only protocol, 384-slot roster projection |
| `historical-71164b1/` | read-only extract of historical verified commit evidence |
| `RTF_RECOVERY_REPORT.md` / `RTF_RECOVERY_RAW.csv` / `PERFORMANCE_BREAKDOWN.csv` / `PERFORMANCE_SUMMARY.json` | 4-slot historical RTF replay |
| `generation_runs_B.jsonl` / `candidate_scores_B.csv` / `selected_192_B.csv` / `asr_repeats_B.jsonl` / `metric_results_B.jsonl` | formal campaign ledgers/views (living) |
| `STATUS.json` / `SCOREBOARD.md` / `LIVE_PROGRESS.md` / `FAILURE_LEDGER.jsonl` / `RECOVERY_LOG.md` | live status, progress, failures, recovery |
| `scripts/` | campaign helpers (ISA verifier, RTF measurement, audit entrypoint) |
| `patches/` | qualification patches 0001/0002 applied to clean pinned sources |
| `evidence/performance/activation_numerics.json` / `NUMERICAL_QUALIFICATION.md` | fresh restored-runtime INT8 activation numerics and honest numerical status |
| `FINAL_REPORT_ZH.md` / `TECHNICAL_BRIEF_EN.md` / `BLOG_CLAIMS.md` | final reporting (updated after full evaluation) |
| `REMOTE_VERIFICATION.json` (mirrors `REMOTE_VERIFICATION_B.json`) | fixed-SHA GitHub readback + clean recompute receipt |

FINAL verification: `REMOTE_VERIFICATION.json` mirrors `REMOTE_VERIFICATION_B.json` from `verify_remote_B.py --mode FINAL` on clean checkout of data commit `ab8b5fca607dee81ec44c141856606844950c734` (147 files checked, validation + independent recompute PASS, all file hashes match, receipt SHA-256 `46f36734…`).
