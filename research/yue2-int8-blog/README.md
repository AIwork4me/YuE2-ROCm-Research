# YuE2 INT8 H128 — AMD Radeon PRO W7900 (gfx1100) Blog Readiness

Status: **work in progress — formal experiments pre-registered, execution pending.**

This directory contains the reproducible research package for evaluating the
author's YuE2 SGLang AMD optimization branch and the published INT8 H128 delta
checkpoint on an AMD Radeon PRO W7900D (gfx1100) under Linux ROCm.

- Protocol and 62-request pre-registration: `protocol/PREREGISTRATION.json`
- Source pins and patches: `protocol/model_manifest.json`, `patches/`
- Environment lock: `environment/`, `evidence/phase0/environment.json`
- Blog evidence index: `blog/CITATIONS.md` (finalized after formal runs)
- Final Chinese report and verdict: `FINAL_REPORT_ZH.md`, `FINAL_VERDICT.json`

All performance numbers and technical claims intended for the AMD technical blog
are pinned to raw numeric evidence and verification scripts in this directory.
