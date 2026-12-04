# EVAL-01 — Metrics-venv "drift" root-cause analysis (RC7.4-X)

Status: **CLOSED at source level with physical controls.**

## The reported failure (RC7.4 G03, 2026-12-03)

`reports/rc74/G03_MULAN_BLOCKED.log`: the frozen MuLan/AllMusicCaps workers
exited 1 with

```
ValueError: Frozen dependency check failed: torch: expected 2.9.1, found 2.10.0+rocm7.14.1;
torchaudio: expected 2.9.1, found 2.10.0+rocm7.14.1; torchvision: expected 0.24.1, found
0.25.0+rocm7.14.1; triton: expected 3.5.1, found 3.6.0+rocm7.14.1
```

RC7.4 reported this as "metrics venv drifted from the frozen pin
(torch 2.9.1)" and left MuLan/AMC BLOCKED as an evaluator-requalification
action item.

## Facts established tonight (each with a captured control)

1. **The venv did NOT mutate between the historical receipts and RC7.4.**
   The bundle `/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics`
   (release 2026.09.09.2) was placed 2026-11-30 03:57Z; its `.venvs/metrics`
   was created 2026-11-30 18:15Z (uv 0.8.22, bundled CPython 3.12.11) and
   the ROCm torch quartet (torch/torchaudio 2.10.0+rocm7.14.1,
   torchvision 0.25.0+rocm7.14.1, triton 3.6.0+rocm7.14.1) was installed
   20:13Z the same day — BEFORE any RC7.3-C.1/RC7.1-full-eval scoring.
   The historical MuLan/AMC receipts that RC7.3-C.1 inherited
   (`/data/yue2/rc71/eval_full/mulan.environment.json`,
   `allmusiccaps.environment.json`, scored 2026-12-02 04:47–07:31Z) were
   produced by exactly this venv with
   `rocm_torch_override: ["torch","torchaudio","torchvision","triton"]`
   recorded in the receipts and `passed: true`.

2. **The sanctioned override mechanism is part of the FROZEN bundle code,
   not a local patch.** `wsb_eval.py` sha256
   `729fd5974e7c9838ac17e9c42d140e809588af75faa9dbe1d48fe3bb207fbddf`
   matches `release.json`'s pinned hash, and its `verify_environment()`
   documents the ROCm portability contract: the frozen lock pins
   CUDA-only torch wheels (AMD publishes no ROCm build of 2.9.1), so on AMD
   GPUs the evaluator runs the ROCm quartet with the explicit
   `WSB_ROCM_TORCH_OVERRIDE=1` acknowledgement; every other package must
   still match the lock exactly; Python 3.12.11 remains mandatory; the
   receipt records the actual versions and the override flag.

3. **The repo already documents the correct invocation.**
   `scripts/run_official_eval.sh` (PR #32 lineage) exports
   `WSB_ROCM_TORCH_OVERRIDE=1` before every official scoring command.

4. **The proximate cause of the RC7.4 BLOCKED was a session knowledge
   gap**: the G03 scoring session invoked the frozen worker WITHOUT the
   override variable, so the fail-closed gate refused — the gate working
   exactly as designed, on a false-positive premise ("drift") that was
   actually a stable, receipted environment.

## Physical controls (executed tonight, 2026-12-04)

- **Negative control** (reproduces RC7.4 G03 exactly):
  `.venvs/metrics/bin/python wsb_eval.py _worker --metric mulan ...`
  → `Frozen dependency check failed: torch: expected 2.9.1, found
  2.10.0+rocm7.14.1; ...` — reproduced verbatim (see
  `eval04_level1/controls/negative_no_override.txt`).
- **Positive control** (sanctioned path):
  `WSB_ROCM_TORCH_OVERRIDE=1` → the gate passes, writes a receipt with
  `rocm_torch_override` recorded, and the worker proceeds to job parsing.
- **Environment identity match vs historical receipts**: the packages
  recorded by tonight's `mulan.environment.json` receipt equal the
  historical 2026-12-02 receipt package-for-package (including the ROCm
  quartet versions). See `EVALUATOR_DEPENDENCY_LOCK.json`.

## Classification

- EVAL_DRIFT_ROOT_CAUSE: **CONFIRMED_NOT_A_DRIFT** — the RC7.4 "environment
  drift" was a **missing sanctioned environment variable**
  (`WSB_ROCM_TORCH_OVERRIDE=1`) in that session, interacting with a
  fail-closed dependency gate. The venv itself has been identity-stable
  since 2026-11-30 and is the SAME environment identity that produced the
  historical MuLan 0.5070123 / AMC 0.4075667 receipts.
- Secondary (provisioning, CONFIRMED by timestamps, install command itself
  not logged): the ROCm quartet substitution happened at venv creation
  (2026-11-30 18:15–20:13Z) because the frozen lock's torch 2.9.1 has no
  ROCm build; the bundle's own code path (and its comment) documents this
  as the AMD-host provisioning decision.
- The gate remains a **true positive detector** for any OTHER package
  divergence: only the torch-family quartet is overridable; everything else
  must match the frozen lock byte-for-byte (verified tonight: all other
  packages match).

## Consequences

- EVAL-02 does not require restoring a "metrics-frozen-restored" clone:
  the immutable environment is the current venv + the frozen override
  contract. Its identity is now locked in
  `EVALUATOR_DEPENDENCY_LOCK.json` (python, package versions, wheel RECORD
  hashes, code-file hashes, model asset hashes) with mutation detection.
- EVAL-04 (Level-1 closure) proceeded directly with this environment and
  reproduced the official flow end-to-end for SongBench/MuLan/AMC.
- EVAL-06 (drift prevention) hardens the human/process gap: a gate script
  that fails loud when the override is missing and an environment identity
  check that pins the full venv identity.
