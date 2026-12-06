# RC7.4-Y Reproduction Guide

All commands are real and were executed on the W7900 host. Paths:
scratch `/data/yue2`, persistent `/workspace/rc74y_evidence`.

## 1. Dataset (exact)

```bash
HF_ENDPOINT=https://huggingface.co hf download m-a-p/WildSongBench \
  --repo-type dataset --revision e361b85a8d7365d3079fa9647641a87ce3c8c5b5 \
  --local-dir /data/yue2/datasets/WildSongBench
sha256sum prompts.jsonl benchmark/reproduction_manifest.jsonl evaluation/wsb_metrics.tar.gz
# 1b554a82… / 859e5225… / bd550b36…
```

## 2. Evaluator (R0 + R2)

```bash
tar xzf evaluation/wsb_metrics.tar.gz    # release 2026.09.09.2
scripts/rc74y_build_evaluator.sh <pristine_wsb_metrics> /data/yue2/evaluators/wsb_eval_rocm
# installs Python 3.12.11 + ROCm torch 2.10.0 + frozen pins (manual script:
# /data/yue2/evaluators/install_env_py31211.sh)
# key env: Python 3.10.18 + madmom 0.16.1 (collections.abc patch)
```

Asset placement is hash-checked by `/data/yue2/eval_downloads/place_assets.py`
(175/175 files).

## 3. Fresh 16-candidate pilot

```bash
# S3
python scripts/rc74y_pilot.py --arm S3 --indices 120 101 31 22 \
  --out /data/yue2/runs/rc74y_pilot --port 31000
# S0
python scripts/rc74y_pilot.py --arm S0 --indices 120 101 31 22 \
  --out /data/yue2/runs/rc74y_pilot_S0 --port 31001
```

## 4. Scoring

```bash
scripts/rc74y_run_eval.sh all      # per,songbench,mulan,allmusiccaps (S3 only needed;
                                   # S0 is audio-identical)
# PER batch-1 is mandatory on ROCm (patch 0011)
WSB_ROCM_ASR_BATCH=1 scripts/rc74y_run_eval.sh ... 
# Q3O selected
.venvs/metrics/bin/python wsb_eval.py score --input evaluation_inputs_q3o_selected.jsonl \
  --output scores_q3o_selected --mode shard --metrics q3o \
  --per-python /data/yue2/evaluators/q3o_launcher.sh
```

Then `python scripts/rc74y_finalize_scores.py --out reports/rc74-y/eval`.

## 5. Stability / filesystem

```bash
python scripts/rc74y_worker_fs_qualification.py \
  --root /workspace/rc74y_evidence/qualification/nfs_worker \
  --out /workspace/rc74y_evidence/qualification/WORKER_FILESYSTEM_QUALIFICATION.json
python tests/test_rc74y_worker_lifecycle.py
RC74Y_SOAK_TAG=v3 scripts/rc74y_soak.sh basic
```

## 6. Restore drill

`RESTORE_DRILL_RESULTS.json` is produced by extracting the NFS copy of the
evaluator tarball into a fresh directory and re-checking all 104 code hashes.

## Environment caveat

The source-built Python 3.12.11/3.10.18 are `--enable-shared` without rpath:
export `LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib:/data/yue2/eval_downloads/python-3.10.18/lib`
before invoking the evaluator venvs directly.
