#!/usr/bin/env bash
set -euo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
cd "$F"
exec "$PY" "$F/scripts/v16_native_experiments.py" repro_frozen --job-id "${JOB_ID:-f06_v16_repro_frozen}"
