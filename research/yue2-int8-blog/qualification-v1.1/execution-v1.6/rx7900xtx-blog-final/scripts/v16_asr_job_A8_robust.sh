#!/usr/bin/env bash
set -uo pipefail
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
exec /usr/bin/python3 "$F/scripts/v16_asr_orchestrate.py" --manifest "$F/analysis/f05_v16/manifests/A8_robust_exploratory.json"
