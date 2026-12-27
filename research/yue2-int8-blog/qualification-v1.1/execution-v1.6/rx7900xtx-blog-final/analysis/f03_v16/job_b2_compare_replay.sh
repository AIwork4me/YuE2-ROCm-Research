#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
F=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final
python3 $F/analysis/f03_v16/b2_compare_replay.py --ref $F/analysis/f04/forced_replay/R --cand $F/analysis/f03_v16/forced_replay/B2_audit --out-json $F/analysis/f03_v16/B2_REPLAY_VS_REXACT.json --out-csv $F/analysis/f03_v16/B2_REPLAY_VS_REXACT.csv --label R_exact_vs_B2
