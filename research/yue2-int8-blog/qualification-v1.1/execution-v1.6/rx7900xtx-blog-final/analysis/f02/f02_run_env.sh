#!/usr/bin/env bash
set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export YUE2_QUAL_STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
source /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/env_v14.sh
F02=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/f02
exec "$YUE2_PYTHON" "$F02/f02_graph_runner.py" "$@"