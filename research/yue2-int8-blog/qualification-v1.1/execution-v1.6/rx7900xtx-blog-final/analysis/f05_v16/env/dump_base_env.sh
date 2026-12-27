#!/usr/bin/env bash
set -e
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null 2>&1
source /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/env_v14.sh >/dev/null 2>&1
exec "$YUE2_PYTHON" -c "import json,os,sys; json.dump(dict(os.environ), open(sys.argv[1],'w'))" "$1"
