set -euo pipefail
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh
export PYTHONPATH=/home/rocm/yue2-int8-blog-1.4/src/sglang/python:/home/rocm/yue2-int8-blog-1.4/src/flash-float
PY=/home/rocm/yue2-int8-blog-1.4/runtime-rocm101/venv/bin/python3
OUT=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/analysis/f02/raw/hook_fail_loud_tests.jsonl
rm -f $OUT
for m in badpath missingsite badidentity happy disabled; do $PY /mnt/c/Users/Rocm/Desktop/YuE2/v15ops/f02_hook_fail_loud_test.py $m >> $OUT; done
cat $OUT