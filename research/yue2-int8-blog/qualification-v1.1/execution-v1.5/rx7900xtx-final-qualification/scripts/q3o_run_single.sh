#!/usr/bin/env bash
set -uo pipefail
E=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification
PY=/home/rocm/yue2-int8-blog-1.4/assets/wsb_eval_rocm/.venvs/metrics/bin/python
LOG=$E/logs/q3o/q3o_single_B_p020_c1.log
exec > >(tee "$LOG") 2>&1
echo "[q3o-single] start $(date -u +%FT%TZ)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
$PY $E/scripts/q3o_single_v15.py --prompt-index 20 --candidate-index 1 --tag single &
pid=$!
maxrss=0
while kill -0 $pid 2>/dev/null; do
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null || echo 0)
  [ -n "$rss" ] || rss=0
  if [ "$rss" -gt "$maxrss" ]; then maxrss=$rss; fi
  if [ "$rss" -gt 18000000 ]; then echo "[q3o-single] WATCHDOG: VmRSS ${rss} kB > 18 GB -> kill"; kill -9 $pid; break; fi
  sleep 2
done
wait $pid; rc=$?
echo "[q3o-single] rc=$rc maxrss_kB=$maxrss end $(date -u +%FT%TZ)"
if [ -f "$E/analysis/q3o/q3o_single_B_p020_c1.json" ]; then
  "$PY" "$E/scripts/q3o_after_probe.py"
fi
