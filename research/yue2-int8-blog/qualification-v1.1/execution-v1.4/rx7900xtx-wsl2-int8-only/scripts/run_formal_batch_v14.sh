#!/usr/bin/env bash
# Run one formal v1.4 WSB batch through the frozen B-only runner + Windows GPU sampler.
set -euo pipefail
TAG="${1:?tag required}"
SLOTFILE="${2:?slot list json required}"
MAXSLOTS="${3:-2}"
PORT="${PORT:-30085}"
source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh >/dev/null
D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
source "$D/env_v14.sh" >/dev/null
STATE="$YUE2_QUAL_STATE/wsb"
mkdir -p "$STATE" /home/rocm/yue2-int8-blog-1.4/ops/probes /home/rocm/yue2-int8-blog-1.4/ops_logs
LOG=/home/rocm/yue2-int8-blog-1.4/ops/probes/formal_${TAG}.log
WSWIN="C:\\Users\\Rocm\\Desktop\\YuE2\\ops_logs\\formal_${TAG}_gpu.jsonl"
WSLWIN=/mnt/c/Users/Rocm/Desktop/YuE2/ops_logs/formal_${TAG}_gpu.jsonl
rm -f "$WSLWIN"
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
"$PS" -NoProfile -ExecutionPolicy Bypass -File 'C:\Users\Rocm\Desktop\YuE2\gpu_mem_sampler.ps1' -Out "$WSWIN" -IntervalMs 1000 >/dev/null 2>&1 &
SPID=$!
cleanup() { kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
echo "SAMPLER pid=$SPID out=$WSWIN" > "$LOG"
python3 "$D/scripts/run_wsb_full.py" --state-root "$STATE" --port "$PORT" \
  --only-block 1 --slot-list-file "$SLOTFILE" --max-slots "$MAXSLOTS" --timeout 3600 \
  >>"$LOG" 2>&1
echo "FORMAL_RC=$?" >> "$LOG"
