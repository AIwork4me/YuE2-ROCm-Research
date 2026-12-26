#!/usr/bin/env bash
# v15 GPU lock wrapper.  Usage: v15_gpu_run.sh <job-name> <cmd> [args...]
# Acquires an exclusive flock for the whole command, records acquire/release.
set -uo pipefail
name="${1:-job}"; shift
STATE=/home/rocm/yue2-int8-blog-1.4/state-v15
mkdir -p "$STATE"
LOCK="$STATE/gpu.lock"
J="$STATE/gpu_jobs.jsonl"
exec 9>"$LOCK"
if ! flock -w 7200 9; then echo "v15_gpu_run: GPU lock timeout" >&2; exit 75; fi
printf '{"event":"acquire","name":"%s","ts":"%s","pid":%d}\n' "$name" "$(date -u +%FT%TZ)" "$$" >> "$J"
set +e
"$@"
rc=$?
printf '{"event":"release","name":"%s","ts":"%s","rc":%d}\n' "$name" "$(date -u +%FT%TZ)" "$rc" >> "$J"
exit $rc
