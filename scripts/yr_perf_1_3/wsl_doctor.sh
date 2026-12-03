#!/usr/bin/env bash
set -u

uname -srm
cat /etc/os-release /proc/version
for node in /dev/dxg /dev/kfd /dev/dri; do
    if [[ -e "$node" ]]; then ls -ld "$node"; else printf 'Absent: %s\n' "$node"; fi
done
free -h
df -h /
nproc
for tool in rocminfo hipcc amd-smi rocprofv3; do
    command -v "$tool" || printf 'Missing from PATH: %s\n' "$tool"
done
ldconfig -p | grep -E 'libhsa|libamdhip|libdxcore|dxg' || true
if command -v rocminfo >/dev/null; then timeout 30 rocminfo; fi
