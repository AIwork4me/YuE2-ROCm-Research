#!/usr/bin/env bash
# rc71_link_rocm_libs.sh — RC7.1 M1: publish RC7's manual GEMV-JIT link fix.
#
# ROOT CAUSE (found live by the M1.4 fresh-clone generation test): the server
# GEMV JIT build links `-lamdhip64` against <venv>/lib (torch's hiphome
# derives the venv-local ROCm userspace). The amd-torch-device wheels put the
# library in <venv>/lib/python3.12/site-packages/_rocm_sdk_core/lib/ WITHOUT
# the unversioned `libamdhip64.so` linker name at <venv>/lib. RC7 fixed this
# by hand (an undocumented symlink, RC7 RCA #4); a fresh clone therefore
# failed at server boot with `ld: cannot find -lamdhip64`. This script makes
# the fix explicit and idempotent.
set -euo pipefail

VENV="${1:?usage: rc71_link_rocm_libs.sh <venv>}"
LIBDIR="$VENV/lib"
SDK="$VENV/lib/python3.12/site-packages/_rocm_sdk_core/lib"
mkdir -p "$LIBDIR"
if [ ! -d "$SDK" ]; then
  echo "FATAL: $SDK missing (torch ROCm userspace not installed)" >&2
  exit 1
fi
link_one() {
  local src="$1" dst="$LIBDIR/$2"
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    echo "  ok (exists): $dst"
    return 0
  fi
  ln -s "$src" "$dst"
  echo "  linked: $dst -> $src"
}
found=0
for cand in "$SDK"/libamdhip64.so.* "$SDK"/libamdhip64.so; do
  [ -e "$cand" ] || continue
  link_one "$cand" "libamdhip64.so"
  found=1
  break
done
[ "$found" = 1 ] || { echo "FATAL: no libamdhip64 in $SDK" >&2; exit 1; }
# any other libs the JIT link line expects from <venv>/lib
for name in libhipblas.so librocblas.so librocm_smi64.so; do
  for cand in "$SDK"/$name.*; do
    [ -e "$cand" ] || continue
    link_one "$cand" "$name"
    break
  done
done
echo "ROCm venv link fix complete: $VENV"
