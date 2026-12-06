#!/usr/bin/env bash
# RC7.4-Y: build the frozen WildSongBench evaluator with the documented ROCm
# compatibility patch chain, gating every stage by SHA-256.
#
#   pristine  wsb_eval.py 29310259...
#   0006+0007 wsb_eval.py 6a4a53ed... eval_worker.py 569404c7...
#   0011      eval_worker.py 8482d261...
#   0009      wsb_eval.py 729fd597...
#   0010      wsb_eval.py efb89042...
#
# Usage: rc74y_build_evaluator.sh <pristine_extracted_root> <destination>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:?pristine extracted wsb_metrics root}"
DEST="${2:?destination root}"
TMP=$(mktemp -d /tmp/rc74y-evalbuild.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
sha() { sha256sum "$1" | awk '{print $1}'; }
gate() {
  local got; got=$(sha "$1")
  [ "$got" = "$2" ] || { echo "FATAL: hash gate failed for $1: $got != $2" >&2; exit 2; }
  echo "GATE-OK $3 $got"
}
rm -rf "$DEST"
cp -a "$SRC" "$DEST"
gate "$DEST/wsb_eval.py" 29310259f0ad3663bc2625ab80bf89c70d9206b513bcb2b4de5f47cb53cad9de pristine
gate "$DEST/src/mot_infer/eval_worker.py" 8c6ffe394cfd8a40b4b972a53eb93ebf82569df14f60c04acf6826df1a63e4c4 pristine-worker
sed -E 's@^(---|\+\+\+) .*/(wsb_metrics/)?(wsb_eval\.py|src/[^[:space:]]+).*$@\1 b/\3@' \
  "$REPO/patches/0006-0007-wsb-evaluator-rocm.patch" > "$TMP/0007.patch"
git -C "$DEST" init -q 2>/dev/null || true
git -C "$DEST" apply "$TMP/0007.patch"
gate "$DEST/wsb_eval.py" 6a4a53ed6cdad548d1a727f0993ade349278b5c25704b6942d17d336af84c6e5 0006
gate "$DEST/src/mot_infer/eval_worker.py" 569404c758b883e1d2d99724ea563524e06b2c07f2ecf418b1fa857a8ca79d57 0007
python3 - "$REPO" "$TMP" <<'PY'
import sys
from pathlib import Path
repo, tmp = Path(sys.argv[1]), Path(sys.argv[2])
lines = (repo / "patches/0006-0007-0009-wsb-evaluator-rocm.patch").read_text().splitlines(keepends=True)
idx = next(i for i, line in enumerate(lines) if line.startswith("@@ -381"))
(tmp / "0009.patch").write_text("--- b/wsb_eval.py\n+++ b/wsb_eval.py\n" + "".join(lines[idx:]))
PY
git -C "$DEST" apply "$TMP/0009.patch"
gate "$DEST/wsb_eval.py" 729fd5974e7c9838ac17e9c42d140e809588af75faa9dbe1d48fe3bb207fbddf 0009
git -C "$DEST" apply "$REPO/patches/0010-wsb-torch-eager-backend-allowlist.patch"
gate "$DEST/wsb_eval.py" efb890421c755c6e19fb841426a612dfa954f9b58a29eef2b8ce8ed7ff790015 0010
python3 - "$DEST" <<'PY'
import json, sys, time
from pathlib import Path
dest = Path(sys.argv[1])
rj = dest / "release.json"
d = json.loads(rj.read_text())
d["code_files"]["wsb_eval.py"] = "efb890421c755c6e19fb841426a612dfa954f9b58a29eef2b8ce8ed7ff790015"
d["code_files"]["src/mot_infer/eval_worker.py"] = "8482d2615a359e4aa8ef1f37e8dde1f7ce150cd6971b43871831ac03d4a9cff9"
d["rocm_patch_disclosure"] = {
    "applied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "patches": [
        "0006 torch-family environment exemption under WSB_ROCM_TORCH_OVERRIDE=1",
        "0007 PER ASR transformers backend under the same gate (vLLM branch preserved)",
        "0009 PER-reuse hash gate extension",
        "0010 explicit torch-eager backend allowlist (actual SGLang runtime label)",
        "0011 PER ASR internal batch size 1 on ROCm (batched path caps every pass)",
    ],
    "patched_files": {
        "wsb_eval.py": "efb890421c755c6e19fb841426a612dfa954f9b58a29eef2b8ce8ed7ff790015",
        "src/mot_infer/eval_worker.py": "8482d2615a359e4aa8ef1f37e8dde1f7ce150cd6971b43871831ac03d4a9cff9",
    },
    "pristine_hashes": {
        "wsb_eval.py": "29310259f0ad3663bc2625ab80bf89c70d9206b513bcb2b4de5f47cb53cad9de",
        "src/mot_infer/eval_worker.py": "8c6ffe394cfd8a40b4b972a53eb93ebf82569df14f60c04acf6826df1a63e4c4",
    },
    "claim_scope": "frozen scoring math, weights, selection and aggregation unchanged; only admission control, the PER ASR engine and the runtime backend label differ, all disclosed and hash-covered",
}
rj.write_text(json.dumps(d, indent=2) + "\n")
PY
echo "BUILD-OK $DEST"
