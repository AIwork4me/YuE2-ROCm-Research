#!/bin/bash
# Robust resumable downloader for the Qwen3-Omni snapshot at pinned revision.
# Usage: dl_model.sh <dest_dir> [parallel]
set -u
DEST="${1:?dest}"; PAR="${2:-4}"
REV=26291f793822fb6be9555850f06dfe95f2d7e695
BASE="https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/$REV"
mkdir -p "$DEST"
FILES=".gitattributes README.md chat_template.json config.json generation_config.json merges.txt model.safetensors.index.json preprocessor_config.json tokenizer_config.json vocab.json"
for i in $(seq -w 1 15); do FILES="$FILES model-000${i}-of-00015.safetensors"; done
# the real shard names: model-00001-of-00015 ... (seq -w 1 15 gives 01..15)
LOG="$DEST/../logs/dl_model.log"
dl_one() {
  local f="$1"
  local url="$BASE/$f"
  local tries=0
  while [ $tries -lt 50 ]; do
    # determine remote size
    local rsize
    rsize=$(curl -sIL --max-time 60 "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
    local lsize=0
    [ -f "$DEST/$f" ] && lsize=$(stat -c %s "$DEST/$f")
    if [ -n "$rsize" ] && [ "$lsize" = "$rsize" ] && [ "$rsize" != "0" ]; then
      echo "$(date -u +%FT%TZ) DONE $f $lsize" >> "$LOG"; return 0
    fi
    curl -sL -C - --max-time 7200 --retry 0 -o "$DEST/$f" "$url" >> "$LOG" 2>&1
    lsize=$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)
    if [ -n "$rsize" ] && [ "$lsize" = "$rsize" ]; then
      echo "$(date -u +%FT%TZ) DONE $f $lsize" >> "$LOG"; return 0
    fi
    tries=$((tries+1))
    echo "$(date -u +%FT%TZ) RETRY $f try=$tries have=$lsize want=$rsize" >> "$LOG"
    sleep 3
  done
  echo "$(date -u +%FT%TZ) FAIL $f" >> "$LOG"; return 1
}
export -f dl_one
export DEST BASE LOG
echo "$(date -u +%FT%TZ) START dest=$DEST par=$PAR" >> "$LOG"
# small files first, sequentially
for f in $FILES; do
  case "$f" in *.safetensors) continue;; esac
  dl_one "$f"
done
echo "$(date -u +%FT%TZ) SMALL_DONE" >> "$LOG"
# shards in parallel
for f in $FILES; do
  case "$f" in *.safetensors) echo "$f";; esac
done | xargs -P "$PAR" -I{} bash -c 'dl_one "$@"' _ {}
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$LOG"
