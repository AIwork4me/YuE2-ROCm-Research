#!/usr/bin/env bash
# RC7.4-Y five-metric evaluation runner for the matched pilot.
# S0 and S3 are separate frozen WSB candidate sets (8 each), each scored
# against the same targets. Never merge them into one manifest: that would
# duplicate (prompt_index, candidate_index).
set -euo pipefail
MODE="${1:-all}"          # all | smoke | q3o | q3o_single
BUNDLE=/data/yue2/evaluators/wsb_eval_rocm
S3=/data/yue2/runs/rc74y_pilot
S0=/data/yue2/runs/rc74y_pilot_S0
ALL=/data/yue2/runs/rc74y_pilot_all
export LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib:/data/yue2/eval_downloads/python-3.10.18/lib
export WSB_ROCM_TORCH_OVERRIDE=1
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export WSB_KEY_PYTHON=/data/yue2/evaluators/key_python.sh
export Q3O_PLACEMENT_MODE=hybrid
export Q3O_JOURNAL=$ALL/q3o_journal.jsonl
export HF_HOME=$ALL/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ALL"
cd "$BUNDLE"

/opt/venv/bin/python - "$S3" "$S0" "$ALL" <<'PY'
import json, sys
from pathlib import Path
s3, s0, allroot = map(Path, sys.argv[1:4])
for arm, root in (("s3", s3), ("s0", s0)):
    rows=[]
    for p in sorted((root/'songs').iterdir()):
        if not p.is_dir() or p.name.endswith('partial') or 'quarantine' in p.name:
            continue
        i=int(p.name.split('_')[1]); j=int(p.name.split('_')[2][1:]); s=int(p.name.split('_s')[1])
        rows.append({'prompt_index':i,'candidate_index':j,'seed':s,'path':str(p)})
    rows.sort(key=lambda r:(r['prompt_index'],r['candidate_index']))
    (allroot/f'evaluation_inputs_{arm}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(arm, len(rows))
PY

if [ "$MODE" = q3o_single ]; then
  head -1 "$ALL/evaluation_inputs_s3.jsonl" > "$ALL/evaluation_inputs_single.jsonl"
  exec .venvs/metrics/bin/python wsb_eval.py score \
    --input "$ALL/evaluation_inputs_single.jsonl" --output "$ALL/scores_q3o_single" \
    --mode shard --metrics q3o --per-python /data/yue2/evaluators/q3o_launcher.sh
fi

if [ "$MODE" = q3o ]; then
  for arm in s3 s0; do
    .venvs/metrics/bin/python wsb_eval.py score \
      --input "$ALL/evaluation_inputs_${arm}.jsonl" --output "$ALL/scores_q3o_${arm}" \
      --mode shard --metrics q3o --per-python /data/yue2/evaluators/q3o_launcher.sh
  done
  exit 0
fi

METRICS="per,songbench,mulan,allmusiccaps"
for arm in s3 s0; do
  if [ "$MODE" = smoke ]; then
    head -1 "$ALL/evaluation_inputs_${arm}.jsonl" > "$ALL/evaluation_inputs_${arm}_single.jsonl"
    INPUT="$ALL/evaluation_inputs_${arm}_single.jsonl"; OUT="$ALL/scores_smoke_${arm}"
  else
    INPUT="$ALL/evaluation_inputs_${arm}.jsonl"; OUT="$ALL/scores_${arm}"
  fi
  .venvs/metrics/bin/python wsb_eval.py score \
    --input "$INPUT" --output "$OUT" --mode shard --metrics "$METRICS" \
    --eval-python .venvs/eval/bin/python --per-python .venvs/metrics/bin/python
done
