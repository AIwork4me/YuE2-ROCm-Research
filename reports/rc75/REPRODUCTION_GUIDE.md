# RC7.5 — Reproduction Guide

All paths are on the persistent `/workspace` NFS unless marked scratch.

## 1. Asset rescue / re-encode

```bash
python3 scripts/rc75_rescue_armb.py            # 384 WAV -> FLAC, PCM-verified receipts
sha256sum /workspace/rc75/recovery/historical_archives/armA_state_20261116T1145Z.tar.gz
# expected 45e7c0f9a443cdbd4e822536214155c9c3905da611e55a04c15cf98fe4c32da7
sha256sum /workspace/rc74y_evidence/dataset/evaluation_wsb_metrics.tar.gz
# expected bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd
```

## 2. ASR batch / empty RCA

```bash
cd /data/yue2/evaluators/wsb_eval_rocm
LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib \
  .venvs/metrics/bin/python <repo>/scripts/rc75_asr_batch_repro.py \
  --batch 1 --one-by-one --songs <dirs> --out /workspace/rc75_scratch/b1.json
# repeat with --batch 8
```

## 3. Native ROCm vLLM ASR

```bash
# build (CPU, ~40 min; logs in /data/yue2/logs/rc75_vllm_build3.log)
/data/yue2/src/vllm-0.19.1  # tag v0.19.1
TRITON_KERNELS_SRC_DIR=/data/yue2/src/triton-3.6.0/python/triton_kernels/triton_kernels \
VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1100 \
  /data/yue2/environments/per-asr-vllm/bin/python -m pip install -e . --no-build-isolation

# run on official prepared audio
export LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib:/opt/rocm/lib
export PYTHONPATH=/data/yue2/environments/per-asr-vllm/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi
python scripts/rc5_asr_vllm_native.py --asr-root /data/yue2/eval_downloads/asr \
  --manifest /workspace/rc75/evaluation/per_vllm/prepared/audio_manifest.jsonl \
  --out /workspace/rc75/evaluation/per_vllm/transcripts_vllm.jsonl --repeats 4 --batch-songs 2

# official phoneme scorer
cd /data/yue2/evaluators/wsb_eval_rocm
LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib \
  .venvs/metrics/bin/python <repo>/scripts/rc5_score_transcripts.py \
  --evaluator-root /data/yue2/evaluators/wsb_eval_rocm \
  --manifest /workspace/rc75/evaluation/per_vllm/prepared/audio_manifest.jsonl \
  --transcripts /workspace/rc75/evaluation/per_vllm/transcripts_vllm.jsonl \
  --out /workspace/rc75/evaluation/per_vllm/per_rows_vllm.jsonl
```

## 4. Five-metric qualification

```bash
cd /data/yue2/evaluators/wsb_eval_rocm
export LD_LIBRARY_PATH=/data/yue2/eval_downloads/python-3.12.11/lib:/data/yue2/eval_downloads/python-3.10.18/lib
export WSB_ROCM_TORCH_OVERRIDE=1 FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
.venvs/metrics/bin/python wsb_eval.py score --mode shard \
  --input /workspace/rc75/evaluation/qualification/corpus64_inputs.jsonl \
  --output /workspace/rc75/evaluation/qualification/scores_corpus64_mulan_amc \
  --metrics mulan,allmusiccaps --eval-python .venvs/eval/bin/python --per-python .venvs/metrics/bin/python
```

Q3O single-song command is in `campaign/rc75/EXPERIMENT_REGISTRY.jsonl`; it uses
`Q3O_PLACEMENT_MODE=hybrid` and `/data/yue2/evaluators/q3o_launcher.sh`.

## 5. Evaluator freeze

`reports/rc75/RC75_EVALUATOR_FROZEN.json` binds bundle, dataset, models,
patches, locks, backend and selection. Any PER backend change requires a full
PER re-run and a new selected set.
