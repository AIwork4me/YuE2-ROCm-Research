# EVALUATOR_PLAN — frozen WildSongBench scoring and Q3O on WSL2 / RX 7900 XTX 24 GB

**Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`  
**Directory:** `execution-v1.4/rx7900xtx-wsl2-int8-only` (below: `D`)  
**Author:** evaluator-scout (design only; nothing here was executed on a GPU)  
**Date:** 2026-12-25 (UTC)  
**Status:** DRAFT — capacity values are proposals to freeze only after the probes in §3.5.

Aliases used throughout:

```
YUE2_ROOT=/home/rocm/yue2-int8-blog-1.4
Q=$YUE2_ROOT/repo/research/yue2-int8-blog/qualification-v1.1
H=$Q/execution-v1.3/rocm101-int8-only            # read-only history
D=$Q/execution-v1.4/rx7900xtx-wsl2-int8-only    # this campaign
STATE=$YUE2_ROOT/state-v14                      # env_v14: YUE2_QUAL_STATE
WSB_STATE=$STATE/wsb                            # --state-root of run_wsb_full/score_and_collect
EVAL_ROOT=$YUE2_ROOT/assets/wsb_eval_rocm       # env_v14 WSB_EVAL_ROOT (line 18)
ROCM_SITE=$YUE2_ROOT/runtime-rocm101/venv/lib/python3.12/site-packages
```

Machine facts this plan is built on (from the capacity audit, recorded in
`D/design/DRAFT_CAPACITY_POLICY_24GB.json::hardware_limits_observed`, lines 7–16):

| item | value |
|---|---|
| GPU VRAM nominal | 25,769,803,776 B (24 GiB); `preflight_rocm101.py:88-89` observes total == 25,728,102,400 B; idle gate `free >= 22,000,000,000` B (`:174-178`) |
| WSL RAM | 25,198,284,800 B (23.47 GiB); host RAM 34,115,710,976 B |
| swap / commit | 17,179,869,184 B swap; commit_limit 29,779,009,536 B |
| memlock | soft 10,485,760 B (10 MiB), hard 67,108,864 B (64 MiB) — confirmed from shell: `ulimit -l` = `ulimit -Hl` = 65536 KiB |
| max_map_count | 65,530 |
| CPU | 13th Gen Intel i7-13700K, 24 threads visible |
| free disk | ~818 GiB on `/dev/sdd` (`df -h /home/rocm` at 08:16 UTC 2026-12-25) |

Everything below assumes **ROCm 10.1.0 / torch 2.14.0+rocm10.1.0 / HIP 7.16.26385**, gfx1100, no `/dev/kfd`, `/dev/dxg` only (the v1.4 hardware gate).

---

## 0. Decisions in one screen

| # | decision | evidence / why |
|---|---|---|
| D1 | Rebuild the evaluator at `$EVAL_ROOT` from the pristine `wsb_metrics.tar.gz` with `rebuild_evaluator_rocm.sh`; never patch in place. | hash gates are in `D/scripts/rebuild_evaluator_rocm.sh:21-71`; contract `patches/evaluator/EVALUATOR_CONTRACT.md:1-7` |
| D2 | Metrics venv + eval venv = standalone CPython **3.12.11**; key venv = standalone **3.10.18** + madmom 0.16.1; all three under `$EVAL_ROOT/.venvs/<role>`. The only torch-family divergences are recorded under `WSB_ROCM_TORCH_OVERRIDE=1`. | `D/scripts/setup_evaluator_env_rocm.sh:23-35`; `H/ENVIRONMENT_RESTORATION.md:28,43-44`; `execution-v1.2/EVAL_READINESS.json:12-25` |
| D3 | Set `WSB_ROCM_TORCH_OVERRIDE=1` for every scoring process. It is both the torch-family lock exemption (patch 0006) **and** the switch that makes the frozen PER worker use the transformers Qwen3-ASR path instead of the CUDA vLLM 0.14.0 path (patch 0007, `0006-0007-wsb-evaluator-rocm.patch:57-93`). | see §4 P0-5 |
| D4 | Freeze one PER backend before the first ASR: try native ROCm vLLM 0.19.1 only in an isolated, time-boxed env; if it is not fully verified on ROCm 10.1 + gfx1100, use the frozen evaluator's `transformers-rocm-fallback` for **all 384 × 4 = 1,536** repeats and mark `NATIVE_PER=FAIL`. Never mix. | mission §7; `DRAFT_PREREGISTRATION_WSL2.json::evaluation.asr`; `H/FINAL_REPORT_ZH.md:11` |
| D5 | **Do not use stock Q3O hybrid or layered on this host.** Stock hybrid pins 36 × 1.125 GiB = 40.5 GiB of expert buffers with `pin_memory=True` (`q3o_rocm_engine.py:217-221, 555`) against a 64 MiB memlock, and the stock `from_pretrained(device_map=layered)` load would materialise 40.5 GiB in 23.47 GiB RAM. | §3.1–3.2 |
| D6 | Propose **disk-backed hybrid**: same analytic `plan_placement`, `Q3O_PLACEMENT_MODE=hybrid`, explicit `Q3O_RESERVE_GIB=4.0` (freeze after probe), expected **11–13 resident expert layers / 35–37 disk-streamed** at 23–24 GB free VRAM; zero large pinned buffers (optionally ≤48 MiB pinned ring); page-cache-bounded expert streaming straight from the safetensors shards via mmap. New engine variant id, not the H variant. | §3.3 |
| D7 | Score 384 candidates with `--mode shard`; never `--mode standard` before 384 rows exist. Final selection and aggregates come from `collect_scores.py` (selection rule is already implemented there, `collect_scores.py:437-469`). | `docs/BENCHMARK_REPRODUCTION.md:56-61`; H used shard (`EVALUATOR_PATCH_AUDIT.md:113-114`) |
| D8 | **Do not** pass `--merge-existing` in v1.4, do not reuse v1.3 rows, and do not call the H-time `collect_scores.py` default campaign string. See §4 for the exact places that still point at 1.3 and need a patch before any scoring. | |
| D9 | Q3O is the last, optional metric: run generation and the four light metrics first; if Q3O capacity cannot be made to fit, record evidence and leave Q3O PENDING (do not truncate, substitute, zero-fill, or block the rest). | mission §4.2, §7 |

---

## 1. Question 1 — rebuild 2026.09.09.2 and install the isolated evaluator venvs

### 1.1 Items you must have (one-time)

| item | expected value | where |
|---|---|---|
| evaluator bundle | `wsb_metrics.tar.gz`, 505,834,965 B, sha256 `bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd` | `$YUE2_ROOT/assets/WildSongBench/evaluation/wsb_metrics.tar.gz` (pinned WildSongBench @ `e361b85a…`; tree listing confirms size) |
| pristine extraction | `wsb_eval.py` sha `29310259f0ad3663bc2625ab80bf89c70d9206b513bcb2b4de5f47cb53cad9de`; `src/mot_infer/eval_worker.py` sha `8c6ffe394cfd8a40b4b972a53eb93ebf82569df14f60c04acf6826df1a63e4c4` | `$YUE2_ROOT/assets/wsb_metrics_pristine/wsb_metrics` |
| patch dir | `D/patches/evaluator` — 0006-0007, 0009, 0010, 0011 (+ README/contract/RC75 frozen JSON) | unchanged copy of `Q/patches/evaluator` |
| standalone CPython 3.12.11 | `cpython-3.12.11+20250918-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz`, release tag `20250918` (HEAD verified HTTP 200) | github.com/astral-sh/python-build-standalone release 20250918 |
| standalone CPython 3.10.18 | `cpython-3.10.18+20250918-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz`, same release `20250918` (HTTP 200; also in 20250818, use 20250918 for the pin date) | same |
| uv | **shipped in the bundle**: `$EVAL_ROOT/bin/uv` (52,686,688 B; `bin/ffmpeg` also shipped). setup script lines 24,30,34 use it as-is. | verified in extracted bundle 2026-12-25 08:28 UTC |
| ROCm 10.1 torch site-packages | `$ROCM_SITE` directory that contains `torch/`; setup *fails closed* without it (`setup_evaluator_env_rocm.sh:13-16`) | after env-rocm101 teammate finishes |
| evaluator asset lock | 175 files, ~83 GB total; `assets.lock.json` sha `de1b1b9f526027fd685e5d6432c5d28f363e6d21d56f88678f5f78bab3206b8c`; Q3O subset = 70,530,503,800 B / 24 files; ASR repo alone 4.70 GB; remainder ~7.6 GB (SongBench stack, MuQ-MuLan, AllMusicCaps) | `EVAL_READINESS.json:6-11`; `RC75_EVALUATOR_FROZEN.json:10-12`; `q3o_blocker.json:6-9, 32-133` |

Pinned model repos that the 175-file lock covers (from `RC75_EVALUATOR_FROZEN.json:26-33`):

- `Qwen/Qwen3-ASR-1.7B@7278e1e70fe206f11671096ffdd38061171dd6e5` (already in the downloader: `$YUE2_ROOT/assets/Qwen3-ASR-1.7B`)
- `OpenMuQ/MuQ-MuLan-large@2e01c796b71dca71b45251384c04cd7b237c9020` and backbone `OpenMuQ/MuQ-large-msd-iter@0562a57814f6f8bbd9fdea0a25921a2fce1a841a`
- `mtg-upf/allmusiccaps_te_trained_sigreg@5a71a39a603718993181504c76d56d733bc8e8c4`, `mtg-upf/clap_omarrq_mp_small_music@f01bbe5d4a30f02bc4bdb9145c54e204176f29a6`, `sentence-transformers/all-mpnet-base-v2@e8c3b32edf5434bc2275fc9bab85f82640a19130`
- `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695` (downloading: `$YUE2_ROOT/models/Qwen3-Omni-30B-A3B-Instruct`; 15 shards, 70.53 GB)
- SongBench frozen assets (the `songbench` model group in the bundle; not in our six-repo downloader — see §1.5)

### 1.2 The minimal command sequence (after ROCm 10.1 env is active)

```bash
set -euo pipefail
source $YUE2_ROOT/runtime-rocm101/activate_rocm101.sh   # generator env; sets YUE2_ROCM101_ROOT
source $D/env_v14.sh                                   # WSB_EVAL_ROOT=$YUE2_ROOT/assets/wsb_eval_rocm

# 0) gate the tarball
BUNDLE=$YUE2_ROOT/assets/WildSongBench/evaluation/wsb_metrics.tar.gz
test "$(sha256sum "$BUNDLE" | cut -d' ' -f1)" = bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd

# 1) extract pristine (do not reuse any previous wsb_eval_rocm tree)
mkdir -p $YUE2_ROOT/assets/wsb_metrics_pristine
tar --no-same-owner -xzf "$BUNDLE" -C $YUE2_ROOT/assets/wsb_metrics_pristine
ls $YUE2_ROOT/assets/wsb_metrics_pristine/wsb_metrics/wsb_eval.py   # expected: one wsb_metrics/ root

# 2) hash-gated rebuild (prints GATE-OK ... BUILD-OK)
bash $D/scripts/rebuild_evaluator_rocm.sh \
  $YUE2_ROOT/assets/wsb_metrics_pristine/wsb_metrics \
  $YUE2_ROOT/assets/wsb_eval_rocm \
  $D/patches/evaluator

# 3) standalone pythons (record their sha256 in the env lock)
mkdir -p $YUE2_ROOT/assets/eval_python/3.12.11 $YUE2_ROOT/assets/eval_python/3.10.18
curl -fL --retry 3 -o /tmp/py312.tar.gz 'https://github.com/astral-sh/python-build-standalone/releases/download/20250918/cpython-3.12.11%2B20250918-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
curl -fL --retry 3 -o /tmp/py310.tar.gz 'https://github.com/astral-sh/python-build-standalone/releases/download/20250918/cpython-3.10.18%2B20250918-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
tar -xzf /tmp/py312.tar.gz -C $YUE2_ROOT/assets/eval_python/3.12.11
tar -xzf /tmp/py310.tar.gz -C $YUE2_ROOT/assets/eval_python/3.10.18
PY312=$YUE2_ROOT/assets/eval_python/3.12.11/python/bin/python3.12
PY310=$YUE2_ROOT/assets/eval_python/3.10.18/python/bin/python3.10
$PY312 -V   # Python 3.12.11
$PY310 -V   # Python 3.10.18

# 4) uv is SHIPPED: $EVAL_ROOT/bin/uv (52,686,688 B); nothing to install.
#    (Only if missing: python3 -m ensurepip --upgrade; python3 -m pip install --user -i
#     https://mirrors.aliyun.com/pypi/simple uv; then put its path at $EVAL_ROOT/bin/uv.)
$EVAL_ROOT/bin/uv --version | tee $D/design/EVALUATOR_ENV_LOCK.uv.txt

# 5) evaluator venvs: metrics + eval (3.12.11), bound to ROCm 10.1 torch site-packages
test -d $ROCM_SITE/torch
export UV_CACHE_DIR=$YUE2_ROOT/assets/uv-cache   # persistent; record size
bash $D/scripts/setup_evaluator_env_rocm.sh \
  $EVAL_ROOT $PY312 https://mirrors.aliyun.com/pypi/simple $ROCM_SITE

# 6) key venv for madmom (3.10.18) — EXACT recipe from wsb_eval.py:161-176
#    (full key.installed.lock without madmom; then madmom from vendor/madmom_source,
#     not from PyPI). gcc 13.3.0 is present; README says a C/C++ compiler is required.
$EVAL_ROOT/bin/uv venv --python $PY310 $EVAL_ROOT/.venvs/key
grep -v '^madmom==' $EVAL_ROOT/configs/key.installed.lock.txt > /tmp/key.requirements.txt
$EVAL_ROOT/bin/uv pip install --python $EVAL_ROOT/.venvs/key/bin/python -r /tmp/key.requirements.txt
rm -rf $EVAL_ROOT/.cache/key-source
cp -a $EVAL_ROOT/vendor/madmom_source $EVAL_ROOT/.cache/key-source
$EVAL_ROOT/bin/uv pip install --python $EVAL_ROOT/.venvs/key/bin/python \
  --no-build-isolation --no-deps $EVAL_ROOT/.cache/key-source

# 7) verify imports/versions
$EVAL_ROOT/.venvs/metrics/bin/python -c 'import torch, torchaudio, torchvision, triton; print(torch.__version__, torch.version.hip, torchaudio.__version__, torchvision.__version__, triton.__version__)'
$EVAL_ROOT/.venvs/eval/bin/python    -c 'import torch; print(torch.__version__, torch.version.hip)'
$EVAL_ROOT/.venvs/key/bin/python     -c 'import madmom, numpy; print(madmom.__version__, numpy.__version__)'
```

Notes:

- `setup_evaluator_env_rocm.sh:27-28` deliberately **removes** `torch|torchaudio|torchvision|triton|flash-attn` lines from the two locks and writes the ROCm site-packages path into `_system_site.pth`. It then installs only the remaining pinned packages with `--no-deps` and installs the bundle's `vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl` into `metrics` (line 33). Do not simplify this to a normal `pip install -r`.
- `metrics` and `eval` both get `_system_site.pth`; `key` must NOT (madmom is old and will break with new numpy). `WSB_KEY_PYTHON` (written by the launcher, `score_and_collect.py:121`) makes the Q3O key worker use the 3.10.18 interpreter.
- H needed two extra non-torch packages after isolation: **`pyarrow==26.0.1` and `multiprocess==0.70.19`** into the metrics venv (first isolated `allmusiccaps` failed with `ModuleNotFoundError: pyarrow`; `H/ENVIRONMENT_RESTORATION.md:43-44`). Check whether the lock already has them; if missing, add them (record exact versions in the v1.4 evaluator lock) with `uv pip install --python $EVAL_ROOT/.venvs/metrics/bin/python pyarrow==26.0.1 multiprocess==0.70.19`.
- For madmom/Q3O, H noted the **PATH must include the evaluator `bin/` for its bundled ffmpeg** (`EVAL_READINESS.json:48`). Add `export PATH=$EVAL_ROOT/bin:$PATH` in the scoring env and in the Q3O launcher.
- Do not `pip install --upgrade` inside these venvs. `uv pip check` on metrics/eval; all remaining complaints must be explained (the CUDA-only vllm metadata etc is expected; compare with H's acceptance).
- `setup_evaluator_env_rocm.sh` is hash-preserved from H (no change needed if `$EVAL_ROOT/bin/uv` is provided). It does not build the key venv — that is the extra step above (and the reason H's EVAL_READINESS lists a key interpreter at 3.10.18).

### 1.3 Gates the rebuild must print (expected)

`rebuild_evaluator_rocm.sh` gates, in order (lines 21–42):

| stage | file | sha256 |
|---|---|---|
| pristine | `wsb_eval.py` | `29310259…cad9de` |
| pristine | `src/mot_infer/eval_worker.py` | `8c6ffe39…63e4c4` |
| 0006 | `wsb_eval.py` | `6a4a53ed…c6e5` |
| 0007 | `eval_worker.py` | `569404c7…9d57` |
| 0011 | `eval_worker.py` | `8482d261…cff9` |
| 0009 | `wsb_eval.py` | `729fd597…fbddf` |
| 0010 | `wsb_eval.py` | `efb89042…0015` |

Then the script rewrites `release.json` (code_files hashes + `rocm_patch_disclosure` with `applied_utc`). The `release.json` sha is therefore **build-time dependent** — record the actual `sha256(release.json)` in `D/evidence/scoring/evaluator_identity.json`; the `a8f7c221…` in `RC75_EVALUATOR_FROZEN.json:9` is the PR #54 build's value and is not a v1.4 gate.

### 1.4 Post-install verification (before any scoring)

1. `.venvs/metrics/bin/python -V` and `.venvs/eval/bin/python -V` == **3.12.11**; `.venvs/key/bin/python -V` == **3.10.18**.
2. In both 3.12 venvs: `torch.__version__ == 2.14.0+rocm10.1.0`, `torch.version.hip == 7.16.26385` (or 7.16.*), `torch.version.cuda is None`; `torch.cuda.is_available()` and device name `AMD Radeon RX 7900 XTX`; `triton 3.8.0+git669b31ac.rocm10.1.0`.
3. `cat $EVAL_ROOT/.venvs/{metrics,eval}/lib/python3.12/site-packages/_system_site.pth` → exactly `$ROCM_SITE`; not `/opt/venv`, not `/usr/local/lib/python3.12/dist-packages`.
4. `/proc/<pid>/maps` of an evaluator import shows only the ROCm 10.1 SDK libraries (`_rocm_sdk_core`, `librocdxg`), zero `/opt/rocm` / `/opt/venv` — same check as `preflight_rocm101.py:159-164`.
5. `wsb_eval.verify_environment` is invoked by the Q3O worker before scoring (`q3o_rocm_runner.py:138`): the example `<metric>.environment.json` receipts must show `python: 3.12.11`, `rocm_torch_override: [torch, torchaudio, torchvision, triton]`, `passed: true`, and everything else lock-exact. Read one receipt.
6. `pip check` (or `uv pip check`) in both 3.12 venvs; compare with H's known accepted state (CUDA-only vllm metadata is expected to be weird; note it in the env lock rather than silently ignoring).
7. `python $EVAL_ROOT/wsb_eval.py --help` and check the `score` options used below exist: `--input --output --mode --metrics --eval-python --per-python` (H invoked them; `score_and_collect.py:266-269`).
8. Write `D/evidence/scoring/evaluator_identity.json` (or `D/design/EVALUATOR_ENV_LOCK.json`) with: bundle sha, all 7 gate hashes, release.json sha, patch file sha (`39a3011c…`, `dd3756e7…`, `98aed5c1…` from `RC75_EVALUATOR_FROZEN.json:37-41`), venv python versions, torch/torchaudio/torchvision/triton versions, uv version, standalone python archive sha256s, asset lock sha, asset verification summary, ASR backend string.

### 1.5 Where the four remaining model groups come from

The six-repo downloader covers Qwen3-ASR-1.7B and Qwen3-Omni-30B-A3B only. The evaluator asset lock also covers **~7.6 GB** of SongBench / MuQ-MuLan / AllMusicCaps assets named in `configs/evaluation_assets.json` and `assets.lock.json` inside the bundle. After extraction the authoritative checklist is:

```bash
python3 - <<'PY'
import json
a=json.load(open('$EVAL_ROOT/configs/evaluation_assets.json'))
l=json.load(open('$EVAL_ROOT/assets.lock.json'))
print(json.dumps(a['models'], indent=1)[:4000]); print('lock entries', len(l))
PY
```

- 175 locked files: 24 Q3O files = 70,530,503,800 B; Qwen3-ASR repo ~4.70 GB; the rest is the SongBench stack (MERT-v2-30s / MERT-v2-FullSong / SheetSage2 per the WSB model card), MuQ-MuLan large + MuQ backbone, the two AllMusicCaps encoders and `all-mpnet-base-v2`.
- `wsb_eval.py prepare --metrics … --download … --install` is the upstream downloader. Do **not** let its `--install` rebuild the venvs just made; inspect `wsb_eval.py --help` for a download-only/verify mode, or perform the same pinned downloads into `$EVAL_ROOT/evaluation_models/` and check every file against `assets.lock.json`.
- H's layout has `$EVAL_ROOT/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B` (H `PRE_MIGRATION_MANIFEST.json:44-46`) and the Q3O snapshot path from `configs/evaluation_assets.json` — `q3o_rocm_runner.py:39-42` requires that `models.q3o.path` be resolvable relative to `$EVAL_ROOT` and its `config.json` readable. Resolve our `$YUE2_ROOT/assets/Qwen3-ASR-1.7B` / `$YUE2_ROOT/models/Qwen3-Omni-30B-A3B-Instruct` into that layout with **hardlinks (NOT symlinks)** and **re-verify sha256**. `wsb_eval.verify_assets` (pristine lines 69-76) and `mot_infer.eval_assets.verify` (`eval_assets.py:64-79`) both do `p.is_symlink()` → fail ('symlink; use real portable files'). A hardlink is a regular file (is_symlink False) and passes; same `/home/rocm` filesystem. Avoid duplicating 70.5 GB; record link counts.
- After assets: 175/175 present, size-matched and SHA-verified before scoring (compare `EVAL_READINESS.json:5-11`). `assets.lock.json` has 175 rows with `path,bytes,sha256,repo_id,revision,filename,metrics,delivery` (63 downloadable rows); `evaluation_assets.json.models` gives snapshot roots. See §1.6 for the measured gap.

### 1.6 Bundle facts verified from the extracted tarball (2026-12-25 08:28 UTC)

**Live status 08:31 UTC:** lead has already extracted to `$YUE2_ROOT/assets/wsb_metrics_pristine/wsb_metrics` and rebuilt the canonical `$EVAL_ROOT` (`wsb_eval.py` sha `efb89042…` = 0010 gate; `release.json` sha `072ab2ee…`); `.venvs/` is not created yet; `assets/Qwen3-ASR-1.7B` is mid-download (1.8 GB at 08:31). My scout rebuild (`ops/eval_scout/wsb_eval_rocm_inspect`, release.json `aed7a8d2…`) confirms the rebuild script passes all gates. Rebuild `release.json` sha differs per build because `applied_utc` is in it — record the actual value, do not assert one constant.

Extracted to `$YUE2_ROOT/ops/eval_scout/wsb_inspect/wsb_metrics` for inspection only (658 MB; tarball sha matched `bd550b36…`). Lead should extract to a pristine path and run `rebuild_evaluator_rocm.sh` (it deletes/recreates DEST, copies this tree, applies gates).

- Tarball root: one `wsb_metrics/` dir with `wsb_eval.py` (30,780 B), `release.json`, `assets.lock.json`, `bundle_manifest.json`, `configs/`, `src/mot_infer/`, `vendor/{eval_control,amclap,songbench,madmom_source,wheels}`, `models/songbench`, `evaluation_models/{madmom/key,nltk_data,hub/models--Qwen--Qwen3-ASR-1.7B/refs}`, `bin/{uv,ffmpeg,ffmpeg.bin}`, `lib/ffmpeg`, `data/`, `licenses/`.
- **uv and ffmpeg are already in the bundle** (`bin/uv` 52,686,688 B; `bin/ffmpeg` script + `ffmpeg.bin`); no uv install step is needed (only fallback if absent).
- `configs/eval.installed.lock.txt` = 68 lines; `configs/metrics.installed.lock.txt` = 224 lines; `configs/key.installed.lock.txt` = 9 lines; `configs/key.requirements.txt` = 6 lines. `vendor/wheels/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl` = 304,090,260 B.
- `configs/evaluation.json`: per seed 0, asr_repeats 4, asr_batch_size 8, max_new_tokens 4096, gpu_memory_utilization 0.85, dtype bfloat16, temperature 0.0; q3o max_tokens 1024, max_model_len 32768, max_num_seqs 1, gpu_memory_utilization 0.86; evaluation seed 1234.
- **Bundle alone has 105/175 locked files (0.63 GiB). Missing = 70 files / 77.44 GiB** (measured against assets.lock.json; `ops/eval_scout/bundle_asset_gap.json`): Q3O (models--Qwen--Qwen3-Omni-30B-A3B-Instruct) 24 files 65.69 GiB; ASR 10 files 4.38 GiB; MuQ-MuLan-large 3 files 2.47 GiB; MuQ-large-msd-iter 3 files 1.24 GiB + `models/muq` 2 files 1.24 GiB; xlm-roberta-base 6 files 1.05 GiB; allmusiccaps 5 files 0.68 GiB; all-mpnet 14 files 0.41 GiB; clap 3 files 0.28 GiB. The 41 small files (4.3 MB: configs/tokenizers/refs) are inside those groups, not extra.
- By-metric (overlapping because 93 files serve all five metrics): per 4.92 GiB; songbench 1.57 GiB; mulan 5.28 GiB; allmusiccaps 1.89 GiB; q3o 66.21 GiB; total 175 = 83,832,985,679 B (78.08 GiB).
- **Assets the downloader is fetching** to `$YUE2_ROOT/assets/Qwen3-ASR-1.7B` (4.70 GB) and `$YUE2_ROOT/models/Qwen3-Omni-30B-A3B-Instruct` (70.53 GB) must be hardlinked into:
  - `$EVAL_ROOT/evaluation_models/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/7278e1e70fe206f11671096ffdd38061171dd6e5/<file>` (plus `refs/main` with the 40-byte revision string)
  - `$EVAL_ROOT/evaluation_models/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f793822fb6be9555850f06dfe95f2d7e695/<file>` (plus `refs/main`)
  - Same file names as upstream. Verify with `wsb_eval.py verify_assets` (called inside `score`): size + sha256 + is_symlink==False.
- **Remaining ~7.9 GiB** (MuQ/MuLan/xlm/AMC/mpnet/clap + small files) is not in our six-repo downloader. Use the evaluator's own pinned downloader:
  `$EVAL_ROOT/.venvs/metrics/bin/python $EVAL_ROOT/wsb_eval.py prepare --metrics all --download hf-mirror` (WITHOUT `--install`; `prepare` calls verify_release first, downloads each row from `repo_id@revision`, writes `validation/evaluation_download.json`; skips rows already matching size+sha). `--download huggingface` is an alternative; hf-mirror has been working at ~15 MB/s. Do NOT use `--install`: it would build CUDA-lock venvs via `uv python install 3.12.11` rather than the ROCm `setup_evaluator_env_rocm.sh` bind.
  (If `prepare --download` insists on all metrics, hardlink Q3O/ASR first so it skips them; otherwise run with `--metrics per,songbench,mulan,allmusiccaps` for the small ~7.9 GiB and handle Q3O by hardlink.)
- `wsb_eval.verify_assets(metrics)` (pristine lines 69-76) loops `assets.lock.json['files']` filtered by metric; size, sha, not symlink. `evaluation_assets.verify` uses a hash cache `.cache/evaluation_hashes.json` keyed by mtime/ctime; after hardlink/creation the cache re-hashes correctly.
- When all 175 are present, scoring re-verifies per run (hash cost ~minutes for Q3O; H's 'asset_hash_verify 60 s' is inside the Q3O run time).
---

## 2. Question 2 — exact scoring interface for one candidate / one candidate set

### 2.1 Directory contract (what the frozen evaluator consumes)

Generation produces, under `WSB_STATE = $STATE/wsb`:

```
$WSB_STATE/candidates/B/B_pNNN_cJ/        # candidate root, e.g. B_p000_c0
    result.json                            # finalize_wsb_candidate.py:340-385, status=complete, audio sha, identity
    config.json                            # quantization=int8_h128 (ORIGINAL; never edited)
    audio.flac                             # PCM24 48k stereo; flac sha bound in result
    request.json, plan.json, abc_tokens.npy, semantic.npy, latent.npy, prefix.npy, ...
$WSB_STATE/ledger/completed.jsonl         # one public row per completed slot (collect_scores requires it)
$WSB_STATE/eval_views/B/B_pNNN_cJ/        # INT8 schema adapter view, hardlinks; quantization->none (make_eval_adapter.py)
$WSB_STATE/eval_views/adapter_manifests_B.jsonl
$WSB_STATE/evaluation_inputs_B.jsonl      # input to wsb_eval.py score
```

`build_eval_inputs.py --state-root $WSB_STATE --arm B --out $WSB_STATE/evaluation_inputs_B.jsonl --adapter-root $WSB_STATE/eval_views/B --adapter-manifests $WSB_STATE/eval_views/adapter_manifests_B.jsonl` walks `candidates/B`, skips `.partial`, requires `result.json` with status complete, makes the adapter view (original files untouched; only schema field `quantization: int8_h128 -> none` plus `schema_adapter` disclosure, `make_eval_adapter.py:41-100`), and writes one JSON row per candidate — exactly these keys (`build_eval_inputs.py:61-64`):

```json
{"prompt_index": 0, "candidate_index": 0, "seed": 831001,
 "path": "eval_views/B/B_p000_c0", "audio_flac_sha256": "<sha256 of audio.flac>",
 "candidate_dir_sha256": "<sha256 of result.json>"}
```

- **`path` is relative to the directory containing the JSONL** (`build_eval_inputs.py:60`: relpath vs `args.out.parent`). So keep the JSONL directly in `$WSB_STATE` (or produce absolute paths). Moving the JSONL without rewriting `path` breaks it.
- For a single-candidate / two-candidate smoke, put a filtered JSONL in the same directory (or a temp view with the same relative layout) — see §2.6.
- The adapter view must stay in sync: `build_adapter` deletes/recreates files under `eval_views/B/<slot>`; re-run `build_eval_inputs.py` after any candidate change instead of composing rows by hand.

### 2.2 The four-metric scoring call (frozen evaluator)

`score_and_collect.py` invokes (lines 266-269), with `eval_py=$EVAL_ROOT/.venvs/eval/bin/python`, `metrics_py=$EVAL_ROOT/.venvs/metrics/bin/python`:

```bash
# environment (score_and_collect.py:254-263 plus q3o launcher):
unset LD_LIBRARY_PATH PYTHONHOME ROCK_HOME ROCM_PATH
export PYTHONPATH=$D/scripts          # q3o_rocm_runner import path
export WSB_ROCM_TORCH_OVERRIDE=1
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH=$EVAL_ROOT/bin:$PATH     # bundled ffmpeg for madmom key worker

$EVAL_ROOT/.venvs/metrics/bin/python $EVAL_ROOT/wsb_eval.py score \
  --input  $WSB_STATE/evaluation_inputs_B.jsonl \
  --output $WSB_STATE/scores/B \
  --mode shard \
  --metrics per,songbench,mulan,allmusiccaps \
  --eval-python $EVAL_ROOT/.venvs/eval/bin/python \
  --per-python  $EVAL_ROOT/.venvs/metrics/bin/python
```

Run it through the orchestrator instead of by hand (it also builds the inputs, validates the output, and projects):

```bash
cd $D
python3 scripts/score_and_collect.py \
  --state-root $WSB_STATE \
  --scores-root $WSB_STATE/scores \
  --eval-root $EVAL_ROOT \
  --mode-file $STATE/campaign_mode.json \
  --metrics per,songbench,mulan,allmusiccaps \
  --arms B --mode shard --timeout 43200
```

Note: `--state-root` in the supervisor is `self.wsb_state = state/wsb` (`full_campaign_supervisor.py:122`). Use `$STATE/wsb`, not `$STATE`.

### 2.3 The Q3O pass (after the four-metric pass, same inputs)

`score_and_collect.py:106-131` writes `$WSB_STATE/q3o_per_python.sh`; for `--metric q3o` it execs `q3o_rocm_runner.py worker <wsb_eval.py> _worker --metric q3o --jobs <jobs_path>`; otherwise it is a plain python. Equivalent direct call:

```bash
export Q3O_PLACEMENT_MODE=hybrid      # must be explicit; default in runner is layered (q3o_rocm_runner.py:109)
export Q3O_RESERVE_GIB=4.0            # must be explicit after the probe; stock default is 4.5/4.0 (line 72)
export Q3O_JOURNAL=$WSB_STATE/logs/q3o_journal.jsonl
export WSB_KEY_PYTHON=$EVAL_ROOT/.venvs/key/bin/python
$EVAL_ROOT/.venvs/metrics/bin/python $EVAL_ROOT/wsb_eval.py score \
  --input  $WSB_STATE/evaluation_inputs_B.jsonl \
  --output $WSB_STATE/scores/q3o_runs/B \
  --mode shard --metrics q3o \
  --eval-python $EVAL_ROOT/.venvs/eval/bin/python \
  --per-python  $WSB_STATE/q3o_per_python.sh
```

Or one orchestrated call with all five (main 4 → q3o separate → merge → validate):

```bash
python3 scripts/score_and_collect.py --state-root $WSB_STATE --scores-root $WSB_STATE/scores \
  --eval-root $EVAL_ROOT --mode-file $STATE/campaign_mode.json --arms B --mode shard \
  --metrics per,songbench,mulan,allmusiccaps,q3o
```

`score_and_collect.py` then: main → `$WSB_STATE/scores/B`; Q3O → `$WSB_STATE/scores/q3o_runs/B` (`--q3o-root` default `scores/q3o_runs`, lines 155); merges `q3o` metric payloads into the main `per_song.jsonl` rows; copies `q3o_runs/B/receipts/<id>/q3o.json` to `scores/B/receipts/<id>/q3o.json`; and re-validates all five (lines 343-370).

**Scheduling consequence:** a Q3O-only invocation (`--metrics q3o`) does **not** merge into the 4-metric main table (in that branch `main_metrics == ('q3o',)` and there is no main run — lines 182-184, 336-346). After a separate Q3O pass you must re-run the full five-metric invocation to merge/validate (the 4-metric rows should be receipt-cache hits) — or merge explicitly. Do not point collect_scores at q3o_runs alone.

### 2.3b Frozen-evaluator internals verified from the extracted bundle (read this before relying on resume)

Rebuilt a scout copy with the real script: `GATE-OK` for all 7 gates, `BUILD-OK` (tree at `$YUE2_ROOT/ops/eval_scout/wsb_eval_rocm_inspect`; rebuilt `release.json` sha `aed7a8d2…fa1f` — differs from RC75's `a8f7c221…` because `applied_utc` is stamped). `python3 wsb_eval.py score --help` on the rebuilt copy lists exactly: `--input --output --mode {standard,historical,shard} --metrics --per-results --eval-python --per-python`.

- **`score` flow** (`wsb_eval.py:412-474`): `verify_release()` → `verify_assets(metrics)` → `prepare_inputs(input, report, mode)` → per metric: compute `identity = extended_eval.identity(row, metric, config, hashes, release['code_files'])`; look up `report/receipts/<id>/<metric>.json` via `read_cached(path, identity)`; only missing identities go into `<metric>.jobs.json`; if jobs exist spawn `python wsb_eval.py _worker --metric <m> --jobs <jobfile>`; then re-read all receipts and write `per_song.jsonl` + `summary.json` after **each** metric.
- **`--mode shard` = subset allowed** (`prepare_inputs` lines 303-308): it only requires non-empty, valid, unique rows; `standard` requires exactly all 384 `(i,j)` pairs; `historical` requires frozen MP3 fixtures. Use shard for every incremental pass. In shard mode `summary.json` has `complete`, `candidate_count`, `unselected_candidates` but no `standard_selected`; the process exit code is 0 iff `summary['complete']` (line 474). v1.4 selection belongs to `collect_scores.py`.
- **`id` naming**: `wsb_{i:03d}_r{j}_s{seed}` (line 252) — e.g. `wsb_000_r0_s831001`. That is the `receipts/<id>/…` directory and the `row['id']`; not the `B_p000_c0` slot id. `score_and_collect` copies `q3o_runs/B/receipts/<id>/q3o.json` using `row['id']` (`:361-366`).
- **Input identity / cache semantics**: the receipt identity includes the candidate row (incl. `audio_sha256` = prepared MP3 sha, target, seed), config, the asset hashes for the **requested** metrics, and `release['code_files']`. So a same-input rerun hits; a changed audio/config/asset/patched-code → new identity → re-run. **After a rebuild, `release.json`/hash gates are identical to H's final gates, so a receipt from a previous identical build would still match — never copy old receipts; they live in the old output dir anyway.**
- **Cached rerun rewrites `per_song.jsonl`/`summary.json` even when 0 jobs run** (lines 470-473), so `score_and_collect`'s `per_song.stat().st_mtime < started-2.0` check is satisfied. With all identities cached, no worker is spawned → no ASR rerun. This is the resume engine; verify it on a 2-row test.
- **`report/.lock`**: exclusive non-blocking flock on the output dir (lines 415-416). A concurrent scoring process on the same `--output` exits with `BlockingIOError`; never run two score passes on the same output at once. Different output dirs are fine but each re-hashes assets (minutes for Q3O).
- **Re-exec + per-metric interpreter**: `main()` (503-510) re-execs itself into `--eval-python` when it is not already that interpreter. In the metric loop, `python = args.eval_python if metric == 'songbench' else args.per_python` (453-454). So pass BOTH `--eval-python $EVAL_ROOT/.venvs/eval/bin/python` and `--per-python <metrics python or q3o launcher>`. The main process runs in the eval venv; songbench worker runs eval venv; per/mulan/allmusiccaps workers run the metrics venv; q3o runs the launcher.
- **`_worker` entry** (499-502) calls `verify_release()` and `verify_environment(metric, jobs.parent/<metric>.environment.json)` before `mot_infer.eval_worker.run`. `verify_environment` role = `eval` for songbench else `metrics`; it writes `<metric>.environment.json` in the report dir and checks python==3.12.11 + all lock packages (with patched torch override). The Q3O launcher path re-implements the same two calls (`q3o_rocm_runner.py:131-138`).
- **`prepare_inputs` side effects** (pristine lines 238-310): creates `report/audio/<id>/audio.mp3` (ffmpeg libmp3lame 192k, cached by recipe hash in `encoding.json`), `report/audio_manifest.jsonl`, `report/protocol.json` (mode, metrics, code files, asset hashes, config, input manifest hash, generation conditions). `audio_sha256` in rows = sha256 of **the MP3**, not FLAC. It validates `verify_result(folder)` (artifact sha integrity), the generation request vs the frozen target (`style`, `lyrics`, `seed`, cot full, abc null, cfg 1.0), VAE sha `b6d28362…`, and 48 kHz stereo nonempty FLAC. It also makes the mp3 dirs + `.cache` caches inside the report dir (`environment()` sets HF_HOME/XDG/NUMBA/TRITON/… into `report/.cache`).
- **Generation validator (patched)**: after patch 0010 `config['backend']` may be `torch-eager`; `config['quantization']` must be `'none'` (hence the INT8 adapter), `overrides=={}`, `model_dtype bfloat16`, `vae_dtype float32`, `vae_decode halo_crop` with core 1024/halo 16 (or full). Our `finalize_wsb_candidate` output config (backend `torch-eager`, etc.) is what will be checked.
- **`--per-results` is NOT for incremental v1.4**: it requires `--mode standard` and forbids `per` in `--metrics`; `reuse_per` requires `per_song.jsonl` with exactly 384 matching rows + protocol/per.environment/receipts (`wsb_eval.py:369-409,421-434`). Only usable *after* a full 384 PER run if you want the official 192-selected scoring; our incremental path does not need it (and must not use a stale PER source).
- **`score` returns 1 on any incomplete metric**; missing receipts become `{'status':'failed','error':'No complete worker receipt matching ...'}` in `per_song.jsonl` (line 466-467). `summary.json` then `complete:false`. `score_and_collect` records `nonzero_exit` and stops before merging q3o.
- **`prepare` (patched)**: `prepare --metrics all --download hf-mirror` = verify_release → download pins (skip sha-match) → `verify_assets(metrics)`. Without `--install`, it does NOT touch venvs. Its `--install` path (lines 141-158) would install CUDA-lock torch (not for us); use only `--download`.
- **`verify_assets` uses `assets.lock.json` filtered by the requested metric set**, so a run with only `per` does not require Q3O assets; a run with `q3o` requires all 66 GiB verified (hash compute time). Budget for that on each new Q3O output dir.
### 2.4 What the evaluator writes; what the validators require

| output | role / checks |
|---|---|
| `scores/B/per_song.jsonl` | one row per candidate: `prompt_index, candidate_index, seed, audio_sha256, metrics{per,songbench,mulan,allmusiccaps[,q3o]}, id, ...`. `audio_sha256` is the **prepared audio** hash (mp3), not the FLAC hash. `collect_scores` cross-checks it against `scores/B/audio_manifest.jsonl` and the generation FLAC (`collect_scores.py:214-225`). |
| `scores/B/summary.json` | frozen summary; in `--mode standard` the selected aggregates live at `standard_selected.groups.all` (README). v1.4 uses `--mode shard` and computes selection itself in `collect_scores.py`. |
| `scores/B/receipts/<id>/<metric>.json` | full per-candidate, per-metric receipt; includes raw ASR transcript/phonemes and raw decode. **Sensitive** — never publish; `collect_scores.sanitize_per` strips text (`collect_scores.py:75-138`). Keep locally. |
| `scores/B/audio_manifest.jsonl` | probes prompt/candidate/seed/prepared-audio hash; must exist alongside per_song (`collect_scores.py:186-225`). |
| `<metric>.environment.json` | environment receipt written by `wsb_eval.verify_environment` (torch override marker, lock sha). Q3O worker calls it explicitly (`q3o_rocm_runner.py:138`). |
| `scores/q3o_runs/B/…` | same shape for the Q3O-only pass; its `receipts/<id>/q3o.json` and per_song rows are the source for the 24GB Q3O evidence. |

`score_and_collect.metric_ok` (lines 50-86) is the minimal acceptance gate: PER has finite `per`, int `edits`, int `reference_phonemes > 0`, exactly 4 repeats with repeat `0..3`, none failed; `songbench.scores['Global Avg']` in 0–10; `mulan`/`allmusiccaps` in [-1,1]; `q3o.scores.q3o` in 0–5, `q3o.invalid_score_count == 0`, and no `raw_decode` entry with `finish_reason == 'length'`.
`collect_scores` additionally requires `audio_seconds > 30` for Q3O sub_scores (`recompute_public_B.py:263-266`) — Q3O is full-audio-only.

For Q3O request-level evidence also check (from the engine payload in `q3o` sub_scores; H example): `input_samples ≈ round(audio_seconds*16000)` (H: 266.1987 s → 4,259,179), `feature_frames == ceil(input_samples/160)` (H: 26,620), `sampling_rate == 16000`, `full_audio_no_truncation is true`, `truncated is false`, `finish_reason == 'stop'`, `generated_tokens < max_tokens (1024)`, `invalid_score_count == 0`, `engine_variant` recorded, `model_identity` = Qwen3-Omni-30B-A3B@26291… . The H record is in `H/metric_results_B.jsonl` (Q3O sub_scores) and is the worked example.

### 2.5 Projection to public tables (`collect_scores.py`)

```bash
python3 $D/scripts/collect_scores.py --state-root $WSB_STATE --scores-root $WSB_STATE/scores \
  --out-root $D/evidence/scoring --run-failures $WSB_STATE/scores/run_failures.jsonl \
  --evaluator-id wsb_metrics-2026.09.09.2-rocm101-patched-v14 \
  --config-id qualification-v1.4
```

(`score_and_collect.py:376-386` calls this automatically; `--out-root = Q / D_REL / evidence/scoring` only works after the Q-root path fix in §4 P0-1.) It writes: `candidate_scores.csv`, `asr_repeats.jsonl`, `metric_results.jsonl`, `failures.jsonl`, `coverage.csv`, `coverage_summary.json`, `selected_192_A.csv`(empty by design), `selected_192_B.csv`, then `b_only_report.py --root $Q --out $D` builds the public B projections (`candidate_scores_B.csv`, `selected_192_B.csv`, `generation_runs_B.jsonl`, `asr_repeats_B.jsonl`, `metric_results_B.jsonl`). Selection is implemented at `collect_scores.py:437-469`: per candidate min over repeats by `(per, edits, abs(hyp_phonemes-ref_phonemes), repeat_index)` (lines 120-123), per prompt min over candidates by `(per, edits, abs(hyp-ref), candidate_index)` (lines 437-440). Aggregate PER is micro (Σedits/Σreference phonemes); the other four are arithmetic means over the selected 192.

### 2.6 One-candidate closed loop (P2 smoke; no formal denominator)

To exercise every path without contaminating formal evidence:

1. Copy the two candidates of one prompt (e.g. from a successful probe pair) into a **staging state root** `$STATE/p2_smoke/wsb` with a *filtered* completed ledger row for each (`candidates/B/B_pNNN_c0`, `…_c1`; `ledger/completed.jsonl` with just those two rows from the real ledger) and a copy of `campaign_mode.json`. `build_eval_inputs` then produces exactly two rows.
2. Run `score_and_collect.py --state-root $STATE/p2_smoke/wsb ... --mode-file $STATE/campaign_mode.json --metrics per,songbench,mulan,allmusiccaps` → then `--metrics ...,q3o`. Expect: 8 ASR repeats, 10 candidate metric values (2 candidates × 5), 1 selected prompt (the pair), 5 selected values.
3. Use a separate `--scores-root` (e.g. `$STATE/p2_smoke/scores`) and `--out-root` (e.g. `$D/evidence/scoring/p2_smoke`) so the formal `evidence/scoring` is not polluted; keep those receipts. For a direct one-row wsb_eval call, copy the matching `evaluation_inputs_B.jsonl` line into `$WSB_STATE/smoke_inputs_B.jsonl` (next to the relative `eval_views/B/...`), then run the commands above with `--input $WSB_STATE/smoke_inputs_B.jsonl --output $STATE/p2_smoke/scores/B`.
4. Validate: all five `metric_ok` true; `per_song` row `audio_sha256` equals `audio_manifest` prepared hash; `collect_scores` gives `selected_192_B.csv` one row; `metric_results` has 10 rows. Then run the independent recompute on that mini-root if convenient (not required).
5. Do not reuse this smoke root in the formal 384 table, and do not put it in `D/evidence/scoring` root (the formal root must be produced only by real formal state).

---

---

## 3. Question 3 — Q3O 30B placement on 24 GB VRAM / 23.47 GiB WSL RAM / 64 MiB memlock

### 3.1 Locked model arithmetic (Qwen3-Omni @26291… thinker text config)

| quantity | value | formula |
|---|---|---|
| layers | 48 | `num_hidden_layers` |
| hidden / moe_intermediate | 2048 / 768 | |
| experts (top-k) | 128 (top-8) | |
| attention heads / KV heads / head_dim | 32 / 4 / 128 | |
| vocab | 152,064 | |
| audio tower | 32 layers, d_model 1280, ffn 5120, downsample 480 → `audio_tower_bytes=1,259,520,000` | `_load_cfg_from_model` `q3o_rocm_runner.py:38-58` |
| **one expert layer** | **1,207,959,552 B = 1.125 GiB** | `num_experts*3*hidden*moe_inter*2` (`q3o_rocm_engine.py:77-78`) |
| one layer dense | 38,273,536 B = 0.03565 GiB | attn qkvo + qk norm + router gate (`:81-90`) |
| all 48 dense | 1.837 GB = 1.711 GiB | |
| all 48 expert layers | 57.98 GB = 54.0 GiB | |
| embed+lm_head | 1,245,708,288 B = 1.160 GiB | `2*vocab*hidden*2` (`:104`) |
| thinker total (dense+experts+vocab+audio) | ~60.6 GB ≈ 56.4 GiB (plus unused visual) | H weights ~62.4 GB |

`plan_placement` (`q3o_rocm_engine.py:93-175`):

```
budget = free_vram_bytes − reserve_bytes − vocab_b − 48*dense_b − audio_b
resident_layers = floor(budget / 1.125 GiB)   (capped to 48)
streamed_layers = 48 − resident_layers
```

Run `$YUE2_ROOT/ops/eval_scout/q3o_math.py --free-gib <F>` after the actual `torch.cuda.mem_get_info()` probe. At free = 22.0 GB (20.49 GiB, exactly the preflight idle floor) → 11 resident for reserves 3.0–4.0; at 23.0 GB (21.42 GiB) → 12; at 24.0 GB (22.35 GiB) → 12 (reserve 4.0) or 13 (reserve ≤3.5). **Expected window: resident 11–13, streamed 35–37.** Never write 34/14.

### 3.2 Why the stock code cannot run on this host (hybrid vs layered comparison)

| | stock `layered` | stock `hybrid` | **hybrid + disk streaming (proposed)** |
|---|---|---|---|
| GPU dense parts | only resident layers | all 48 layers dense | all 48 layers dense |
| GPU expert layers | K ≈ 11–13 (whole layers) | K ≈ 11–13 (whole layers; layered load map) | K ≈ 11–13 |
| CPU weight store | 36 whole layers = 40.5 GiB (materialised by `from_pretrained`) | 36 × 1.125 = 40.5 GiB in `pin_memory=True` buffers | 40.5 GiB mmap over the 15 existing shards, page-cache bounded |
| host read per decode token | **~40.5 GiB** (every layer) | ~2.53 GiB (top-8 experts of 36 layers) | ~2.53 GiB |
| fits 23.47 GiB RAM + 64 MiB memlock | no | no | yes (if implemented) |
| verdict | not viable (load OOM; even if loaded, per-token 40 GiB) | not viable (pin 40.5 GiB; load OOM) | **the only realistic path** |

1. **Stock hybrid pins 40.5–41.6 GiB.** `_pinned_expert_buffer` and `_install_hybrid` allocate one pinned bf16 buffer per expert for every streamed layer with `pin_memory=True` (`q3o_rocm_engine.py:210-221`, `555`). 36 streamed layers = 36 × 1.125 = **40.5 GiB pinned** against `ulimit -l` = 64 MiB (and only 23.47 GiB RAM).
2. **Stock loading materialises all offloaded layers in CPU RAM.** `RocmJudgeCore.__init__` calls `Qwen3OmniMoeForConditionalGeneration.from_pretrained(..., device_map=placement['device_map'], low_cpu_mem_usage=True)` (`:463-470`). At 24 GB the layered map puts 36 layers on CPU ≈ **40.5 GiB** in 23.47 GiB RAM + 16 GiB swap (commit limit ~29.8 GB) — it dies before `_install_hybrid` runs.
3. **Stock layered is not an acceptable fallback.** Every decode token visits all 36 CPU layers → 36 × 1.125 GiB from disk **per token** (~40 GiB/token). Layered may be used only for a single-forward correctness diagnostic, never for scoring.
4. **The defaults in the scripts are 48 GB defaults.** `q3o_rocm_runner.build_placement` defaults reserve 4.5 GiB (hybrid) / 4.0 GiB (layered) (`:71-72`); the worker's mode defaults to `layered` (`:109`); `make_q3o_launcher` defaults `hybrid`/`4.5` (`score_and_collect.py:119-120`); `env_v14.sh:69-70` intentionally leaves both unset. If `Q3O_PLACEMENT_MODE` is ever unset the worker starts `layered` → immediate OOM. **v1.4 must fail closed when `Q3O_PLACEMENT_MODE` / `Q3O_RESERVE_GIB` are unset; never inherit 4.5/4.0.**

### 3.3 Proposed configuration: disk-backed hybrid (`hybrid` + expert mmap streaming)

Keep the hybrid contract — all dense parts of all 48 layers + audio tower + embed/lm_head + experts of the first K layers on GPU — but replace the CPU pinned expert store with a mmap-backed, bounded cache:

| knob | proposed value | note |
|---|---|---|
| `Q3O_PLACEMENT_MODE` | `hybrid` | stock `plan_placement` semantics; new engine variant string so it is not conflated with H's `…+HYBRID` |
| `Q3O_RESERVE_GIB` | **4.0** first; tighten to 3.5 only if the 360 s probe peak allows | covers activations+KV+audio conv workspace+stage buffers+allocator/context slack; H's peak above weights was 1.92 GiB at 48 GB |
| `Q3O_MAX_RESIDENT_LAYERS` | optional cap, e.g. 12 | new knob: `min(floor(budget/expert), cap)`; freeze only after probe |
| resident layers | derived (expected 11–13) | record actual `build_placement` receipt |
| `Q3O_EXPERT_BACKING` | `mmap` | new mode; stream experts straight from safetensors shards; no pin_memory |
| pinned staging | **0 default**; optional ≤48 MiB ring after a measured probe | `ulimit -l` hard 64 MiB; do not allocate per-expert pinned buffers |
| `Q3O_EXPERT_CACHE_GIB` | absent = page-cache only; optional explicit LRU (8–14 GiB) | page cache is kernel-bounded by 23.47 GiB RAM; explicit LRU would bound deterministically |
| GPU staging | one 9.4 MiB `stage_buf` + one 9.4 MiB stage MLP per streamed layer | 36 × 2 × 9.4 MiB ≈ 0.63 GiB; included inside reserve (H did the same for 14 layers) |

Implementation outline (for vram-24gb-engineer / lead; do not silently mutate H's V1 engine):

1. **New engine variant id** e.g. `ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK`; keep frozen scoring: `install_judge_patch`, `HfGenerateEngine`, `make_moe_forward`, `deterministic_topk` — never change math (top-k tie rule, bf16, sdpa, greedy, max_tokens=1024, eos 151645, audio preprocessing).
2. **Placement** — reuse `_load_cfg_from_model` + `plan_placement` unchanged. Record the receipt (free_vram, reserve, vocab, audio, per-layer dense/expert, budget, resident, streamed layers). Add the cap via `min()` only. Add the fail-closed check that `Q3O_RESERVE_GIB`/`Q3O_PLACEMENT_MODE` were supplied.
3. **Load without materialising 36 CPU layers**: build the `Qwen3OmniMoeForConditionalGeneration` skeleton under `accelerate.init_empty_weights()` (meta), then fill only tensors that go to GPU from the 15 shards using `model.safetensors.index.json` (the existing `_install_hybrid` shows the indexing: `q3o_rocm_engine.py:526-570`). Do NOT call stock `from_pretrained(device_map=...)` with 36 CPU layers.
4. **Streamed expert lookup**: parse the safetensors header (8-byte LE length + JSON `data_offsets`), `mmap` the 15 shard files once, take zero-copy `torch.frombuffer` views (or `safe_open(...).get_tensor`) per expert, copy to the per-layer GPU `stage_buf`, compute with the existing stage MLP. Record per-expert hit/miss, bytes read, minor/major page faults, wall time in `StreamedMoe.stats`. Use `madvise(MADV_RANDOM)` to suppress read-ahead; do NOT use `MADV_DONTNEED` on shared maps without measurement. Letting Linux page cache be the bounded cache is acceptable: it is reclaimable and cannot OOM the anon set. Add an explicit LRU (`Q3O_EXPERT_CACHE_GIB`) later only if fault counts show thrash.
5. **memlock probe** (before freezing): try `torch.empty(n, pin_memory=True)` for n = 16, 64, 256, 1024 MiB and record what succeeds/errs. Do not treat success of a large pin as a licence (RAM is still 23.47 GiB). If a small pinned ring is workable, cap at **≤48 MiB total**; else pageable copies only.
6. **Receipts**: add to the Q3O engine result: `placement` (mode, reserve, free bytes, resident, streamed, device_map), `resident_layers`, `streamed_layers`, `pinned_bytes`, `torch.cuda.max_memory_allocated/reserved`, `mem_get_info` before/after, `ru_maxrss`/`VmHWM`, `VmSwap`, `page_faults_major/minor`, `load_seconds`, plus existing fields (`vram_peak_alloc_gib`, `seconds`, `tok_per_s`, `generated_tokens`, `input_samples`, `feature_frames`, `engine_variant`). Existing ones come from `HfGenerateEngine.last_metrics` (`:422-437`) → `q3o_rocm_runner.py:146-163` → `collect_scores.py:347-365`; add the new ones there.
7. **24 GB receipt**: one `yue2-qual-24gb-receipt/1` JSON per Q3O run (fields in `DRAFT_CAPACITY_POLICY_24GB.json:59-86`): `policy_id`, `placement`, `resident_layers`, `reserve_bytes`, `pinned_bytes`, `torch_mem_get_info_*`, `vram_peak_alloc_gib`, Windows GPU dedicated/shared sampling. Never call WDDM shared memory dedicated VRAM.

### 3.4 Expected memory / disk / time

Using free = 23.0 GB (21.42 GiB), reserve 4.0 → resident 11, streamed 37; with free ≈ 24 GB and reserve 4.0 → resident 12, streamed 36:

| resource | expected |
|---|---|
| GPU weights | 11 resident → 16.42 GiB; 12 resident → 17.54 GiB (all dense 1.711 + vocab 1.160 + audio 1.173 + K×1.125) |
| GPU stage buffers | 0.65–0.63 GiB (37/36 × 2 × 9.4 MiB) |
| GPU activation/workspace above weights | H measured 1.92 GiB at 48 GB long songs; budget `Q3O_RESERVE_GIB=4.0`; expect `vram_peak_alloc_gib` ≤ free−reserve (H was 43.10–44.65 at 48 GB) |
| **GPU peak** | expect torch-allocated ~20–21.5 GiB against ~23 GB free; keep ≥3.5–4 GiB free at all times |
| host anon RSS | Python+torch+skeleton+audio ~2–5 GiB; record VmHWM; keep ≤ ~8 GiB |
| host page cache | 40.5 GiB experts mmap'd; kernel uses up to ~15–18 GiB as reclaimable cache; no OOM |
| pinned | 0 (or ≤48 MiB ring) — 64 MiB hard memlock |
| swap | should stay 0; if VmSwap grows, lower reserve/resident or reduce page cache; record |
| disk | 40.5 GiB streamed experts = existing 70.5 GB Q3O download; 818 GiB free enough; record free-space floor |

**Time** (H-based; measure on first real song): H 48 GB (hybrid 34/14), 76 Q3O records: `seconds` median 65.3 (23.6–98.5), `tok_per_s` median 5.15 (4.21–5.62), `generated_tokens` median 332.5 (111–554), `prompt_tokens` median 3,894.5 (1,576–5,542), `vram_peak_alloc_gib` 43.10–44.65. Going 14 → 36 streamed layers is 2.57× the per-token expert bytes (0.98 → 2.53 GiB/token): at H's effective throughput, median song ≈ 65 s × 2.57 ≈ **170 s**. Add model-load and page-cache misses. Expect **~2.5–4 min/song → 16–26 h for 384** optimistic; **5–8 min/song → 32–51 h** if pageable copies / disk faults dominate. Q3O load in the new path will also be slower than H's 52 s; estimate 2–6 min per process — amortise by batching Q3O (do not load the 30B judge every 8 generation slots).

### 3.5 Capacity gate protocol (pass before freezing Q3O values)

0. GPU lock held; generator/other scoring child has exited; `torch.cuda.mem_get_info` free ≥ 22e9 (preflight gate) and Windows GPU dedicated usage at baseline. Record `free/total` before loading.
1. Deterministic 360 s test signal (P5, capacity only, not scored): full frozen Q3O preprocessing (16 kHz, pad_to_hop, feature extractor, audio tower), generation and parsing. Require `input_samples = 360*16000 = 5,760,000`, `feature_frames = ceil(input_samples/160) = 36,000` (verify the exact relation), `full_audio_no_truncation=true`, `finish_reason` recorded, all sub scores valid; record `vram_peak_alloc_gib`, torch max allocated/reserved, `mem_get_info` after, RSS peak, page faults, wall seconds.
2. One real long WSB song (e.g. `B_p086_c1` 344.32 s or the longest available) through the same path; compare; tighten reserve only if the measured peak leaves a defensible margin.
3. Freeze `Q3O_PLACEMENT_MODE=hybrid`, `Q3O_RESERVE_GIB`, `Q3O_MAX_RESIDENT_LAYERS`, `Q3O_EXPERT_BACKING=mmap`, `Q3O_PINNED_STAGE_MB` and the policy id into `D/design/CAPACITY_POLICY_24GB.json` + `PREREGISTRATION_WSL2.json`; replay the same real input and confirm deterministic sub-scores.
4. If it does not pass: record the actual failure (OOM, RSS, swap, timeout), keep Q3O **PENDING**; never truncate audio, substitute a smaller model, or change dtype. Continue generation and the four metrics.

---

## 4. Question 4 — pitfalls, path assumptions, 1.3 residue, receipts, resume

> **P0-1 (blocker): the D/scripts copies resolve `Q` to `D`, not to `qualification-v1.1`.**
> `Q = Path(__file__).resolve().parents[1]` is the Q-layout definition (Q/scripts/x.py → Q).
> Copied to D/scripts/x.py, `parents[1]` is `D`. Consequences:
> - `score_and_collect.py:377` `out_root = Q / D_REL / 'evidence/scoring'` → `D/execution-v1.4/rx7900xtx-wsl2-int8-only/evidence/scoring` (wrong, does not exist).
> - `full_campaign_supervisor.py:113-115`: `self.q=D`, `self.d=D/D_REL`, `self.evidence=D/D_REL/evidence`; `:35` `REPO=Q.parents[2]` wrong (→ `research/yue2-int8-blog`). Its `self.q / 'scripts' / …` subprocesses then point at D copies (fine) but `self.q / 'protocol' / 'wsb_slots.csv'` exists in D and `b_only.ensure_mode_file(self.state, self.q)` would find D/campaign_mode.json (exists) — however `self.q / 'evidence/generation/runs.jsonl'` etc. is missing. Mixed semantics; not usable.
> - `b_only_report.py:21-22` `DEFAULT_D = Q/D_REL` wrong; `collect_scores.py:155` `Q/protocol/wsb_slots.csv` is `D/protocol/...` (exists, OK) but `collect_scores.py:18` + `validate_public_B.py:18,57` `Q/analysis/recompute_public_B.py` → D/analysis missing.
> **Fix:** in every D script define `EXEC_DIR = Path(__file__).resolve().parents[1]` (= D) and `Q = EXEC_DIR.parents[1]` (= qualification-v1.1), then audit uses: Q-protocol/analysis refs → Q; campaign output refs → EXEC_DIR / `Q / D_REL`. `REPO = Q.parents[2]`, `Q.parents[3]` accordingly. Also `sys.path.insert(0, str(Q / 'scripts'))` in D scripts would import the shared Q scripts — must be `EXEC_DIR / 'scripts'` or explicit. Add a test that runs from a temp copy: `score_and_collect.py --help` must print `Q=<qualification-v1.1>` and default out path `$Q/execution-v1.4/.../evidence/scoring`.

> **P0-2: hard-coded v1.3 identity / historical merge in projection and validators.**
> - `collect_scores.py:21-22` `campaign_id_default()` returns `MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate`; fallback only if `gen.get('campaign_id')` is missing. In v1.4 fail closed: require the 1.4 id and equality with `YUE2_CAMPAIGN_ID`.
> - `recompute_public_B.py:127-130` compares to the v1.3 campaign string only when `ENVIRONMENT_MANIFEST.json` exists — in v1.4 that check must be *positive*: every row campaign_id == `YUE2-INT8-1.4-RX7900XTX-WSL2-B`, every row `runtime_fingerprint` == `D/RUNTIME_FINGERPRINT.json` sha. Add same for `metric_results`/ASR rows (they carry campaign_id/runtime_fingerprint).
> - `recompute_public_B.py` currently has **no** evaluator identity check, no cross-platform reject, and no cross-backend reject beyond PER (line 269-270); add: single `evaluator_identity`, single `evaluator_digest`, one ASR backend, one `evaluator_id`, reject rows from `execution-v1.3`/W7900D/WSL2 mismatch. `validate_public_B.py` also lacks those.
> - `collect_scores.py:149-150` `--merge-existing` keeps old public rows from the output dir; `score_and_collect.py:382-383` only passes it when explicitly asked, but the flag exists. v1.4 must make it an error (and `forbid_historical_scoring_merge` in `campaign_mode.json` is currently not enforced by collect_scores).
> - Cosmetic 1.3 text: `full_campaign_supervisor.py:655,717,1131`, `b_only_report.py:539`, `update_pr_B.py:50,75` → clean before output but not gates.
> - `run_wsb_full.py:314` defaults `campaign_rel` to `execution-v1.3/rocm101-int8-only` if env missing; env_v14 sets it, but the default should fail closed for v1.4.

> **P0-3: evaluator identity is a label only; make it a digest.**
> `collect_scores.py:146` default `--evaluator-id wsb_metrics-2026.09.09.2-rocm-patched`; content_identity (line 383-387) includes evaluator_identity + campaign + runtime fingerprint but **no evaluator digest**. Write `$D/evidence/scoring/evaluator_identity.json` = sha256 over: patched `release.json` bytes, `release.json` code_files (0006..0011 gate hashes), the 5 patch file sha, the four `*.environment.json`, torch-family versions, bundle sha, asset lock sha, ASR backend, python versions. Pass a v1.4 `--evaluator-id` (e.g. `wsb_metrics-2026.09.09.2-rocm101-patched-v14`) and require every row to match it in the validators. Do not reuse H's evaluator id/rows.

> **P0-4: Q3O 48 GB defaults and launcher pitfalls**
> - `q3o_rocm_runner.py:109` `mode = env Q3O_PLACEMENT_MODE default 'layered'`; `:71-72` reserve defaults 4.5 hybrid / 4.0 layered; `score_and_collect.py:119-120` launcher defaults `Q3O_PLACEMENT_MODE=${...:-hybrid}` and `Q3O_RESERVE_GIB=${...:-4.5}`. Set both explicitly in the supervisor child env (env_v14 currently comments them out at lines 69-70); fail closed if absent. Note the launcher is regenerated on every `score_and_collect` run (`make_q3o_launcher`), so exporting env before launching is the source of truth.
> - `q3o_rocm_runner.py` `single` subcommand restricts `--placement` to `layered|hybrid` (line 270) — update for the disk variant, and do not use `single` for formal scoring (it reads `additional/audio_manifest.jsonl` at `arm_dir`; the normal path is `worker`).
> - The Q3O worker journal default is `$EVAL_ROOT/.cache/q3o_journal.jsonl` (`:110`) — set `Q3O_JOURNAL` to `$WSB_STATE/logs/q3o_journal.jsonl` so the evidence stays in the campaign.
> - `q3o_rocm_runner.worker_main` calls `build_placement` before `_setup_paths`? no — after `_setup_paths` (line 106), good. But it imports `q3o_rocm_engine` via `__import__` relying on `PYTHONPATH=$D/scripts` set in the launcher (`score_and_collect.py:115`). If the Q path is changed, keep the launcher pointing at **D/scripts**.
> - `make_q3o_launcher` writes `WSB_KEY_PYTHON = eval_root/.venvs/key/bin/python`; if that interpreter is absent the Q3O scoring fails at key scoring (madmom). Build it (see §1.2 step 6) and add `$EVAL_ROOT/bin` to PATH (EVAL_READINESS.json:48).

> **P0-5: ASR native vLLM vs transformers — the frozen evaluator only knows patch-0007's path.**
> - We cannot turn on CUDA vLLM: setting `WSB_ROCM_TORCH_OVERRIDE` off in the frozen evaluator selects `Qwen3ASRModel.LLM(... vllm)` (patch 0007, `0006-0007-wsb-evaluator-rocm.patch:80-93`) with pinned **vllm 0.14.0 (CUDA-only)** → `UnspecifiedPlatform` on AMD. Always `WSB_ROCM_TORCH_OVERRIDE=1` for the frozen evaluator.
> - With override on, the frozen PER worker uses `Qwen3ASRModel.from_pretrained(... max_inference_batch_size=WSB_ROCM_ASR_BATCH default 1)` → this is the **`transformers-rocm-fallback`** backend. Patch 0011 explains the batch>1 failure: gfx1100 batched path generated to the 4096-token cap on every repeat (32/32 truncated, PER collapsed to 0.499). **Never set `WSB_ROCM_ASR_BATCH` > 1**; leave default 1 (recorded per repeat as `asr_internal_batch`).
> - Native vLLM 0.19.1 (`vllm==0.19.1+rocm724`, torch 2.10.0+rocm7.14.1, source commit `b1388b1f…`, `RC75_EVALUATOR_FROZEN.json:42-56`) is not a mode of the frozen evaluator; H never ran it (`H/ENVIRONMENT_RESTORATION.md`/`H/FINAL_REPORT_ZH.md:11` says `NATIVE_PER=FAIL`; RECONSTRUCTION.md:58-62 expects separate `rc5_asr_vllm_native.py` + `rc5_score_transcripts.py` from PR54 which are not in this tree). It targets a ROCm 7.2.4/torch 2.10 stack and cannot be installed into the ROCm 10.1 venv; mission forbids returning evaluator/generator to 7.2.4. Treat native vLLM as a **time-boxed, separate-env qualification**: only if an isolated ROCm 10.1-compatible build actually loads Qwen3-ASR-1.7B and produces greedy results for 1 candidate. Record package label vs actual linked libraries (ldd / maps), worker command, decode params (temperature 0, top_p 1, top_k -1, max_new_tokens 4096, seed 0, 4 repeats, official chunking/parse/scorer). If it cannot be qualified: use `transformers-rocm-fallback` for all 384×4, mark `NATIVE_PER=FAIL`, never describe it as native vLLM.
> - **Never mix backends**. `collect_scores.py:97,235` labels all `asr_repeats` from `YUE2_ASR_BACKEND` env (default `transformers-rocm-fallback`) — it does **not** read the backend from the evaluator receipt. Explicitly export `YUE2_ASR_BACKEND=transformers-rocm-fallback` and verify the per-repeat receipt matches. If switching backend later: redo all 1536 repeats, re-select 192, recompute all affected metrics. The validators reject mixed backends only indirectly (`recompute_public_B.py:177-178,269-270`).
> - **Batch composition sensitivity:** H's audit (`EVALUATOR_PATCH_AUDIT.md:79-104`) measured one candidate drifting (110→106 edits) when the candidate set changed; same-set reruns were bit-identical. Patch 0011 batch-1 was introduced for the >1 truncation, not proven set-invariance. So: (a) do the first scoring on the final-set shape as far as possible; (b) re-run a fixed subset after adding candidates and compare `per_song.jsonl` PER/edits; if drift appears, freeze a single full-set scoring pass at the end (and disclose). Do not silently trust cached per-row numbers across set changes.
> - Do not use `--per-results` from a previous different-backend selection: `wsb_eval` reuses another run's PER selection; any use requires the same evaluator identity and backend.
> - Cap/empty transcript policy: keep capped/empty transcripts counted (EVALUATOR_CONTRACT.md:18-20); check `truncated`, `eos`, generated_tokens from the receipt; `metric_ok` accepts truncated PER only if per value valid (no filter).

> **P0-6: evaluator receipts / incremental resume**
> - The frozen evaluator is hash-cached per candidate identity: H relies on it ('evaluator receipts are hash-cached so only new audio identities execute', `EVAL_READINESS.md:30-32`). **Verify from the extracted `wsb_eval.py`** that a same-input rerun: (i) leaves `per_song.jsonl` freshly written (score_and_collect:290 rejects `mtime < started-2.0` as `stale_per_song_cache`), (ii) does not execute cached ASR repeats (check receipt mtimes / logs), (iii) returns bit-identical values. Do this on a 2-row test before relying on it.
> - `score_and_collect` rebuilds `evaluation_inputs_B.jsonl` on every run from all current candidates and requires `per_song.jsonl` to contain every expected row (`validate_output`, lines 202-247; missing → `count_insufficient` → rc 1). So the cache must re-emit cached rows, not only new ones. If not, switch to an incremental append helper as a P0 adaptation (do not silently drop old rows).
> - Interrupted runs: receipts live under `$WSB_STATE/scores/B/receipts/<id>/<metric>.json` (and q3o_runs); do not delete. Valid partial sub-results are preserved by design (`score_and_collect` docstring). `run_failures.jsonl` is **overwritten** each run (`:373-375`) while `scoring_failures.jsonl` appends (`:89-94`); copy `run_failures.jsonl` into a per-run file (with run_id) before retrying so the failure ledger isn't lost. `scoring_failures.jsonl` may contain stale entries from previous runs — treat as history only.
> - `collect_scores.py` refuses to overwrite existing non-empty tables with an empty projection (`:585-587`) and writes atomically; partial `candidate_rows` for a subset will overwrite the full-public projection (fine for v1.4 as it builds incrementally, but run it only after valid `per_song`; use `--out-root` per stage if you want to keep snapshots).
> - `--merge-existing` is v1.3 baggage: forbid in v1.4 (§P0-2).
> - After a Q3O-only run: merge requires a full five-metric `score_and_collect` run (cached 4-metric rows + q3o); the merged `per_song.jsonl` is rewritten in place and `q3o.json` receipts are copied. Keep a copy of the pre-merge 4-metric per_song for diagnosis.
> - Resume after partial Q3O: q3o_runs/B/per_song.jsonl and receipts must persist; if a partial run lost the last batch, re-run the same input — expect cache hits for completed identities. Validate count and `invalid_score_count == 0`.
> - Staleness: `per_song` mtime check plus receipt-hash check in evaluator are the guard against reusing old audio; never overwrite audio.flac, never reuse a score for a changed `audio_sha256`. `collect_scores` checks per-row `audio_sha256 == audio_manifest` and cross-checks `gen flac` (`collect_scores.py:214-225`). A changed adapter config changes `candidate_dir_sha256`/input identity → forces new receipt.
> - The adapter (`eval_views/B/...`) hardlinks `audio.flac` etc. and rewrites only config/result copies. If `build_adapter` is re-run after config changes, old receipts must not be accepted: input hashes/workflow must detect the change (check receipt's input hash/`candidate_dir_sha256`).

> **P1: small but dangerous**
> - `state root`: supervisor passes `self.wsb_state` (`$STATE/wsb`) — using `$STATE` directly finds no candidates and reports `no_completed_candidates`.
> - `evaluation_inputs_B.jsonl` `path` is relative to its own directory (`build_eval_inputs.py:60`) — don't move the JSONL alone; don't copy absolute-only paths.
> - `--mode standard` requires 384 complete; early scoring must use `--mode shard` (H did). `--mode shard` output has no official selection — v1.4 selection is `collect_scores.py`.
> - `score_and_collect` requires `--arms B` and mode file forces B; passing `A` raises (`:165-180`). `YUE2_CAMPAIGN_MODE_FILE` must be `$STATE/campaign_mode.json` (exists).
> - `--timeout` default 12h (`:148`); supervisor uses `YUE2_SCORE_TIMEOUT_S` default 6h (`full_campaign_supervisor.py:946`). With Q3O in the same call, 6h may be enough for a subset but not for 384; prefer 4-metric incremental calls with timeout 6h, and Q3O in a separate long-timeout invocation.
> - Env ordering: `env_v14.sh` requires `$YUE2_PYTHON` executable and refuses old `LD_LIBRARY_PATH` (`env_v14.sh:75,64-66`). Source the ROCm activate script first. `score_and_collect` builds child env by copying `os.environ` and deleting LD_LIBRARY_PATH etc.; ensure `PATH`, `WSB_KEY_PYTHON`, `Q3O_*`, `YUE2_ASR_BACKEND` survive `child_env()` (supervisor uses its own env; set them before launching supervisor).
> - `collect_scores.py` uses `Q/protocol/wsb_slots.csv` 768 rows and loops both A and B; v1.4 B-only output should use `wsb_slots_B_384.csv` (or at least always emit A-only empty rows). Coverage rows for A will say PARTIAL/0; that's fine, but final validators must count only B (`validate_public_B.py:91-114`). Verify no extra A artifacts are written to D root.
> - Sensitive outputs: `per_song.jsonl`/receipts contain raw transcripts (forbidden in public projections; `validate_public_B.py:20-21,37-45` rejects). Never copy receipts to public `D/evidence/scoring`; keep only sanitized tables there; use `redact_public_evidence.py` policy.
> - `finalize_wsb_candidate.py` has hardcoded base/delta/VAE hashes (lines 20-26) and GENERATION config; these are unchanged from H and still correct for v1.4, but its env-dependent parts (`SGLANG_REPO`, `MODEL_ROOT`, `YUE2_TOKENIZER_DIR`) must point to the v1.4 paths; it imports `artifact_storage` from `WSB_EVAL_ROOT` (`:388-391`) — so the evaluator must exist before finalizing any candidate. Check the QA order: evaluator rebuild before generation finalization.
> - `run_wsb_full.py` requires `$WSB_STATE/inputs/reproduction_manifest.jsonl` (sha 859e5225…) and `upstream_song.json`; the vars default in env_v14 to `$STATE/inputs/...`; state-v14 currently has `inputs/` (we saw empty?). Verify before generation.
> - Do not write outputs into `Q/evidence/scoring` (shared 1.3 evidence). v1.4 root only (`Q/execution-v1.4/.../evidence/scoring`). `score_and_collect.py:377` does this for non-v1.2 once Q is fixed.

---

## 5. Question 5 — prioritized checklist and runtime

### 5.1 P0 checklist (in order; each gate before the next)

| # | action | owner | acceptance | est. |
|---|---|---|---|---|
| 1 | Fix D-script path root; add v1.4 campaign/evaluator gates; kill `--merge-existing`; positive 1.4 checks in `recompute_public_B`/`validate_public_B` | d-scaffold + lead | `--help` paths correct; any 1.3 row rejected; a fixture test passes | 1–2 h |
| 2 | Wait for the priority assets; verify WildSongBench tarball sha; extract pristine; run rebuild (all GATE-OK) | lead/eval | `BUILD-OK`; 7 gate hashes match | 20–40 min (CPU; can overlap downloads) |
| 3 | Download 3.12.11/3.10.18 standalone; install uv; run `setup_evaluator_env_rocm.sh`; build key venv; add pyarrow/multiprocess if missing; run verify + maps + pip check | lead/eval | 3 venvs correct Python/torch; `rocm_torch_override` receipts PASS | 30–60 min (pip download ~1–2 GB) |
| 4 | Asset lock: 175/175 present, size/SHA verified; wire ASR/Q3O dirs to `evaluation_assets.json` paths (hardlink) | assets-fetcher + lead | 175/175; 150 4-metric + 24 Q3O verified; 83 GB accounted | 15–30 min after downloads |
| 5 | PER backend decision: optional bounded native-vLLM isolation probe; else freeze `transformers-rocm-fallback`; export `YUE2_ASR_BACKEND`; confirm `WSB_ROCM_ASR_BATCH=1` | lead | one backend recorded in `evaluator_identity.json`; `NATIVE_PER` honest | 30 min–2 h |
| 6 | After first successfully generated pair: P2 closed loop (2 candidates, 4 metrics + Q3O) in staging root | lead | 8 ASR repeats, 10 values, 1 selection, receipts; 24GB receipt | ~45–90 min |
| 7 | Q3O capacity probe (360 s signal; one real long song); freeze `Q3O_*`; implement disk-hybrid changes | vram-24gb + lead | fits without OOM/swap; full-length frames; deterministic replay; `CAPACITY_POLICY_24GB.json` | 2–4 h + implementation |
| 8 | Wire incremental scoring; verify receipt cache + same-set determinism; run 4 metrics through the queue while generating | lead | 0 missing after batch; retry safe | continuous, ~45–55 h |
| 9 | Q3O pass (batched); merge; five-metric validation; 1920/960 | lead | 384 valid Q3O or PENDING evidence | 16–51 h |
| 10 | final `collect_scores` + `b_only_report` + `recompute_public_B` + `validate_public_B` + bootstrap | lead | 384/1536/1920/192/960; 0 errors | 0.5–1 h |

### 5.2 Runtime estimates (H-based; overwrite after first 2 real candidates)

**H observed** (W7900D 48 GB, from `execution-v1.2/EVAL_READINESS.json:52-74`, `EVAL_READINESS.md:35-48`):
- PER ~240 s for 2 candidates incl. load → ~120 s/candidate; SongBench 281 s + 243 s → ~245 s/candidate; MuQ-MuLan 28 s / 2; AllMusicCaps 105 s / 2 incl load; Q3O load 52 s, ~60 s/song, ~60 s asset hash verify.
- Per candidate (after model loads): ~120 + 245 + 14 + 50 + 60 ≈ 490 s ≈ 8.2 min. 384 → ~52 h serial; H's own estimate ~48 h for B scoring (`EVAL_READINESS.json:86-90`).

**v1.4 projection** (24 GB; recompute from first measurements):

| phase | H basis | v1.4 estimate | notes |
|---|---|---|---|
| 4-metric scoring (384) | ~429 s/cand without Q3O | **45–55 h** | PER/SongBench dominate; model loads amortised per batch; same or slightly slower on 24 GB |
| Q3O (384) | 65 s median/song (H 48 GB) | **16–26 h optimistic / 32–51 h pessimistic** | 2.57× stream bytes; measure before committing |
| generation (384) | H ~390–430 s/cand | ~42–48 h | from H v1.3; on 7900 XTX may differ — use first real |
| evaluator env + assets | — | 1.5–3 h | can overlap download |
| Q3O probes + implementation | — | 0.5–1 day | before Q3O formal |
| **serial total** | H est. ~93–95 h | **~100–155 h if Q3O passes; ~70–90 h for 4-metric-only** | one GPU mutex, one request at a time |

- CPU-side work (asset hashing, projections, bootstrap, report) can overlap GPU work and is excluded from the serial sum.
- Refresh ETA after the first 2-candidate closure (4-metric actuals) and after the first real Q3O song; record n, interval, timestamp as required by mission §8.1.
- If deadline pressure: deliver 384 generations + 4 metrics (1536 ASR repeats, 1536 metric values) and mark Q3O PENDING (then coverage = 1536/1920 → 80 % of candidate values; selected 768/960 minus Q3O) — this is an allowed, honest partial per mission §10.

### 5.3 Minimal smoke sequence once assets are in place (suggested order)

1. Build evaluator → verify `--help`. 2. Run `wsb_eval.py` environment check on one metric (or the first scoring will write the receipt). 3. After any one completed candidate exists: `score_and_collect --metrics per` only (fast, proves PER path, 4 repeats). 4. Add `songbench` → then `mulan,allmusiccaps` → then Q3O. Each step writes receipts; stop and inspect on any non-zero exit.
5. Run the same input twice and diff `per_song.jsonl` (bit-identical). 6. Add a new candidate and check old PER values unchanged. 7. Then enable the supervisor's incremental scoring.

---

## 6. Open questions for the lead (need a decision before freeze)

1. **PER backend.** Is the native vLLM qualification time-boxed and owned? If not, declare `transformers-rocm-fallback` now (the only path supported by the frozen evaluator on ROCm). It must be decided before the first ASR row.
2. **Q3O implementation owner.** The disk-backed hybrid changes are non-trivial (`meta` load + safetensors mmap + `StreamedMoe`); assign to vram-24gb-engineer alongside the 24 GB generator work. Until implemented, the only safe Q3O status is PENDING.
3. **Q3O reserve target.** Proposed starting point `Q3O_RESERVE_GIB=4.0` + derived K (11–13), optionally `Q3O_MAX_RESIDENT_LAYERS=12`. Freeze after P5 probe.
4. **24 GB receipt sink.** Proposed `$WSB_STATE/scores/…` per-run receipts + `D/evidence/scoring/q3o_24gb_receipts.jsonl`; the schema is in `DRAFT_CAPACITY_POLICY_24GB.json:59-86`. Who writes it (score_and_collect hook or post-processor)?
5. **Path-root fix ownership** (§P0-1) — it blocks every scoring invocation; do it before anyone runs `score_and_collect.py` from D.

---

## Appendix A — supporting artefacts written by this scout

All in `$YUE2_ROOT/ops/eval_scout/` (scout scratch only; never published):

- `q3o_math.py` — computes the Q3O placement table for any `--free-gib`/`--free-bytes` from the locked config; run it after the `mem_get_info` probe.
- `bundle_asset_gap.py` + `bundle_asset_gap.json` — measured 175-file asset lock gap (105 present / 70 missing, 77.44 GiB).
- `wsb_inspect/wsb_metrics/` — pristine extract read from the tarball; `wsb_eval_rocm_inspect/` — scout rebuild produced by the real rebuild script (all gates OK).
- `verify_q3o_receipts.py` — Q3O sub_scores invariants validator (tested on H: 76 rows, 0 errors).
- `eval_scout_evidence.md` — read-only evidence notes (file:line quotes).
- Read-only sources: `Q/scripts/*`, `Q/patches/evaluator/*`, `H/INSTALLATION_GUIDE.md`, `H/ENVIRONMENT_RESTORATION.md`, `H/EVAL_READINESS.json`, `Q/environment/RECONSTRUCTION.md`, `Q/execution-v1.2/EVAL_READINESS.md`, `D/DRAFT_PREREGISTRATION_WSL2.json`, `D/design/DRAFT_CAPACITY_POLICY_24GB.json`, `D/env_v14.sh`.

## Appendix B — exact H numbers used for Q3O projection (76 Q3O records)

From `H/metric_results_B.jsonl` Q3O `sub_scores` (computed 2026-12-25): n=76; seconds min 23.565 / median 65.331 / max 98.508; generated_tokens min 111 / median 332.5 / max 554; prompt_tokens min 1576 / median 3894.5 / max 5542; tok_per_s min 4.21 / median 5.15 / max 5.62; vram_peak_alloc_gib min 43.1 / median 44.005 / max 44.65; audio_seconds min 66.4 / median 232.64 / max 344.32. All `engine_variant` = `ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID`. Weight stats: weight_sum 10–35, overall_0_1 0.7–1.0, invalid_score_count 0.

