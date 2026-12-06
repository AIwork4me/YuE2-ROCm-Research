# RC7.4-Y Disaster Recovery Runbook

## Assets and recovery source
* Dataset tar/prompts/manifest: `/workspace/rc74y_evidence/dataset/` (NFS) and
  `m-a-p/WildSongBench@e361b85a…`.
* Evaluator tarball: `evaluation_wsb_metrics.tar.gz` in the same NFS directory,
  SHA `bd550b36…`.
* Weights: pinned public HF revisions in `assets.lock.json`; re-download with
  SHA verification.
* Runtime: SGLang base tar + `patches/rc74safe-0001…`; evaluator patches
  0006/0007/0009/0010/0011.

## P1 fresh process
Re-run any metric with the venv + LD_LIBRARY_PATH; receipts are reusable.

## P2 new working directory / environment
1. Extract the tarball to a new directory.
2. `scripts/rc74y_build_evaluator.sh <pristine> <dest>` applies and gates all
   patches.
3. Reinstall venvs from the frozen locks; substitute ROCm torch.
4. `place_assets.py` verifies 175/175 assets.
5. `wsb_eval.py prepare`/score re-verifies every hash and env pin.

## P3 new container/session
Requires external permission (not available this session); P1/P2 are proven,
P3 is not claimed.

## Evaluator-by-evaluator replay
SongBench, PER, MuLan, AllMusicCaps and Q3O each have their own receipts and
can be replayed independently; Q3O needs the key venv and hybrid placement.

## Failure handling
Never delete partial/quarantined evidence. Publication is no-clobber; on NFS a
two-phase commit marker must be verified. Failed rounds get new run IDs.
