# RC7.4-Y — WildSongBench Dataset Recovery RCA

## Verdict

`EXACT_CONTENT_RECOVERED` at full revision `e361b85a8d7365d3079fa9647641a87ce3c8c5b5`.

## Root cause of the historical "dataset unavailable" conclusion

The prior recovery queried the Hugging Face **Model** API:

```
/api/models/m-a-p/WildSongBench        -> 404
```

WildSongBench is a **Dataset**. The correct endpoint is:

```
/api/datasets/m-a-p/WildSongBench      -> 200
```

A 404 from the Model API proves nothing about dataset availability. The
dataset repository is public, not gated, and contains the complete 192-prompt
roster, the exact reproduction manifest, reference scores, and the official
evaluator tarball `evaluation/wsb_metrics.tar.gz`.

## Recovered identities (SHA-256)

| asset | sha256 |
|---|---|
| `prompts.jsonl` | `1b554a824eba8e02eabe02299e48ed2215764931b8f05535cf8c6d250ddf8326` |
| `benchmark/reproduction_manifest.jsonl` | `859e5225d319912efb64d587d1d5eb6cf0abc9fb162cc3d5f02d1688cff2edc0` |
| `evaluation/wsb_metrics.tar.gz` | `bd550b36f1fc43cad3254a9897dd3a078e50c4eb9e8d4f295ac4b5e81d1fc4fd` |
| entire bundle `release.json` (frozen code manifest, 104 files) | verified in place |

`prompts_sha256` and `reproduction_manifest_sha256` match the historical
contract recorded before the loss (`1b554a82…`, `859e5225…`), and the
evaluator tarball matches the historical `wsb_metrics_tar_sha256 =
bd550b36…`. This is byte-exact content recovery, not a mirror or a
reconstruction.

## Verification

* 192 prompt records; 192 reproduction-manifest rows; prompt indices 0..191
  in order.
* Language roster: 98 English / 94 Chinese, matching the dataset card.
* Seeds: `seed(j) = [831001, 831019][j] + prompt_index` for all 192 prompts.
* Every file is re-hashed from the NFS-backed persistent copy
  (`/workspace/rc74y_evidence/dataset/`) in the restore drill.

## Storage

* Persistent copy: `/workspace/rc74y_evidence/dataset/` (NFSv4.1) with
  `prompts.jsonl`, `reproduction_manifest.jsonl`, `SHA256SUMS`, `README.md`,
  `evaluation_wsb_metrics.tar.gz`.
* Working copy: `/data/yue2/datasets/WildSongBench/` (ephemeral overlay,
  reproducible from the persistent copy and the pinned public revision).
* Restore drill entry: `RESTORE_DRILL_RESULTS.json` — 104/104 code files
  verified from the NFS copy after a fresh extraction.

## Prohibitions honored

No prompt was generated or substituted. No historical audio is used as a
current pilot candidate. Historical audio is used only as an evaluator
control.
