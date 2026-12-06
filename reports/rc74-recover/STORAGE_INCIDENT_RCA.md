# STORAGE_INCIDENT_RCA — `/data` loss between 2026-12-05 sessions

**Status: root cause established at the host-visibility level; storage-provider
evidence is unavailable from inside the container.**

## 1. What happened

- Prior session (2026-12-05T00:30Z–02:30Z) executed every GPU experiment under
  `/data/yue2` and completed a continuation session at 13:12Z.
- The next session (13:12Z onward) found `/data` containing only
  `yue2/overnight/rc74-perf2-cause2-rc807r1/integration/WORKER_CONCURRENCY_RESULTS.json`
  (mtime 13:13:30Z, i.e. created at container start), and nothing else.
- The current session (23:20Z) finds the same tiny file and a fresh empty
  directory tree under `/data`.

## 2. Evidence collected

| Check | Observation |
|---|---|
| `findmnt` / `/proc/self/mountinfo` | **no mount for `/data`**; `/workspace` is the only non-root mount |
| `stat -f /data` | `overlayfs` — the container root filesystem |
| `stat -f /workspace` | `nfs4` from `nfs-ws-18.amd-oneclick-storage…:/disk0/pvc-…` (25 GB, 98% used) |
| `/data/yue2/.../WORKER_CONCURRENCY_RESULTS.json` | mtime = container start 13:13:30Z; inode 35134923; part of the image layer |
| GPU identity | `rocm-smi --showuniqueid` = `0xb06d0be3ca5604d6`, **same physical card** as the historical receipt `GPU-b06d0be3ca5604d6` |
| Hostname | new container hostname; same GPU, same 128-thread EPYC class, 503 GiB RAM |
| Network | huggingface.co, codeload.github.com, repo.amd.com reachable |

## 3. Root cause classification

- **MOUNT_MISSING** for the prior `/data` volume: the current container has no
  such mount entry.
- **VOLUME_UNAVAILABLE** from this host: the prior underlying volume is not
  attached and no snapshot/restore interface is exposed to the container.
- **CONFIRMED_DATA_LOSS** for everything written to `/data` after the image
  layer was created: overlayfs upper-layer data is container-local. The small
  surviving file is in a lower image layer (baked into the image), which is why
  exactly that one file survived.
- **HOST_CHANGED: NOT SUPPORTED** — the GPU unique ID matches the prior
  receipt. The hostname/container changed, not the physical GPU.
- **ACCESS_DENIED: NOT SUPPORTED** — no permission error; the path exists but
  the volume is not mounted.
- No evidence exists to claim permanent provider-side destruction. The correct
  statement is: *unavailable from the current container; no snapshot interface
  visible.*

## 4. Impact

| Asset | Status |
|---|---|
| YuE2-3B / VAE weights | re-acquired at pinned revisions, SHA-256 exact |
| SGLang runtime tree (`e14af062f2`) | not locatable; reconstructed new identity (PR5 base + patches) |
| A0/B3 raw GPU traces, F02 receipts, raw A/B per-request dirs | CONFIRMED_DATA_LOSS |
| SONG 22 attempt dirs | SUMMARY_ONLY (committed report survives) |
| Frozen evaluator bundle (`wsb_metrics`) + WildSongBench dataset | BLOCKED_MISSING_SOURCE (HF 404, no GitHub repo, absent locally) |
| armA campaign tar (7.2 GB) | survived on `/workspace`; SHA-256 equals owner receipt |
| armB 384 WAVs (16 GB) | survived on `/workspace`; per-file SHA-256 manifest generated |

## 5. Actions taken / not taken

Taken:
- Read-only inventory; no device initialization or formatting.
- Re-download at the exact historical revisions; content hashes verified
  (`1d55c42c…e59e9` model, `b6d28362…5044` VAE).
- Rebuilt a runnable environment on the ephemeral `/data` with a frozen patch,
  dependency lock, and manifests small enough to commit to `/workspace`.
- Ran fresh-process / fresh-workspace / checkpoint recovery drills
  (`PERSISTENCE_QUALIFICATION.json`).

Deliberately not taken:
- No format/init of unknown devices; no deletion of original directories.
- No search of unauthorized user storage; no paid infrastructure changes.
- No claim that re-downloading a same-named model restored the historical file
  instance; the status is *exact content identity, new custody*.

## 6. Prevention

1. `/data` is **not** persistent on this platform. All authoritative artifacts
   must be small and committed to `/workspace` git, or re-derivable from pinned
   sources with hashes in the manifest.
2. Large immutable assets (model, VAE) are stored by content hash + official
   revision; recovery is a re-download, not a backup restore.
3. The NFS `/workspace` is 98% full (585 MB free); it cannot host a second
   7 GB model copy. Free space or expand the PVC before any large evidence
   transfer.
4. Every long experiment writes an atomic receipt and is resumable (P4 drill).

## 7. Remaining unknowns

- Whether the platform retains a snapshot of the prior volume (no interface
  visible from inside the container).
- Whether `m-a-p/WildSongBench` was made private, renamed, or removed; both
  huggingface.co and hf-mirror.com return 404 and no GitHub mirror exists.
