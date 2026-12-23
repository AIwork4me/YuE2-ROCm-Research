# Retrospective redaction change log (PR #55 public files)

Historical PR #55 data commit `bda1543647f9e0aa5627c508afabadb2cbb0e663`
published machine-local absolute paths and a full NFS mount line in
`evidence/phase0/environment.json`,
`evidence/phase0/nfs_validation.json` and
`evidence/manifests/NFS_RAW_ARCHIVE.json`, plus local path defaults in
serve/kernel metadata. No credentials, accounts or hardware serial IDs were
present.

Changes in this qualification commit (numeric claims and referenced fields
preserved):
- `evidence/phase0/environment.json`: removed `workspace_mount`,
  `nfs_persistent_dir`; added `volume_alias`, `archive_root_alias`,
  `volume_free_bytes_at_capture`, `redaction_note`. `gpu_gcn_arch` and
  `torch` pointers used by CLAIMS remain unchanged.
- `evidence/phase0/nfs_validation.json`: removed `nfs_mount`,
  `persistent_root`; renamed `free_bytes` to `volume_free_bytes_at_capture`;
  `roundtrip_sha256_match` unchanged.
- `evidence/manifests/NFS_RAW_ARCHIVE.json`: removed `nfs_mount`,
  `persistent_root`; anonymous aliases added; restricted/traces relative
  paths and hashes unchanged.
- `evidence/phase0/serve_config_{bf16,int8}.json`,
  `evidence/kernel/trace_meta_{bf16,int8}.json`,
  `evidence/phase0/memory_baseline.json`, `QUICKSTART.md`,
  `blog/METHODOLOGY.md`: machine paths/card id replaced by logical aliases or
  dynamic device discovery; all numeric fields and claims unchanged.
- Old scripts with hard-coded local default paths now use environment
  variables/relative defaults; `scripts/archive_raw_manifest.py` rewritten to
  publish only anonymous aliases, bytes, hashes and verification reasons.
- Old package SHA-256 manifests regenerated excluding `qualification-v1.1/`
  and themselves; Q has its own manifest.

Residual history risk (requires owner decision, not Git history rewrite):
the original files and earlier drafts remain in public Git commit history and
possible forks/caches, including the historical NFS mount line and local
paths. This change only remediates the current tree. No credentials or
private keys were found; if the organization treats internal volume/PVC/DNS
names as sensitive, owner must decide whether to request history purge.
