# B01 — Full Frozen Evidence Verification & Integrity Report (RC7.3-B)

**Date:** 2026-12-03 (original W7900 host, same physical device as the RC7.1/RC7.2 campaigns)
**Gate:** G01 precursor — full 83,390-entry re-hash of the exact original RC7.2 freeze manifest.

## 1. Objective and method

RC7.3-A delivered a strict CPU verifier (`scripts/rc73_verify_frozen.py`, v1) and 10 synthetic unit
tests, but could not execute the full byte verification on its host (`BLOCKED_RAW_STORAGE`). This
session runs it on the original evidence host:

```bash
git show 1cf5837fdc37742e34bd3288a1b8ac7515cfc43d:reports/w7900_rc7_2/00_FROZEN_EVIDENCE_MANIFEST.json \
    > /tmp/rc72-frozen-manifest.json
python3 scripts/rc73_verify_frozen.py /tmp/rc72-frozen-manifest.json   # v1, run twice
python3 scripts/rc73_verify_frozen_v2.py /tmp/rc72-frozen-manifest.json  # v2 canonical
```

The verification baseline is the **original freeze manifest** (Git blob
`2b97224aee8748c324780cce70d6e5530b5eaef8`, 17,339,405 bytes, re-verified from commit `1cf5837`),
not a newly generated manifest. All 14 protected roots exist on this host (78.69GB). The evidence
tree is read-only to this session; all report outputs were written outside protected roots.

## 2. Canonical v1 results (RC7.3-A tool, preserved)

| Run | Verified | Modified | Missing | Error | Note |
|---|---:|---:|---:|---:|---|
| v1 run 1 | 83,380 | 0 | 0 | 10 | 9 in-tree symlinks + root-13 identity race |
| v1 run 2 | 83,380 | 0 | 0 | 10 | same 9 symlinks; race moved to a different entry |

Both runs exited 1. **Zero modified, zero missing, zero hash mismatches** — every discrepancy is an
`error` classification, root-caused below, not evidence damage.

## 3. Root cause A — 9 in-tree symlink entries (deterministic)

The RC7.2 freeze tool hashed **through** symlinks, so for 9 entries the manifest records the
*target* content size+SHA256 while the on-tree entry is a symlink. v1 refuses any symlink
traversal, producing permanent `error` rows. The 9 entries (all under
`/data/yue2/rc71/fresh-ws`):

| Entry | Link target | Resolved |
|---|---|---|
| `environments/generation-rc7/bin/python` | `python3.12` | `/usr/bin/python3.12` |
| `environments/generation-rc7/bin/python3` | `python3.12` | `/usr/bin/python3.12` |
| `environments/generation-rc7/bin/python3.12` | `/usr/bin/python3.12` | `/usr/bin/python3.12` |
| `environments/generation-rc7/lib/libamdhip64.so` | `…/_rocm_sdk_core/lib/libamdhip64.so.7` | in-root |
| `environments/generation-rc7/lib/librocm_smi64.so` | `…/_rocm_smi64/lib/librocm_smi64.so.1` | in-root |
| `upstream/sglang-rc7/.dockerignore` | `.gitignore` | in-root |
| `upstream/sglang-rc7/sgl-model-gateway/LICENSE` | `../LICENSE` | in-root |
| `upstream/sglang/.dockerignore` | `.gitignore` | in-root |
| `upstream/sglang/sgl-model-gateway/LICENSE` | `../LICENSE` | in-root |

**All 9 resolved targets match the pinned size+SHA256 exactly.** Residual limitation: the
historical manifest does not record link targets, therefore link-identity itself is not provable
from the manifest — disclosed here, never silently assumed. Allocated entries 83,390 vs unique
physical files **83,382** (8 alias relations: 3 venv-python links → one external binary, 2 `.so`
links, 2 `.dockerignore` links, 2 gateway-`LICENSE` links).

## 4. Root cause B — NFS metadata race false positives (non-deterministic)

Different entries per run (root-13 tarball, `wsb_170_r1`, `wsb_158_r0`) raised
`file changed during verification`. Captured stat tuples prove the cause: **only `st_ctime_ns`
changes** across the read (e.g. `wsb_148_r1`: `1796262021884705414 → 1796262062205443663`, both
2026-12-02 values), while `st_dev/st_ino/st_size/st_mtime_ns` are identical throughout. The NFS
server touches ctime as an atime-update side effect; the client attribute cache then serves the
pre-read ctime to the pre-stat while the post-read stat reflects the touched ctime. Every raced
file re-verifies standalone with hash equality; content is untouched.

## 5. Versioned successor tool (v2) and canonical B01 result

`scripts/rc73_verify_frozen_v2.py` (new RC7.3-B versioned tool, v1 preserved untouched):
symlink entries verified at resolved target per the original manifest semantics and disclosed;
mandatory identity `(st_dev, st_ino, st_size, st_mtime_ns)` kept as race guard; ctime-only drift
recorded as advisory; bounded OSError retry; unique-physical-file dedup. 15/15 unit tests pass
(`tests/test_rc73_verify_frozen_v2.py`, including tamper/missing/escape/duplicate-key/symlink
mismatch/race-simulation/retry-simulation negative controls).

**Canonical v2 run (exit 0):**

| Allocated | Verified | Modified | Missing | Error | Verdict |
|---:|---:|---:|---:|---:|---|
| 83,390 | **83,390** (83,381 regular + 9 symlink) | 0 | 0 | 0 | **PASS** |

One advisory ctime-drift event and zero retries in the canonical run. The original evidence tree
was not modified at any point (all outputs written under `/data/yue2/rc73/` and the repo worktree).

## 6. Conclusion

- RC7.3-A's `A01 BLOCKED_RAW_STORAGE` gap is closed on the original host: **83,390/83,390 entries
  content-verified under the new full-hash contract; 0 modified / 0 missing / 0 error.**
- The RC7.2-era rehash (80,074 full + 5% sample) is superseded by this complete rehash; the
  historical record itself is preserved in `runs/w7900_rc7_2/08_FROZEN_EVIDENCE_FINAL_VERIFICATION.json`.
- G01 full-evidence-integrity predicate is satisfied by the v2 canonical result with the two
  disclosed storage/tooling contract findings above; the gate ledger (B10) records this derivation.
