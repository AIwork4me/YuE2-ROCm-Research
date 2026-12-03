# RC800–RC803 — Research closure governance and audit

Date: 2026-12-03. Scope: repository-side CPU/metadata audit; no GPU work, no change to active research branches or historical evidence. This is a review package, not an independent qualification or a merge approval.

## Executive disposition

- RC800: PARTIAL — default-branch README correction delivered on this governance branch; live-document references on the research tip inventoried for integration; all-ref exhaustive scan pending.
- RC801: AUDIT_COMPLETE / INTEGRATION_REVIEW_PENDING — all 16 pre-existing open PRs mapped by exact head/base and ancestry; #8 semantic equivalence and main-only integration review remain.
- RC802: ROOT_CAUSE_CONFIRMED / SUCCESSOR_CI_PASS — both historical failures diagnosed from original Actions logs; successor source and exact-head CI inspected. Historical red checks remain red; no new execution of the historical test environments.
- RC803: PARTIAL / BLOCKED_OWNER_RIGHTS_DISPOSITION — current-tree metadata and recorded scanner evidence reviewed; five historical restricted-content findings remain unresolved; a fresh full-history and licensed-ground-truth scan is not established.

Source main: ba99c4d046304f8dca2ca13c28eac507429bab52.
Research integration starting point (PR #23): 5d59f5b3d969eb57ea74da7d949dd088d6755836.
Repository ID 1414197760; canonical name AIwork4me/YuE2-ROCm-Research; default branch main; public at inspection.
All 16 source PRs were open and draft. RC7.3-B has no separately verified remote branch at inspection; local work/lease state must be reconciled with its operator before integration.

## RC800 — Rename and reference consistency

The old names YuE2-SGLang-ROCm and YuE2-ROCm must not be used as live repository URLs; the latter may become a separate product repository. GitHub redirects are not durable evidence identities after reuse of an old repository name.

Directly inspected active entry points at the pinned main and #23 trees:

| Path | main legacy owner/repo occurrences | #23 legacy owner/repo occurrences |
|---|---:|---:|
| README.md | 16 | 17 |
| docs/QUICKSTART.md | absent | 1 |
| docs/QUICKSTART_W7900.md | 0 | 0 |
| docs/ROCM_INSTALLATION.md | 0 | 0 |
| docs/BENCHMARK_REPRODUCTION.md | 0 | 0 |
| docs/COMPATIBILITY_MATRIX.md | 0 | 0 |
| docs/KNOWN_LIMITATIONS.md | 0 | 0 |
| docs/VERSION_MATRIX.md | absent | 0 |
| docs/PYTORCH_API.md | absent | 0 |
| docs/SGLANG_API.md | absent | 0 |

Main workflow had no legacy owner/repo occurrences. Main README is updated on this branch: current research identity, links, historical-snapshot framing, draft evidence index and rights boundary. The #23 README and Quickstart also each contain one old clone-directory command; their changes belong to RC805 integration, not an edit of an active research branch.

For RC805, use the canonical URL https://github.com/AIwork4me/YuE2-ROCm-Research and clone directory YuE2-ROCm-Research in active docs. Review every tracked active script/config/workflow and PR body; preserve historical records and literal experiment identifiers, not blanket search-and-replace across evidence. On the W7900 host, verify git remote -v and current repo ID before any remote URL change, and coordinate with active jobs. Run a scoped git grep for old owner/repo strings after integration, document historical exceptions, and verify all commit-pinned links. No local remotes were modified here.

## RC801 — Complete open-PR topology audit

Exact source-head checks were retrieved from GitHub. All checks below refer to the PR head, not a hypothetical merge commit. 'Ancestor' means commit ancestry only, not semantic completeness or merge acceptance.

| PR | Head | Base SHA (prefix) | Checks success/total | Relationship to #23 tip | Disposition |
|---|---|---|---:|---|---|
| #8 | 9a230d55481e50587b8c7e5a48ac401e8304b8c3 | fdfc0acc | 1/1 | diverged, 3 unique commits | HOLD: semantic parity audit |
| #9 | cdff9312dd6cd7d5f81890c65a62b84b31377491 | fdfc0acc | 1/1 | ancestor | preserve via integration |
| #10 | 87561253fe2d7ec1568a0fc3b9df5dcf39e8f118 | 8c242bae | 1/1 | ancestor | preserve via integration |
| #11 | 4d9f4a2d70ade369a2263961244d24ae20cc6c54 | 87561253 | 2/2 | ancestor | preserve via integration |
| #12 | aa3f34f5ee88f976bba298c2c6a332516b492520 | 4d9f4a2d | 2/2 | ancestor | preserve via integration |
| #13 | f7fda39f132ff32e2914d68adc0aedf67e2af0c3 | cdff9312 | 0/1 | ancestor | historical FAIL; successor fix verified in scope |
| #14 | fee027d5a27c30536ed001c136fa774745b28d32 | f7fda39f | 1/1 | ancestor | preserve via integration |
| #15 | 66b5a13a368ba63f9244e938782bba567eb860b9 | f7fda39f | 1/1 | ancestor | preserve via integration |
| #16 | 48d1cb64fa2b4653ee40606a8dfbe3593c5b0b6f | 66b5a13a | 2/2 | ancestor | preserve via integration |
| #17 | 16f2504cbc6aaae92276e2bc03c83836fb78d2d2 | 48d1cb64 | 2/2 | ancestor | preserve via integration |
| #18 | 6f1b7f7631a9b1d3775d35ed5780ba6fb6c942fe | 16f2504c | 2/2 | ancestor | preserve via integration |
| #19 | 57e81c2ccb664a4a5eedf9a9526d0709647ba9aa | 6f1b7f76 | 4/4 | ancestor | preserve via integration |
| #20 | 54072b1ca71d0210dc40c12d8350ffbe6a613746 | 57e81c2c | 2/4 | ancestor | historical FAIL; current-tree redaction verified in scope |
| #21 | 14c73242d84925d32ab592d4b0ac6afac2e638cc | 54072b1c | 4/4 | ancestor | retain performance scope |
| #22 | 1cf5837fdc37742e34bd3288a1b8ac7515cfc43d | 14c73242 | 4/4 | ancestor | preserve frozen RC7.2 |
| #23 | 5d59f5b3d969eb57ea74da7d949dd088d6755836 | 1cf5837f | 2/2 | identical | integration starting point; not release approval |

14 ancestor heads, 1 identical, 1 diverged; 14 PRs all their returned checks success, 2 with failures. No PR has been closed, merged, retargeted or marked ready by this audit.

### #8 unique changes: file-level reconciliation

Three unique commits: 35d9a55603bcb8f7b636e42f1a3be0798806b341 (journal/partial evidence/PER claims), 46c6856412e4177f2373543b2d13ff2aa000a8e2 (redaction), 9a230d55481e50587b8c7e5a48ac401e8304b8c3 (causality and disclosure).

All 11 changed paths compared by Git blob identity against #23:

| Path | State at #23 | Required disposition |
|---|---|---|
| README.md | changed | retain newer claims with explicit evaluator arms |
| docs/KNOWN_LIMITATIONS.md | changed | reconcile limitations, no blind cherry-pick |
| docs/RESULTS.md | changed | retain newer scoped PER findings |
| evidence/publication/armA_pilot/per_song.jsonl | byte-identical | preserve |
| reports/publication/05_PER_ROOT_CAUSE.md | byte-identical | preserve |
| reports/publication/09_LICENSE_AND_ATTRIBUTION.md | changed | rights review, preserve redaction |
| reports/publication/09_SECURITY_AUDIT.md | changed | retain latest scope, not history-clearance claim |
| reports/publication/CPU_ONLY_REMEDIATION_20261115.md | absent | preserve by pinned #8 link; consider rights-reviewed report copy/index |
| reports/publication/RELEASE_GATE_LEDGER.json | changed | preserve historical verdicts; reconcile via successor ledger |
| scripts/run_wsb_torch.py | changed | compare guarantees, verify new lifecycle |
| tests/test_wsb_torch_resume.py | changed | verify coverage; old tests not all retained by name |

2 byte-identical, 8 differing, 1 absent. Source inspection confirms successor has durable locked/fsync append, torn-tail quarantine, rejection of invalid interior records, last-status handling, verified artifact recovery (resume_verified_candidate), symlink candidate rejection, worker quarantine renames and source provenance. Four corresponding journal tests are visible. This supports substantial functional overlap, but does not prove all old fault-injection guarantees (unique names, no recursive delete, crash/timeout, driver lease, source receipt) have equivalent tests and actual behavior. Preserve #8, do not close as superseded until targeted regression and review of its three unique commits. Do not restore redacted text.

### main-only changes and integration risk

The source main and #23 diverged from 4612c200b2e09f1513a03ad479d601f373f8fb56. Comparison: 258 research-only commits and 4 main-only commits. #7 was merged into main. A comparison of the main-side delta's nine changed paths shows seven final states identical at #23 (including the deleted evidence/per_song.jsonl, four redacted evidence files, redaction policy and public evidence guard). Two differ: .github/workflows/ci.yml and tests/test_public_evidence.py. Review the two changed implementations for all main-side protections; do not replace main wholesale. Final integration must account for this governance branch as well.

Recommended RC805: create a new candidate after RC7.3-B frozen handoff; integrate main and reviewed research tip without rewriting either, preserve #7, resolve #8 by semantic tests, re-run evidence and CI checks and request independent review. Only then decide whether ancestral PRs can be marked merged or superseded; do not merge sixteen drafts mechanically. Review #8 separately; leave all historical refs intact pending rights disposition.

## RC802 — Historical red CI diagnosis

### PR #13 (head f7fda39f...)

Original log: https://github.com/AIwork4me/YuE2-ROCm-Research/actions/runs/44421080608/job/135213909696

Actual result: 5 failed, 135 passed, 26 skipped. All five failures in TestScoreGate (complete/incomplete/missing summary, rc1 complete summary, partial-output move) had PermissionError on /data. This is test/runtime default-path coupling, not proof of GPU failure. At #23, tests/test_mission_chain_gates.py autouse _isolate_machine_paths injects WS/RUNS/STATE/LOG plus YUE2_WORKSPACE and YUE2_GPU_LOCK into tmp_path; test_score_lock_derived_from_chain_workspace_not_global_default explicitly guards the lock path. The successor source describes the original failure and the injected lock path. Review of current code and current suite supports the fix; no historical CI rerun or independent reproduction in this session.

### PR #20 (head 54072b1c...)

Original log: https://github.com/AIwork4me/YuE2-ROCm-Research/actions/runs/46097933926/job/140833518850

Actual failure: 192 text-bearing candidates[].target findings in evidence key scan; both CPU checks failed, CPU MoE checks succeeded. This is a genuine disclosure guard finding, not a false positive to bypass. #23's 04_Q3O_CORRECTED_SELECTION_MANIFEST.json (blob b7b0e3c01eec10aa9f744963d54040f71e308edb) has 192 candidates: control_prompt, tags_full, style_target, reference_lyrics and source each 192 hash markers; genre_raw and title each 192 empty strings. No raw text is reproduced here. Its redaction record cites scripts/rc7_redact_q3o_manifest.py. The fix is confirmed in the inspected current artifact; historical copies are not erased by this.

### Exact successor CI evidence

At #23 head 5d59f5b3d969eb57ea74da7d949dd088d6755836:
- CPU job https://github.com/AIwork4me/YuE2-ROCm-Research/actions/runs/47008104653/job/143918548246 — success, 628 passed, 47 skipped, 1 warning (443.67s).
- MoE CPU numerics job https://github.com/AIwork4me/YuE2-ROCm-Research/actions/runs/47008104653/job/143918547805 — success.
- The CPU log explicitly records 877 tracked files scanned for recognized text risks, tier1 on, tier2 NOT_TESTED; numeric receipt integrity PASS. This is a bounded scan, not complete copyright clearance.
- CI for this governance branch must be checked separately. No full local suite: git ls-remote from the execution environment failed DNS resolution (exit 128). Do not infer a new candidate's CI from #23.

## RC803 — Security and license closure boundaries

### Current evidence and scope

A fresh Git tree metadata enumeration (non-truncated) covered 179 blobs at main and 877 blobs at #23. Largest blobs 235,268 bytes and 17,339,405 bytes, respectively. Zero paths matching .safetensors/.gguf/.ckpt/.pt/.pth/.bin/.wav/.flac/.mp3/.ogg and zero blobs over 100 MB in either tree. None of the five historical SHA prefixes recorded by RC7.2 occurs in either current tree. This is metadata-only checking, not a content scan of all blobs. The predecessor's exact-head CPU scanner log is cited above. RC7.2's report scanned 243 research-only commits and 1,153 distinct blobs at its earlier head; it reported five historical restricted-content findings, no credential-pattern hits and no large weight blobs. It does not establish all refs or the current exact history. Public Git objects, PR refs, forks, caches and clones remain a concern. Full fresh all-ref clone/history scan unavailable here; no secret-scanning settings were verified or changed.

### Rights matrix

| Asset | Authority / source | Current disposition |
|---|---|---|
| Original code | repository LICENSE (MIT) | retain notices; not a blanket license |
| YuE2-3B and VAE weights | https://huggingface.co/m-a-p/YuE2-3B ; https://github.com/multimodal-art-projection/YuE/blob/main/MODEL_LICENSE | CC BY-NC 4.0 with limited individual-creator permission as stated upstream; verify each pinned artifact; no corporate commercial-use claim |
| WildSongBench | https://huggingface.co/datasets/m-a-p/WildSongBench | redistribution permission for restricted lyrics/audio/transcripts not established; exclude public raw content; use authorized private reference data only |
| SGLang/Omni/YuE code and patches | original pinned upstream licenses, patches manifests | preserve attribution, notices and patch lineage; audit each promoted patch |
| Qwen3-ASR, Q3O, MuLan, AMC, SongBench dependencies | individual pinned models and bundled license files; historical inventory reports/publication/09_LICENSE_AND_ATTRIBUTION.md on #23 | per-component review before any packaging or redistribution; historical inventory not a current complete SBOM |
| Original demos / generated music | lyrics, input rights, model terms and output use | verify actual rights and provenance before product publication |

Current YuE2 official model card and upstream model license were checked; the public availability of the benchmark page is not proof of redistribution permission. No owner or legal decision is inferred from this audit.

### Required owner decisions before release/promotion

1. Restrict exposure where warranted; obtain rights review for historical benchmark content. Do not rely on “accept disclosed risk” alone as rights clearance.
2. If remediation by history rewrite is authorized, first freeze active work, take an authorized private recovery copy, inventory all branches/tags/PR refs, agree on exact redaction scope, coordinate all maintainers and clones, verify numeric/provenance preservation and scan rewritten refs, and request GitHub assistance for residual cached/PR objects as applicable. Do not publish restricted content or old-to-new mappings that reveal it. No force push or visibility change performed here.
3. Confirm native GitHub security controls, private vulnerability reporting and dependency alerts in repository settings; enable only with owner approval. Current API did not establish these settings.
4. Require an authorized all-ref secret scan and real ground-truth content scan before final integration; use reviewed, lawful local reference files. Scan reports must be sanitized, and raw findings stay outside the public repository. Retain distinct current-tree, history, permissions and publication verdicts.

## Exit and handoff

RC804 remains RC7.3-B; confirm actual operator state, full raw evidence verification and bounded GPU regression. RC805–RC807 must consume this audit and repeat exact-head checks after integrating main, the reviewed research candidate and #8 decisions. No product repo, release tag, merge, external submission, history rewrite, GPU lease or independent qualification created here. The audit is delivered separately from the research chain to protect ongoing W7900 work.
