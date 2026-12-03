# RC7.3-A — CPU-only evidence reconciliation and release preparation

Status: PARTIAL — repository-side work delivered; raw evidence storage, full clone, owner decisions and external acceptance unavailable in this session. No GPU workload dispatched. Source: `1cf5837fdc37742e34bd3288a1b8ac7515cfc43d` (PR #22). The historical RC7.2 reports are immutable for this delivery; use the successor ledger in this directory for current claim scope.

## A00–A11 execution report

| Task | State | Evidence / remaining work |
|---|---|---|
| A00 | PASS (remote scope) | Exact source ref pinned; predecessor PR OPEN/DRAFT; frozen manifest Git blob 2b97224aee8748c324780cce70d6e5530b5eaef8 (17,339,405 bytes) verified from Git tree metadata. No new freeze. |
| A01 | BLOCKED_RAW_STORAGE | Historical freeze 83,390 entries; later 80,074 rehashed, 3,316 not rehashed at release. New read-only verifier and 10 synthetic CPU tests delivered. Full byte verification not executed. |
| A02 | PARTIAL | Recomputed published summary arithmetic and mutation row predicates from exact remote blobs. Raw audio/individual evaluator receipts and bootstrap resampling unavailable. |
| A03 | PASS (successor documentation scope) | New 57-gate reconciliation and corrected current claims. Legacy G22 generator expects state=COMPLETE but stored report uses rows/complete/scored/failed; preserve legacy script and ledger as historical, not current release authority. |
| A04 | PARTIAL | Existing full-audio adapter inspected; no new model inference. Full processor regression in a pinned evaluator environment remains unrun. |
| A05 | PARTIAL | All 31 reported rows checked for expected-code match, injection evidence and untouched-original predicates; pristine reports zero problems. Actual mutation replay on full raw tree not run. |
| A06 | PREPARED_NOT_SUBMITTED | Reviewed existing SGLang, MIOpen and evaluator packages; scope corrections and reviewer handoff below. |
| A07 | BLOCKED_OWNER_AUTHORIZATION | Five historical restricted-content blobs remain reachable per previous scan; no new full-history scan, no force-push, no license clearance. |
| A08 | PARTIAL | Standalone Python verifier tested on CPU; git clone failed in this environment (DNS/network); fresh-clone install and full project suite not run. |
| A09 | PARTIAL | Predecessor exact-head four checks success; successor CI must be checked on its exact head. |
| A10 | PREPARED_NOT_SUBMITTED | Updated English reviewer brief below; no external communication or acceptance asserted. |
| A11 | PREPARED | Bounded GPU and independent-host handoff below. No new GPU authorization. |

## Record-level recomputation (not raw receipt re-audit)

- 31 distinct mutation records: all KILLED with at least one expected code observed, nonempty changed fingerprints, original_evidence_unchanged=true and all recorded original checks true; 10 N-series records. Pristine control reports PASS, 0 problems. Historical 20/20 is invalid. RCA text lists 14 exception cases while RED summary has 15 exception_based_detections; underlying RED raw log must resolve discrepancy. Do not assert they are different populations without evidence.
- Evidence trust summary has six sections PASS, zero problems; legacy Q3O 4.363322. This is validation of reported results, not a new raw audit.
- Q3O corrected: 192 rows, 192 complete/scored, 0 failed; 4.699324; displayed rounded means subtract to 0.336002, paired stored effect 0.336001 (rounding-scale difference); reported paired CI [0.188308,0.460358] not resampled here. Up/down/unchanged 73/14/105 sum to 192.
- PER: 6,437+4,446+2,615=13,498 edits; 13,498/155,111=8.70215523077%. Excluding prompt 120 yields 13,036/154,649=8.42941111808%, sensitivity only. Formal score keeps all 192 prompts.
- Five-metric RC7.2 point estimates: SongBench 6.74099, PER 8.702155%, MuLan 0.507012, AllMusicCaps 0.407567, Q3O 4.699324. Only Q3O evaluator changed, same generated audio. Paper references 6.7316, 8.44%, 0.5068, 0.4054, 4.6819. No claim of complete statistical non-inferiority; pilot CI failures stand.
- Completion: 374 both-stage EOS + 4 truncated with semantic EOS + 1 truncated with ABC EOS + 5 truncated only = 384. 378 semantic EOS and 10 truncated overlap; duration target 1/40 remains FAIL.
- Throughput using recorded durations: 384/26.26 vs 384/30.38 candidates/h => +15.6893%; historical RC5.1 sum-of-wall versus RC7.1 campaign wall equivalence still needs raw timing boundary validation. VAE 78.37 to 3.04s => -96.1210%. Do not conflate RTF and inverse speed.
- External acceptance ledger: five PREPARED_NOT_SUBMITTED entries; no evidence questions were sent. Cancel/resume drill drained all four after outer SIGINT, then reused all four; interruption of active generation and resumption of unfinished slots not established.

### Pinned evidence identity

All paths below under reports/w7900_rc7_2/ at the source SHA. Git blob IDs are provenance, not claims of newly reading local raw data.

| File | Blob |
|---|---|
| 01_MUTATION_ASSURANCE_VERDICT.json | 467d530524d052e6cb46b04d9711fd899c743ef1 |
| 01_MUTATION_EXECUTION_MATRIX.json | f0e19eadff01035287a19ebd42952a28d99e40a5 |
| 02_EVIDENCE_TRUST_VERDICT.json | 3c9eda60d8bf670f274fba04559c7ab08b7b5582 |
| 03_Q3O_FULL_RESCORE.json | 482bed806c1014f2d8edf4dfeeb9ac2245c52ee4 |
| 04_PER_FULL_RECOMPUTATION.json | da68cafd23d8d30c27df011c4ae857fe3593905b |
| 05_FIVE_METRIC_SCOREBOARDS.csv | a7abb655ab57b43fd9f2d85843271fbc782f55c5 |
| 06_COMPLETION_TAXONOMY.json | e669e50c8dc66aa275b58cc490bb30c34b4c3b6c |
| 06_PERFORMANCE_RECONCILIATION.json | 248e50b1fe7df7979c8fc77a9023df9f9301056a |
| 08_FROZEN_EVIDENCE_FINAL_VERIFICATION.json | 6ade3e05f9a4e674deef2ef57eeef85ea139adee |
| 07_EXTERNAL_ACCEPTANCE_LEDGER.json | 95e72a84a6ccccb528e1df979fa4597527d021f9 |
| RC7_2_FINAL_GATE_LEDGER.json | d611ca31ec126aa43899f202f2d0ff8ab6206db2 |

## CPU verifier

Source: scripts/rc73_verify_frozen.py; test: tests/test_rc73_verify_frozen.py. Local isolated Python unittest: 10/10 pass (pristine, same-length tamper, missing, manifest identity, count, traversal, relocation, duplicate key, symlink, single-file root). Exact tested Git blobs c24fc95d22f992d1667594d6572b309b5258d916 and d798484ad913a686af285e4dce40ac4267746e79. These are synthetic controls, not validation of 83,390 raw entries.

On an authorized CPU host with a read-only quiescent copy of all frozen roots, extract the exact historical manifest, without generating a new one:

```bash
git show 1cf5837fdc37742e34bd3288a1b8ac7515cfc43d:reports/w7900_rc7_2/00_FROZEN_EVIDENCE_MANIFEST.json > /tmp/rc72-frozen-manifest.json
python scripts/rc73_verify_frozen.py /tmp/rc72-frozen-manifest.json > /tmp/rc73-full-verification.json
```

For relocated roots use --root-map with a JSON object of original absolute root to new absolute root. Root map must be independently reviewed and point to authorized evidence copies. Report exit 0 only for every pinned entry verified; exit 1 for any missing/modified/error, exit 2 for invalid manifest or configuration. Report stdout contains indexed findings without raw content. Requires a quiescent trusted filesystem; does not inventory new files or defend against a privileged concurrent filesystem adversary. Never redirect output into protected roots. Do not upload restricted raw data. Re-run legacy auditor/mutation harness with the original trusted root and on a separate writable test-copy workspace, not the protected roots; obtain exact command flags from pinned scripts.

## English reviewer brief — NOT SUBMITTED

**For YuE2 authors and AMD engineering.** On a single Radeon PRO W7900D (gfx1100), the RC7.1 campaign generated 384 candidates in 26.26 hours. RC7.2 corrected a 30-second truncation in the repository's HF-based Q3O judge adapter (full waveform, hop padding, feature mask). With identical selected audio, the 192-song corrected score was 4.699324 versus 4.363322 legacy; paired mean change +0.336001 (reported 95% CI +0.188308 to +0.460358). This demonstrates a judge-input effect, not newly generated music or CUDA equivalence. PER stays 8.702155%; prompt 120 remains in the denominator. Same-build batch and audio diagnostics show empty-transcript sensitivity, not proven GPU kernel causation. Four RC7.2 point estimates exceed the paper references; complete statistical non-inferiority remains unestablished. The invalid RC7.1 mutation claim is withdrawn, superseded by the reported RC7.2 31/31 expected-code controls. Please review the pinned method, compare identical audio with the official CUDA evaluator, and clarify supported duration semantics. Single-host developer reference remains conditional; no author or AMD acceptance or publication approval is claimed.

## Upstream package review and submission boundary

- Evaluator: use RC7.2 07_EVALUATOR_UPSTREAM_FINDINGS_EN.md and scripts/rc72_q3o_rescore.py. Frame the issue as a local HF-adapter default/processor-configuration interaction, not an established Transformers or ROCm defect. Minimal synthetic waveform (>30s), processor frame and mask counts, exact versions, short-audio control, and official source reference are the desired upstream reproducer. No lyrics or audio needed. Verify 29/30/31/355s boundary and mask/token consistency using actual pinned processor on CPU before submission. Same-audio model scoring was historical; no new inference.
- SGLang: use 07_SGLANG_UPSTREAM_PACKAGE_EN.md, patches/rc7/manifest.json. Keep the opt-in GEMV behavior and the TopK guard separate from MIOpen configuration. Do not claim no quality regression based solely on aggregate estimates; pilot CI gates still fail. Confirm current upstream lineage/duplicates before submission.
- MIOpen: use 07_MIOPEN_UPSTREAM_PACKAGE_EN.md. Find-mode configuration is a workload-specific observation, not universal numerical equivalence or an upstream defect. Compare fixed latent/weights, controlled cache and solver logs with numerical tolerances; no new GPU run in this mission.
- Security: retain historical scan and restrict public release pending rights disposition. Owner should obtain rights clarification; if history rewrite approved, coordinate all affected refs/PRs, preserve authorized private recovery copy, validate rewritten history, and request cache/PR-ref cleanup from GitHub when applicable. Do not silently force-push. A clean working tree does not remove historical exposure.
- None of these packages has been sent by RC7.3-A.

## GPU handoff (no W7900 allocation now)

1. CPU/data gate first: full 83,390 rehash, original raw audit, reviewer acceptance and clean snapshot.
2. Fresh workspace: independently install pinned evaluator dependencies from a clean clone and run a bounded, preregistered five-metric pilot on authorized frozen audio; preserve failed slots. Do not regenerate 384 songs. Scope install vs model execution separately.
3. CUDA: same exact authorized MP3 hashes and selection roster, pinned official evaluator, Q3O full audio and PER official batch/repeats; retain row results and paired deltas. Official reference audio if available and authorized, otherwise mark unavailable cells.
4. Second AMD host: verify exact device, stack, patch tree and model pins; same-model W7900D for comparable performance, other devices separate scope. True independent operator required for independent human claim.
5. Cancel test: distinguish queued, active and completed candidates; verify cancellation of active request and resume of unfinished slots. Historical drain-and-reuse is not this proof.
6. Kernel first-divergence only if needed for a scoped causal claim; keep original audio immutable. No score-driven sample replacement.

## Release disposition

No release tag, merge, production default change, external submission, historical rewrite or independent qualification. G46 duration FAIL retained; G57 remains pending. New ledger is a scoped reconciliation of historical claims, not a new physical certificate. CI of predecessor: runs 47000166300 and 47000158095, four successful check runs. Final successor exact-head status is separate.
