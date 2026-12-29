# YuE2 INT8 1.7 · AMD blog release candidate

[English draft](BLOG_DRAFT_EN.md) · [中文工程稿](qualification-v1.1/execution-v1.6/rx7900xtx-blog-final/BLOG_DRAFT_ZH.md) · [五项评测](qualification-v1.1/execution-v1.6/blog-review/README.md) · [Claims, limitations and review decisions](RELEASE_REVIEW.md)

**可进入作者与 AMD 工程审阅。** RX 7900 XTX 的 384 次离线整曲生成合计用时 22.60 小时，音频合计 24.09 小时，加权 RTF 为 0.938152。五项评分已全部补齐。Radeon 8060S 单独完成 Q3O，未计入生成耗时。原数值门槛仍未全部通过，正式发布待审。

## CPU reproduction

Use a clean Git checkout, Bash, Git, Python 3.12 and NumPy 2.3.5. Run from the repository root. No model, audio, credentials or GPU are required for these checks.

```bash
RC=research/yue2-int8-blog
python -m pip install numpy==2.3.5 pytest
python -B scripts/public_evidence_guard.py
python -B "$RC/verify_release.py"
python -B -m pytest -q -p no:cacheprovider tests/test_yue2_int8_blog_package.py "$RC/qualification-v1.1"
```

The verifier checks the complete [SHA-256 manifest](MANIFEST_SHA256.txt) except itself, local links, structured data, code syntax, three forced replays, 384 memory receipts, the historical selections, 350 RX checks, the Windows runtime and all 40 bootstrap rows. It runs synthetic tests including 13 invalid coverage scenarios. The default `full_source_binding=false` means the CPU check used the exported tables. The [source-bound receipt](qualification-v1.1/execution-v1.6/blog-review/SOURCE_RECOMPUTE.json) additionally includes original R3 identity and thinker checks.

## Recheck with original evidence

Optional. The archived Git objects contain research material outside this public export. Fetch them into a separate local repository. Keep original ledgers and locally generated outputs out of published artifacts. Run from the research checkout.

```bash
RC=research/yue2-int8-blog
E="$RC/qualification-v1.1/execution-v1.6"
tmp=$(mktemp -d)
git init -q "$tmp/archive"
git -C "$tmp/archive" remote add origin https://github.com/AIwork4me/YuE2-ROCm-Research.git
for rev in $(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["pins"].values())' "$RC/provenance/integration.json"); do
  git -C "$tmp/archive" fetch --depth=1 origin "$rev"
  git -C "$tmp/archive" update-ref "refs/heads/source-$rev" "$rev"
done
git -C "$tmp/archive" worktree add --detach "$tmp/rx" d0dcf2acb9faa0d0824b753f6bb6ff2d8d43befe
git -C "$tmp/archive" worktree add --detach "$tmp/win" 53c0241740adb755a2b84da2574e608c3c7e1ca6
python -B "$RC/scripts/audit_sources.py" --archive "$tmp/archive"
python -B "$E/closeout-rx7900xtx-final/scripts/build_public_ledger.py" \
  --evidence "$tmp/rx/$E/rx7900xtx-blog-final" --out "$tmp/rebuilt"
diff -qr "$tmp/rebuilt" "$E/closeout-rx7900xtx-final/public_evidence"
python -B "$RC/verify_release.py" --r3 "$tmp/win/$RC/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3"
```

The source-bound check compares slot, seed, encoded audio and recorded PCM identities, frame lengths and canaries. It does not decode or regenerate audio. Cross-device comparisons join by ID and exact audio hash, never by row order.

## Reconstruct the patched runtime sources

Run this optional CPU check from the repository root with network access to the two upstream repositories. It operates in temporary directories and reproduces [file hashes](provenance/patch_reconstruction.json). It applies the production patches first, runs 17 capacity tests, then checks the diagnostic patches and B1/B2 kernel bytes. GPU compilation and fresh inference are outside this check.

```bash
RC=research/yue2-int8-blog
tmp=$(mktemp -d)
org=https://github.com/yiakwy-xpu-ml-framework-team
git init -q "$tmp/sglang"
git init -q "$tmp/flash"
git -C "$tmp/sglang" fetch --depth=1 "$org/AMD-sglang-benchmark-fork.git" 5a105f03787dd0e6cea184fcff3353afa9857534
git -C "$tmp/flash" fetch --depth=1 "$org/flash-float-jit-kernels.git" ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0
python -B "$RC/scripts/check_patches.py" "$tmp/sglang" "$tmp/flash"
```

Production B0 uses [0001 and 0003 on SGLang and 0002 on Flash Float](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/patches/). See the [model pins](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/hardware_identity.json), [launch configuration](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/scripts/serve_yue2_qual.sh), [evaluator identity](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/patches/evaluator/RC75_EVALUATOR_FROZEN.json) and [Windows judge components](qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3/Q3O_COMPONENT_LOADING.json). Hardware scripts document the experiment and depend on the original model, evaluator, campaign files and local assets. Adapted scripts use `/opt/yue2` as an example workspace. Use an isolated writable experiment directory for future runs.

## Integration and archival policy

The [inventory](provenance/INVENTORY.csv) accounts for all 3,298 changed paths in the combined tips. [Pinned source commits and counts](provenance/integration.json) separately record two retired graph logs. No historical branch is a parent of this integration. Keep archived runs available for audit.

| Source | What is retained |
|---|---|
| [#55](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/55) | W7900D research only. [62 paired requests](evidence/formal/formal_requests_public.jsonl), [156 historical values](blog/CLAIMS.csv) and [separate historical cohort](qualification-v1.1/execution-v1.3/rocm101-int8-only/historical_384.csv). Selection comes from the archived winners file. |
| [#56](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/56) | RX B0 generation, capacity controls, [Windows counter records](qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/memory_384.csv) and previous winners. |
| [#57](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/57) | Native PER, graph and ISA records consolidated in the [RX evidence](qualification-v1.1/execution-v1.6/closeout-rx7900xtx-final/public_evidence/). |
| [#58](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/58) | VAE and quantization diagnostics, paired performance, [joint verifier](qualification-v1.1/execution-v1.6/blog-review/verify_joint.py) and the numerical limitations. |
| [#59](https://github.com/AIwork4me/YuE2-ROCm-Research/pull/59) | Native Windows R3 runtime, judge implementation, validation tests, [per-song scores](qualification-v1.1/execution-v1.6/blog-review/numeric/q3o_384.csv) and [five-metric estimates](qualification-v1.1/execution-v1.6/blog-review/numeric/five_metrics_ci.csv). |

`identical` retains bytes, `adapted` includes projected records and edited code, `derived` points to a derived table or its source index, and `duplicate` identifies an equivalent retained blob. The other decisions omit media, large artifacts, unneeded data and historical workflows or leave an unrelated main file alone. Original rights, raw text, audio, private locations and experimental binaries need separate handling. The strict export scan applies to this directory only. Historical Git objects and earlier PR diffs are unchanged.

For listening, use the [authors' official demo](https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/). See also the [original INT8 implementation notes](https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/blob/impr_amd_perf/experimental/yue2/yue2_int8.md).
