# C06 — upstream Qwen3-Omni processor source review (2026-12-03)

Status: SOURCE_REVIEW_COMPLETE / CURRENT_RUNTIME_NOT_RUN / LEGACY_ISSUE_DO_NOT_SUBMIT_AS_CURRENT.

Source verified from GitHub:
- [Transformers v4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3_omni_moe/processing_qwen3_omni_moe.py#L72-L76), blob 86041fc3de161941b7e17c3105f9d6cee0c920c8: audio kwargs include padding=True but no truncation override; lines 175–176 set padding and invoke feature extractor.
- [Transformers v5.23.0](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/qwen3_omni_moe/processing_qwen3_omni_moe.py#L139-L145), blob 77a5b0a6576a092f8c1f0ece2c8f38562ec64546: audio kwargs explicitly set truncation=False.
- [Transformers main](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/processing_qwen3_omni_moe.py#L139-L145), blob 5742a8adefb3645b557cfa67be3c430907f28321 at inspection: same explicit default.

The old 30-second reproduction remains valid for the pinned historical environment. Static source establishes a change in default policy, not runtime parity. Run the B04 synthetic CPU matrix against isolated v4.57.6 and v5.23.0 environments (31, 60, 180, 300, 355 seconds, hop boundaries, explicit truncation opt-in, expected feature mask/placeholder count); adapt the reproducer to changed API if needed, preserving the historical test. Do not upgrade the scored evaluator or mix arm identities without physical requalification. Submit only a newly reproduced current-version regression or a narrowly scoped documentation issue. Do not publish the historically mislabeled confidence interval as a corrected 95% interval. No external issue filed.
