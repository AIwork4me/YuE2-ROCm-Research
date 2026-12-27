# v1.6 INT8 kernel candidate patches

These diffs are candidate-only; **no production source was changed** (B0 remains production). B1/B2 were built as separate extension names/build dirs; B0 source was not overwritten.

- B0: src/sglang/python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu (unchanged)
- B1: analysis/f01_v16/csrc/block_int8_gemv_b1.cu + ..._audit.cu
- B2: analysis/f03_v16/csrc/block_int8_gemv_b2.cu
