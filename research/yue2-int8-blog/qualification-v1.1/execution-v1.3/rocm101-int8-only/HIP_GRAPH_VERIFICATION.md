# HIP_GRAPH_VERIFICATION — real capture + replay counters

- **Status**: PASS (audited on the exact restored runtime and formal B environment; non-production audit request, not a formal candidate).
- **Method**: PyTorch `torch.cuda.graphs.register_graph_capture_end_hook` + `register_graph_replay_start_hook` + in-process `GraphAR` metadata instrumentation via `sitecustomize` audit hooks (production patch set 0001/0002 unchanged); `scripts/run_acceleration_audit.sh`, raw `HIP_GRAPH_VERIFICATION.json`.
- **Observed GraphAR instance**: `capture_requested=True`, `attention_backend=flash`, `branches=1`, `capacity=1536`; capture event shows `capture_flag=True`, `eager_decode=False`, `step_mode=True`, `graph_type=CUDAGraph`.
- **Real HIP graph capture**: 1 GraphAR capture event(s), graph object id `139719589141232`; plus 2 additional CUDAGraph capture(s) (NAR graph).
- **Real replay counters**: request ABC 128 + semantic 1024 + transition 2 tokens → main GraphAR graph replayed **1154** times (exact 1:1 with 128+1024+2 = 1154); secondary graph (NAR) replayed **64** times; total **1218** replays during the request. Counter increments come from PyTorch's replay hook, not inferred from response labels.
- **Formal response cross-check**: `attention=flash`, `execution=cuda_graph`, `sampler=deepselect_step_graph` in both ABC and semantic timing; `SGLANG_YUE2_EAGER_DECODE=auto` resolves to False because native flash is active.
- **TopK sampler dispatch**: `topk_backend = sglang.kernels.ops.fast_topk_amdgpu` (`is_deepselect_supported() = True`): Flash Float AMD radix TopK is actually loaded; `deepselect_step_graph` sampling runs inside the captured step graph; both ABC and semantic phases verified.
- **Fast NAR**: `nar_backend = triton_fallback`; secondary graph replays (ODE steps × chunks) are real CUDAGraph replays; AOT sgl_kernel is unsupported for gfx1100 (see NAR_VERIFICATION.md).
- **Hook errors**: `[]`.
