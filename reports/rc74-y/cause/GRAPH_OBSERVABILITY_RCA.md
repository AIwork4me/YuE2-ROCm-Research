# GRAPH_LOGITS_OBSERVATION_RCA — what the historical D1/B4 numbers measured

**Classification: MEASUREMENT_BUG (stale prefill buffer), demonstrated by source
inspection and reproduced as a negative control. The historical 55.375 max-abs
error / top-100-overlap 0 must not be interpreted as a physical Graph numerical
difference until re-measured with an observable replay buffer.**

## 1. Historical code path (commit e56e584, file pre-RC807-R.2)

```python
logits = session.prefill()
...
for i in range(STEPS):
    if step_graph:
        sampler.force_token(int(trajectory[i]))
        session.replay_step()
        out = logits          # <-- the prefill tensor, never the replay output
    else:
        out = session.step(traj_gpu[i])
    outs.append(out.clone())
```

## 2. Why `logits` cannot be the replay output

In step mode `GraphAR._capture()` sets:

```python
with torch.cuda.graph(self.graph):
    if self.step_mode:
        self.output = self._step_once()
```

and `_step_once()` returns `(token, done)` from the in-graph sampler. The
per-step logits are a *local* variable inside `_step_once` and were not exposed
on the session. Therefore after `replay_step()`:

- `session.output` is `(token_buf, done_buf)`, not logits;
- the only `logits` object in the harness is the tensor returned by `prefill()`
  for the *last prefix position*, which is never overwritten by replay.

Comparing arm step `t` against a fixed prefill tensor produces:
`max_abs_err` growing with trajectory length and top-100 overlap collapsing to
0 later in the sequence — exactly the historical receipt's shape. That is a
measurement artifact, not evidence of graph arithmetic error.

## 3. Fix (RC807-R.2 ER-02)

1. The runtime patch adds opt-in graph-owned logits observation:
   `SGLANG_YUE2_CAPTURE_LOGITS=1` allocates `logits_buffer` before capture and
   `_step_once` copies the real replay logits into it.
2. `replay_step()` now returns `(token_buf, done_buf, logits_buffer)`.
3. The rewritten `scripts/rc74p2_d2_qualification.py`:
   - refuses to proceed if the runtime exposes no logits buffer
     (`MEASUREMENT_UNOBSERVABLE`), instead of silently reusing prefill logits;
   - records buffer data pointers, step ordinal, KV positions, prefix identity;
   - uses true per-element bf16 ULP, absolute/relative/RMSE, NaN/Inf, top-k
     boundary margin;
   - includes a negative control `prefill_buffer_unchanged_across_replays`.

## 4. What is established vs not

| Claim | Status |
|---|---|
| Historical measurement was reading stale prefill logits | **CONFIRMED by source** |
| Historical 55.375 / overlap 0 is a physical graph numerical difference | **NOT ESTABLISHED** |
| Current B4-Safe (rows1+fusion, no graph) fixed-trajectory numerics | **PASS bitwise** 96 steps EN+ZH (`reports/rc74-safe/`) |
| Step-graph RNG/first-divergence mechanism | **NOT ESTABLISHED this session** |

The old F02 receipts were lost with `/data`; a new first-divergence experiment
requires the step-graph observation enabled and is not a B4-Safe gate.
