# C04-b — GPU-resident history ring buffer: bit-identical, zero speedup

## Design

Patch: `sampling.py` window_penalty consumes a GPU-resident history window
(the already-allocated `history_buf`) instead of rebuilding a Python
list -> CPU tensor -> H2D copy every decode step. Arm tree:
`/data/yue2/upstream/sglang-rc74b` (pristine frozen B3 tree + this one
patch), venv `generation-rc74b` (copied venv, editable finder remapped,
activate paths fixed after a first mis-boot that was caught by the boot-log
identity audit and discarded).

Numerics gate BEFORE the run: window_penalty(list) vs window_penalty(GPU
tensor) bit-identical on synthetic GPU inputs (max diff 0.0).

## Result (fixed request, seed, GEMV=1 — control = F02 B0 arm)

| arm | AR s | tokens | audio sha256 |
|---|---|---|---|
| control (pristine B3) | 43.736 | 1539 | 07978d24… |
| C04-b (patched) | 43.828 | 1539 | 07978d24… (IDENTICAL) |

**Fixed-trajectory replay: PASSED** — bit-identical generation (the patch is
numerics-preserving in the live loop, machine-proven).
**Performance: +0.2% (noise) — no measurable speedup.**

## Interpretation (this corrects C02's first reading)

The 22 ms/step recorded on the window-penalty H2D in the C02 trace is the
CPU *waiting at the sync point* for the queued GPU forward to finish — it
is where the wait lands, not extra latency. Removing the H2D moves the wait
to the next sync (the .item() token read) and changes nothing.

**The AR critical path on W7900D is GPU-compute-bound at ~28 ms/token.**
The remaining levers for a >=1.5x AR gain are per-token GPU compute
reduction (MoE/attention kernel efficiency; the weights-stream roofline is
~3.3 ms/step vs ~20 ms actual — a 6x theoretical headroom that requires
deep kernel engineering) or concurrency (speculative decode, batching),
not host-side data movement.

## Verdict

C04-b: NEGATIVE-for-performance, POSITIVE-for-method (a clean
bit-identical-patch A/B protocol with a machine-checked trajectory gate —
reusable for any future host-side optimization claim).
