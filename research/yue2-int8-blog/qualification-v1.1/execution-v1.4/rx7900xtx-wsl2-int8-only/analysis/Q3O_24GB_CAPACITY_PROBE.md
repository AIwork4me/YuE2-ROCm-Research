# Q3O 24 GB capacity probe — 2026-12-27

Measured on the WSL2 RX 7900 XTX host with no generation or scoring worker running:

- torch 2.14.0+rocm10.1.0, cuda_available True, device AMD Radeon RX 7900 XTX.
- Free VRAM **23.26 GiB / 23.96 GiB** (torch.cuda.mem_get_info), with all jobs idle.
- Host MemTotal **23.47 GiB**, MemAvailable **22.4 GiB**, memlock **64 MiB** (soft/hard 65,536 kB).

Frozen planner (q3o_rocm_engine.plan_placement) at measured free VRAM:

| mode | reserve GiB | resident layers | streamed layers | streamed expert bytes | resident expert bytes |
|---|---:|---:|---:|---:|---:|
| layered | 4.0 | 13 | 35 | 39.38 GiB | 14.62 GiB |
| layered | 4.5 | 13 | 35 | 39.38 GiB | 14.62 GiB |
| hybrid | 4.0 | 13 | 35 | 39.38 GiB | 14.62 GiB |
| hybrid | 4.5 | 13 | 35 | 39.38 GiB | 14.62 GiB |

The implemented hybrid path materialises all 35 streamed layers' experts as pinned host buffers (39.38 GiB),
which exceeds both host memory and the 64 MiB memlock. It also cannot fit the full 48-layer model in 24 GiB VRAM.
**Verdict: Q3O 24GB placement NOT FEASIBLE with the frozen engine; Q3O stays 0/PENDING (not zero-filled).**
No substitute or truncated model was used. JSON receipt: analysis/q3o_capacity_probe_24gb.json.
