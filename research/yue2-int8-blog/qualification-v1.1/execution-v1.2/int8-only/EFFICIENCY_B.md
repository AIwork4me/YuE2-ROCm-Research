# B-only Efficiency (measured generation records)

- n = 5 (local expected 5)
- Sum client wall = 2005.723 s; sum audio = 1328.193 s
- Overall RTF = 1.510113547977453; realtime multiplier = 0.662201859813346
- Client wall P50/P95 = 377.762746 / 502.60997699999996 s
- Per-song RTF P50/P95 = 1.4931412523913168 / 1.6394722744781083
- Peak VRAM max/median = 45894455296 / 41550766080 bytes
- Generation wall throughput = 8.974321115379961 candidates/hour
- Mean stages (all inside outer wall): `{"abc_s": 42.68195050400682, "nar_s": 129.38315349381884, "semantic_s": 267.91142545819747, "transition_s": 0.040389030193910005, "vae_decode_s": 3.644112536823377, "vae_write_s": 0.16582871282007544}`

Scoring timing is separate in `EFFICIENCY_B.json`; no overlap is summed into generation.
No A/B speedup or historical-speedup extrapolation is claimed.
