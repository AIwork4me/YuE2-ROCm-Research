# Incident: host C: disk full during F04 (2026-12-27 ~05:58–06:13 UTC)

## What happened
- C: free dropped to ~1.4 GB after F04 V1 decode outputs + newly generated F02 repeat/independent logits filled the host volume; WSL commands failed with getpwnam/getpwuid/EIO errors around 06:00Z.
- f04_vae_v1_pair was interrupted: start1 51/51 inputs complete and verified; start2 partial (~35/51 output files). The queue daemon died with WSL. F02 primary/repetition/independent validation runs all finished before the incident.
- No scientific sample was deleted. E (v1.5 baseline) was never modified. F baseline copies were already full copies; after recovery some identical files were hardlinked (content/sha unchanged).

## Recovery (performed by lead)
1. Stopped WSL; enabled sparse VHDX: `wsl --manage Ubuntu-24.04 --set-sparse true` (WSL 3.0.5).
2. De-duplicated byte-identical F baseline files to E via hardlinks: 776 files / 25,695,129,398 bytes (~23.93 GiB); conflicts 0, sha256 equal required (saved list).
3. De-duplicated newly generated identical large evidence files (e.g. B1 logits identical to R_exact, indep R=B1, V1 repeat outputs identical) via hardlinks: 63 files / ~50.41 GiB; audit list in `analysis/f11_v16/DEDUP_HARDLINKS.json`. SHA256/content unchanged.
4. `sudo fstrim -v /` on the sparse VHDX; host C: free rose from ~13.6 GB to ~74.5 GB.
5. Restarted queue daemon (pid 48). Requeued the interrupted `f04_vae_v0_s1` (pending priority 900); F04's own `f04_vae_v1_s2_retry` will cover the partial V1 start2; compute continues.

## Preservation/validation status
- No E/D files changed; F baseline content validated by SHA before linking. No source/summary/CSV lost.
- The host disk is now sparse+trim-prone; monitor `Get-PSDrive C` after large jobs. Current ~74.5 GB free at recovery.
- This incident is infrastructure, not a scientific verdict. Any incomplete F04 stage will be reported honestly; it is not counted as measured.
