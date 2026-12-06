# LIVE PROGRESS

- environment rebuilt on torch 2.12.0+rocm7.14.1 (gfx1100)
- model+VAE SHA-256 exact official pins
- kernel gate: rows1==rows4 bitwise (10 shapes)
- fixed trajectory: 96 steps x2 requests bitwise
- natural A/B: 8/8 exact sample-preserving; AR 1.2001x
- server/client: 68.745 -> 59.164 s; identical WAV
- soak: 3/3, VRAM growth -0.8 MB
- quality: 0/5 blocked
- delivery: 4 draft PRs
