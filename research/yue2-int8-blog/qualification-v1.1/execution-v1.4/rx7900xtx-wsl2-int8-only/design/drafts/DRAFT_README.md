# DRAFT scaffold — task-4 (execution-v1.4 / rx7900xtx-wsl2-int8-only)

Status: **DRAFT for lead review, not frozen, no formal job run.**
Recorded: 2026-12-25 (UTC). Owner: d-scaffold-engineer (task-4).

## Files in this scaffold

| Draft file | Size | Purpose | Promote to (lead action) |
|---|---:|---|---|
| DRAFT_PREREGISTRATION_WSL2.json | 24471 | v1.4 pre-registration: identity, hardware gate, roster, frozen protocol/env, probes, stats, deltas, 24GB policy, entry validation | PREREGISTRATION_WSL2.json |
| DRAFT_SCOPE.md | 8430 | v1.4 scope (platform delta, B-only, exclusions, 24GB, claim boundaries) | SCOPE.md |
| DRAFT_campaign_mode.json | 1950 | authoritative B-only mode file (schema yue2-qual-campaign-mode/1) | campaign_mode.json |
| DRAFT_env_v14.sh | 4765 | fixed v1.4 env template (source after ROCm 10.1 activate) | env_v14.sh |
| design/ADAPTATION_PLAN.md | 46600 | file-by-file required changes from Q scripts + unresolved points | stay (design) |
| design/SOURCE_PROTOCOL_HASHES.json | 5000 | Q/H source protocol sha256, roster invariants, proposed v1.4 roster projection | stay (design) |
| design/DRAFT_CAPACITY_POLICY_24GB.json | 4529 | 24GB capacity policy template to fill after probes | design/CAPACITY_POLICY_24GB.json after probe |
| DRAFT_MANIFEST.json | — | sha256 of every draft file (this set) | update after any edit / freeze record |

## Verified while drafting

- H/protocol/wsb_slots_B_384.csv exists, sha256 aa3603050e596f64d2b64d7f7442da44386bee9cae2b814812689b7487567eda (matches protocol claim); 384 rows.
- Roster invariants: 192 prompts, 210 unique seeds, 94 zh prompts / 98 en prompts, 188 zh candidates / 196 en candidates, 12 blocks × 32 rows, seed rule holds, all arm B. First B_p187_c0 (ordinal 33); last B_p024_c1 (ordinal 736).
- Q targets_languages.json == H targets_languages.json (sha 86c3c7c4...); Q wsb_slots.csv sha 83c9fc70...; Q PREREGISTRATION.json sha ec8c5902...
- H patch sha 0001 7c7de790..., 0002 c22aa711... ; H roster projection f6a80efd...
- WSL host facts: Windows 11 Pro 10.0.26300, WSL 3.0.5.0, kernel 6.18.58.1-microsoft-standard-WSL2, Ubuntu 24.04.3; RX 7900 XTX (PCI 1002:744C, driver 32.0.32029.2010); 24 logical CPUs; host RAM 31.77 GiB; WSL RAM 23.47 GiB; swap 16 GiB; memlock soft 10 MiB / hard 64 MiB; /dev/dxg exists, /dev/kfd absent; /sys/class/drm absent.
- DRAFT JSON parse OK; DRAFT_env_v14.sh bash -n OK.

## Before freeze: promotion + record

1. Lead reviews and edits only if needed; then copy:
   - DRAFT_PREREGISTRATION_WSL2.json → PREREGISTRATION_WSL2.json
   - DRAFT_SCOPE.md → SCOPE.md
   - DRAFT_campaign_mode.json → campaign_mode.json   (needed at D/campaign_mode.json for b_only.ensure_mode_file)
   - DRAFT_env_v14.sh → env_v14.sh
   - after probes: design/DRAFT_CAPACITY_POLICY_24GB.json → design/CAPACITY_POLICY_24GB.json
2. Write design/PROTOCOL_FREEZE.json with sha256 of promoted files + date + reviewer (not created here; lead action).
3. Materialize D/protocol (copy H B roster verbatim; Q targets; roster_projection; Q protocol originals) and D/environment tolerance copies; verify hashes (see design/SOURCE_PROTOCOL_HASHES.json).
4. Reconcile paths with task-1/task-2: env uses /home/rocm/yue2-int8-blog-1.4/{runtime-rocm101,src/sglang,src/flash-float,assets/wsb_eval_rocm,models} and state .../state-v14 (all env-overridable).
5. Implement ADAPTATION_PLAN.md changes; run its regression list; then capacity probes; freeze fingerprint; only then P0 -> P1 -> P2 -> full 384.

## Open blockers / decisions (see ADAPTATION_PLAN.md §6)

- Hardware probe must confirm RX 7900 XTX 24 GB exact bytes via WSL torch props before freeze (today from Windows PnP only).
- Q3O 24 GB: H 34/14 hybrid peak 44.21 GiB cannot fit; memlock hard 64 MiB blocks pinned buffers; needs layered / disk-backed staged policy and re-qualification; else Q3O stays PENDING.
- PER backend (native ROCm vLLM 0.19.1) availability unverified.
- NAR/AR capacity policy values (pool/session) unfilled until probes.
- task-1 source/runtime paths and any v1.4-only patches not final; task-2 assets paths pending.
- All script changes in ADAPTATION_PLAN.md are proposals, not implemented yet.
- Draft names not referenced by code until lead promotes (no formal run).

## Commands used for checks (WSL)

    D=/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
    python3 -m json.tool "$D/DRAFT_PREREGISTRATION_WSL2.json" >/dev/null
    python3 -m json.tool "$D/DRAFT_campaign_mode.json" >/dev/null
    bash -n "$D/DRAFT_env_v14.sh"
    cd "$D" && sha256sum -c DRAFT_MANIFEST.sha256
