#!/usr/bin/env bash
# HISTORICAL Q entry point. Non-status subcommands are disabled for the active
# B-only execution unless explicitly re-enabled by an operator.
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmd="${1:-status}"
if [ "${cmd}" != "status" ] && [ "${YUE2_ALLOW_LEGACY_Q:-0}" != "1" ]; then
  echo "Legacy two-arm/mechanism run_all.sh subcommand '${cmd}' is disabled for execution-v1.2/int8-only. Use scripts/resume_full_campaign.sh." >&2
  exit 2
fi
STATE="${YUE2_QUAL_STATE:-qualification-state}"
LOG_DIR="${STATE}/logs"
mkdir -p "${LOG_DIR}" "${STATE}"
export SGLANG_REPO="${SGLANG_REPO:-${HOME}/work/sglang-yue2}"
export FLASH_FLOAT_REPO="${FLASH_FLOAT_REPO:-flash-float-jit-kernels}"
export MODEL_ROOT="${MODEL_ROOT:-models}"
export INT8_LINK_ROOT="${INT8_LINK_ROOT:-models_int8}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-torch_extensions}"

case "$cmd" in
  status)
    python3 "${Q}/scripts/update_status.py" --state-root "${STATE}" "${@:2}"
    cat "${Q}/SCOREBOARD.md"
    ;;
  vae)
    python3 "${Q}/scripts/run_vae_qualification.py" \
      --root "${STATE}/vae" --latent-manifest "${STATE}/vae/latents_manifest.jsonl" \
      --default-vae "${MODEL_ROOT}/YuE2-Vae" --legacy-vae "${MODEL_ROOT}/YuE2-Vae-legacy" \
      "${@:2}" 2>&1 | tee -a "${LOG_DIR}/vae_qualification.log"
    ;;
  mechanism)
    python3 "${Q}/scripts/run_mechanism.py" \
      --state-root "${STATE}/mechanism_full" --port "${PORT:-30075}" \
      --vae-dir "${MODEL_ROOT}/YuE2-Vae" --upstream-song "${STATE}/inputs/upstream_song.json" \
      "${@:2}" 2>&1 | tee -a "${LOG_DIR}/mechanism.log"
    ;;
  wsb)
    python3 "${Q}/scripts/run_wsb_full.py" \
      --state-root "${STATE}/wsb" --port "${PORT:-30085}" \
      --vae-dir "${MODEL_ROOT}/YuE2-Vae-legacy" \
      --manifest "${WSB_MANIFEST:-${STATE}/inputs/reproduction_manifest.jsonl}" \
      --upstream-song "${STATE}/inputs/upstream_song.json" \
      "${@:2}" 2>&1 | tee -a "${LOG_DIR}/wsb.log"
    ;;
  publish)
    python3 "${Q}/scripts/publisher.py" --state-root "${STATE}" "${@:2}"
    ;;
  score)
    set +e
    python3 "${Q}/scripts/score_and_collect.py" --state-root "${STATE}/wsb" "${@:2}"
    rc=$?
    set -e
    python3 "${Q}/scripts/publisher.py" --state-root "${STATE}" --force || true
    exit "${rc}"
    ;;
  all)
    bash "$0" vae
    bash "$0" mechanism
    # Single GPU owner plus a serial publisher consumer: generation writes
    # publish_requests.jsonl and the outbox consumer commits/pushes/reads back
    # without blocking the GPU. The daemon is stopped at stage end.
    python3 "${Q}/scripts/publisher.py" --state-root "${STATE}" --daemon --interval 30 > "${LOG_DIR}/publisher.log" 2>&1 &
    pubpid=$!
    trap 'kill ${pubpid} 2>/dev/null || true' EXIT
    bash "$0" wsb
    bash "$0" score
    kill ${pubpid} 2>/dev/null || true
    wait ${pubpid} 2>/dev/null || true
    trap - EXIT
    python3 "${Q}/scripts/publisher.py" --state-root "${STATE}" --force
    ;;
  *)
    echo "usage: $0 {status|vae|mechanism|wsb|score|all}" >&2
    exit 2
    ;;
esac
