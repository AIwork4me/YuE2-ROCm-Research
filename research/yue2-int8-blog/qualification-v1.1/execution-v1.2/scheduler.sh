#!/usr/bin/env bash
# Thin wrapper: scheduler lives in ../scripts/full_campaign_supervisor.py
exec python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/full_campaign_supervisor.py" "$@"
