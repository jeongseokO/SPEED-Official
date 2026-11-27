#!/usr/bin/env bash
# User-facing environment setup wrapper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEED_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export SPEED_ROOT
exec bash "${SCRIPT_DIR}/../src/speed/vllm_speed/setup_env.sh" "$@"
