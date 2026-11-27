#!/usr/bin/env bash
# Called by the downstream driver after its dataset-specific settings are resolved.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/internal/eval_IT_driver.sh" "$@"
