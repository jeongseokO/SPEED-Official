#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python -m compileall -q src examples scripts tests olmes/oe_eval/models/vllm_speed.py open-instruct/open_instruct vllm/vllm/v1/speed.py vllm/vllm/v1/worker/gpu_model_runner.py
while IFS= read -r -d '' file; do bash -n "$file"; done < <(find scripts harness/commands src/speed/vllm_speed \( -name '*.sh' -o -name '*.sbatch' \) -print0)
echo "Python and shell syntax passed."
