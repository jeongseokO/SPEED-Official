#!/usr/bin/env bash

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_DIR="${repo_root}"
export SPEED_ROOT="${REPO_DIR}"
export OPEN_INSTRUCT_DIR="${REPO_DIR}/open-instruct"
export OLMES_DIR="${REPO_DIR}/olmes"
export OPENINSTRUCT_PYTHON_BIN="$(command -v python)"
runtime_prefix="$(dirname "$(dirname "${OPENINSTRUCT_PYTHON_BIN}")")"
if [[ -f "${runtime_prefix}/lib/libstdc++.so.6" ]]; then
  export LD_LIBRARY_PATH="${runtime_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export SCRIPT_DIR="${REPO_DIR}/scripts"
export SPEED_PACKAGE_ROOT="${REPO_DIR}/src/speed"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/vllm:${SPEED_PACKAGE_ROOT}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -f "${REPO_DIR}/env.sh" ]]; then
  source "${REPO_DIR}/env.sh"
fi
if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
