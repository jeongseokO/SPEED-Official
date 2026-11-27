#!/usr/bin/env bash
# Shared portable cache/output defaults for release scripts.

_speed_cache_script_dir="${SCRIPT_DIR:-}"
if [[ -z "${_speed_cache_script_dir}" || ! -d "${_speed_cache_script_dir}" ]]; then
  _speed_cache_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
_speed_repo_root="${REPO_DIR:-}"
if [[ -z "${_speed_repo_root}" || ! -d "${_speed_repo_root}" ]]; then
  _speed_repo_root="$(cd "${_speed_cache_script_dir}/.." && pwd)"
fi

if [[ "${SPEED_LOCAL_ENV_SOURCED:-0}" != "1" && -f "${_speed_repo_root}/env.sh" ]]; then
  export SPEED_LOCAL_ENV_SOURCED=1
  source "${_speed_repo_root}/env.sh"
fi

_speed_set_default() {
  local name="$1"
  local target="$2"
  if [[ -z "${!name:-}" ]]; then
    printf -v "${name}" '%s' "${target}"
    export "${name}"
  fi
}

_speed_should_replace_local_path() {
  return 1
}

_speed_set_portable_default() {
  local name="$1"
  local target="$2"
  if [[ -z "${!name:-}" ]] || _speed_should_replace_local_path "${!name:-}"; then
    printf -v "${name}" '%s' "${target}"
    export "${name}"
  fi
}

_speed_cache_base_default="${XDG_CACHE_HOME:-${HOME:-${_speed_cache_script_dir}}/.cache}/speed"
_speed_cache_base="${SPEED_CACHE_ROOT:-${_speed_cache_base_default}}"
if _speed_should_replace_local_path "${_speed_cache_base}"; then
  _speed_cache_base="${_speed_cache_base_default}"
fi
_speed_hf_home="${HF_HOME:-${_speed_cache_base}/huggingface}"
if _speed_should_replace_local_path "${_speed_hf_home}"; then
  _speed_hf_home="${_speed_cache_base}/huggingface"
fi

_speed_set_portable_default SPEED_CACHE_ROOT "${_speed_cache_base}"
_speed_set_portable_default SPEED_HOME "${SPEED_CACHE_ROOT}"
if [[ -z "${SPEED_CONDA_ENV:-}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    _speed_conda_base_for_env="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${_speed_conda_base_for_env}" && -x "${_speed_conda_base_for_env}/envs/speed/bin/python" ]]; then
      export SPEED_CONDA_ENV="speed"
    fi
  fi
fi
_speed_set_default SPEED_CONDA_ENV "${SPEED_CONDA_ENV:-speed}"

if [[ -z "${SPEED_CONDA_ENV_PATH:-}" ]] && command -v conda >/dev/null 2>&1; then
  _speed_conda_base="$(conda info --base 2>/dev/null || true)"
  if [[ -n "${_speed_conda_base}" && -x "${_speed_conda_base}/envs/${SPEED_CONDA_ENV}/bin/python" ]]; then
    export SPEED_CONDA_ENV_PATH="${_speed_conda_base}/envs/${SPEED_CONDA_ENV}"
  fi
fi

_speed_set_portable_default HF_HOME "${_speed_hf_home}"
_speed_set_portable_default HF_HUB_CACHE "${HF_HOME}/hub"
_speed_set_portable_default HUGGINGFACE_HUB_CACHE "${HF_HUB_CACHE}"
_speed_set_portable_default HF_CACHE_DIR "${HF_HUB_CACHE}"
_speed_set_portable_default HF_DATASETS_CACHE "${HF_HOME}/datasets"
_speed_set_portable_default HF_MODULES_CACHE "${HF_HOME}/modules"
_speed_set_portable_default HF_ASSETS_CACHE "${HF_HOME}/assets"
_speed_set_portable_default HF_XET_CACHE "${HF_HOME}/xet"
unset TRANSFORMERS_CACHE

_speed_set_portable_default XDG_CACHE_HOME "${SPEED_CACHE_ROOT}/xdg"
_speed_set_portable_default PIP_CACHE_DIR "${SPEED_CACHE_ROOT}/pip"
_speed_set_portable_default UV_CACHE_DIR "${SPEED_CACHE_ROOT}/uv"
_speed_set_portable_default TORCH_HOME "${SPEED_CACHE_ROOT}/torch_home"
_speed_set_portable_default TORCH_EXTENSIONS_DIR "${SPEED_CACHE_ROOT}/torch_extensions"
_speed_set_portable_default TRITON_CACHE_DIR "${SPEED_CACHE_ROOT}/triton"
_speed_set_portable_default FLASHINFER_WORKSPACE_BASE "${SPEED_CACHE_ROOT}/flashinfer"
_speed_set_portable_default CUDA_CACHE_PATH "${SPEED_CACHE_ROOT}/cuda"
_speed_set_portable_default NUMBA_CACHE_DIR "${SPEED_CACHE_ROOT}/numba"
_speed_set_portable_default MATHBENCH_CACHE_DIR "${SPEED_CACHE_ROOT}/mathbench"
_speed_set_portable_default S3_CACHE_DIR "${SPEED_CACHE_ROOT}/oe_eval/s3"
_speed_set_portable_default GS_CACHE_DIR "${SPEED_CACHE_ROOT}/oe_eval/gs"

_speed_set_portable_default SPEED_ROOT "${_speed_repo_root}"
_speed_set_portable_default REPO_DIR "${SPEED_ROOT}"
_speed_set_portable_default SCRIPT_DIR "${SPEED_ROOT}/scripts"
_speed_set_portable_default SPEED_PACKAGE_ROOT "${SPEED_ROOT}/src/speed"
_speed_set_portable_default SPEED_MODEL_FROM_DOWNSTREAM_ROOT "${SPEED_ROOT}/TaskFT_models"
_speed_set_portable_default SPEED_MODEL_FROM_BASE_ROOT "${SPEED_ROOT}/IT_models"
_speed_set_portable_default SPEED_TRAINED_MODELS_ROOT "${SPEED_ROOT}/Aux_models"
_speed_set_portable_default SPEED_EVAL_MODEL_PACKAGES_ROOT "${SPEED_ROOT}/eval_packages"
_speed_set_portable_default SPEED_EVAL_OUTPUT_ROOT "${SPEED_ROOT}/eval_outputs"
_speed_set_portable_default SPEED_EVAL_BASE_OUTPUT_ROOT "${SPEED_ROOT}/IT_eval_outputs"
_speed_set_portable_default SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT "${SPEED_ROOT}/TaskFT_eval_outputs"
_speed_set_portable_default SPEED_PROFILE_OUTPUT_ROOT "${SPEED_ROOT}/profile_outputs"

_speed_set_portable_default SPEED_DATASET_LOCAL_CACHE_ROOT "${SPEED_CACHE_ROOT}/local_dataset_cache"
_speed_set_portable_default SPEED_SLURM_OUTPUT_ROOT "${SPEED_ROOT}/slurm_output"
_speed_set_portable_default WANDB_CACHE_DIR "${SPEED_CACHE_ROOT}/wandb_cache"
_speed_set_portable_default SPEED_WANDB_CACHE_DIR "${WANDB_CACHE_DIR}"
_speed_set_portable_default WANDB_DIR "${SPEED_CACHE_ROOT}/wandb"
_speed_set_portable_default SPEED_WANDB_DIR "${SPEED_ROOT}/wandb"
_speed_set_portable_default TMPDIR "/tmp"

_speed_cache_user="${USER:-unknown}"
_speed_cache_user_root="${SPEED_CACHE_USER_ROOT:-${SPEED_CACHE_ROOT}/users/${_speed_cache_user}}"
_speed_set_portable_default SPEED_CACHE_USER_ROOT "${_speed_cache_user_root}"

_speed_set_mutable_cache_default() {
  local name="$1"
  local shared_rel="$2"
  local user_rel="$3"
  local current="${!name:-}"
  local shared_default="${SPEED_CACHE_ROOT}/${shared_rel}"
  local user_default="${SPEED_CACHE_USER_ROOT}/${user_rel}"

  if [[ -z "${current}" || "${current}" == "${shared_default}" ]]; then
    printf -v "${name}" '%s' "${user_default}"
    export "${name}"
  fi
}

# Keep cache data under the configured shared cache root, but isolate write-lock
# heavy caches per user. Shared Triton roots can produce Deepspeed/Triton
# FileLock permission errors across users.
_speed_set_mutable_cache_default XDG_CACHE_HOME xdg xdg
_speed_set_mutable_cache_default PIP_CACHE_DIR pip pip
_speed_set_mutable_cache_default UV_CACHE_DIR uv uv
_speed_set_mutable_cache_default TORCH_EXTENSIONS_DIR torch_extensions torch_extensions
_speed_set_mutable_cache_default TRITON_CACHE_DIR triton triton
_speed_set_mutable_cache_default CUDA_CACHE_PATH cuda cuda
_speed_set_mutable_cache_default NUMBA_CACHE_DIR numba numba
_speed_set_mutable_cache_default WANDB_CACHE_DIR wandb_cache wandb_cache
_speed_set_mutable_cache_default WANDB_DIR wandb wandb
_speed_set_mutable_cache_default TMPDIR tmp tmp

for _speed_dir_var in \
  SPEED_CACHE_ROOT SPEED_HOME SPEED_ROOT REPO_DIR SCRIPT_DIR SPEED_PACKAGE_ROOT \
  SPEED_CACHE_USER_ROOT \
  SPEED_MODEL_FROM_DOWNSTREAM_ROOT SPEED_MODEL_FROM_BASE_ROOT \
  SPEED_TRAINED_MODELS_ROOT SPEED_EVAL_MODEL_PACKAGES_ROOT \
  SPEED_EVAL_OUTPUT_ROOT SPEED_EVAL_BASE_OUTPUT_ROOT \
  SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT SPEED_PROFILE_OUTPUT_ROOT \
  HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_CACHE_DIR HF_DATASETS_CACHE \
  HF_MODULES_CACHE HF_ASSETS_CACHE HF_XET_CACHE XDG_CACHE_HOME PIP_CACHE_DIR \
  UV_CACHE_DIR TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH \
  NUMBA_CACHE_DIR MATHBENCH_CACHE_DIR S3_CACHE_DIR GS_CACHE_DIR \
  SPEED_DATASET_LOCAL_CACHE_ROOT WANDB_CACHE_DIR WANDB_DIR \
  SPEED_WANDB_CACHE_DIR SPEED_SLURM_OUTPUT_ROOT \
  SPEED_WANDB_DIR TMPDIR
do
  mkdir -p "${!_speed_dir_var}" 2>/dev/null || true
done

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

ensure_flash_attn_prebuilt() {
  if python - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("flash_attn") else 1)
PY
  then
    return 0
  fi

  echo "[cache_defaults] flash_attn is not installed. Install it with:" >&2
  echo "  pip install flash-attn --no-build-isolation" >&2
  return 1
}
