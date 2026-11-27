#! /bin/bash
# Internal implementation for eval_IT.sh.
# Edit eval_IT.sh for user-facing switches.

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
unset PYTORCH_CUDA_ALLOC_CONF

if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
SOURCE_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
if [[ -n "${REPO_DIR:-}" && -d "${REPO_DIR}/scripts/internal" ]]; then
  REPO_DIR="$(cd "${REPO_DIR}" && pwd)"
elif [[ -n "${SPEED_ROOT:-}" && -d "${SPEED_ROOT}/scripts/internal" ]]; then
  REPO_DIR="$(cd "${SPEED_ROOT}" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/scripts/internal" ]]; then
  REPO_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  REPO_DIR="$(cd "${SOURCE_DIR}/../.." && pwd)"
fi
export REPO_DIR
export SPEED_ROOT="${SPEED_ROOT:-${REPO_DIR}}"
export SCRIPT_DIR="${REPO_DIR}/scripts"
export SPEED_PACKAGE_ROOT="${REPO_DIR}/src/speed"
OPEN_INSTRUCT_DIR="${OPEN_INSTRUCT_DIR:-${REPO_DIR}/open-instruct}"
OLMES_DIR="${OLMES_DIR:-${REPO_DIR}/olmes}"
MODEL_ROOT="${MODEL_ROOT:-${SPEED_ROOT}/IT_models}"

if [[ -f "${REPO_DIR}/env.sh" ]]; then
  source "${REPO_DIR}/env.sh"
fi
if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
source "${SCRIPT_DIR}/internal/speed_switches.sh"
source "${SCRIPT_DIR}/internal/cuda_preflight.sh"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/vllm:${SPEED_PACKAGE_ROOT}:${OPEN_INSTRUCT_DIR}:${OLMES_DIR}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

set -euo pipefail

export HF_HOME="${HF_HOME:-${SPEED_CACHE_ROOT:-${HOME:-${SCRIPT_DIR}}/.cache/speed}/huggingface}"

export SPEED_SLURM_OUTPUT_ROOT="${SPEED_SLURM_OUTPUT_ROOT:-${SCRIPT_DIR}/slurm_output}"
export SPEED_EVAL_MODEL_PACKAGES_ROOT="${SPEED_EVAL_MODEL_PACKAGES_ROOT:-${SCRIPT_DIR}/eval_packages}"
export SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT="${SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT:-${SCRIPT_DIR}/TaskFT_eval_outputs}"
export SPEED_EVAL_BASE_OUTPUT_ROOT="${SPEED_EVAL_BASE_OUTPUT_ROOT:-${SCRIPT_DIR}/IT_eval_outputs}"
mkdir -p "${SPEED_SLURM_OUTPUT_ROOT}"
mkdir -p "${SPEED_EVAL_MODEL_PACKAGES_ROOT}" "${SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT}" "${SPEED_EVAL_BASE_OUTPUT_ROOT}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  RUN_ID_LOCAL="${RUN_ID_LOCAL:-$(date +%Y%m%d_%H%M%S)_$$}"
  OUT_LOG="${OUT_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/eval_IT_${RUN_ID_LOCAL}.out}"
  ERR_LOG="${ERR_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/eval_IT_${RUN_ID_LOCAL}.err}"
  exec > >(tee -a "${OUT_LOG}") 2> >(tee -a "${ERR_LOG}" >&2)
  echo "[eval_IT.sh] Logging stdout to ${OUT_LOG}"
  echo "[eval_IT.sh] Logging stderr to ${ERR_LOG}" >&2
fi

DEFAULT_CONDA_ENV="${DEFAULT_CONDA_ENV:-}"
DOWNSTREAM_EVAL_CONDA_ENV="${DOWNSTREAM_EVAL_CONDA_ENV:-${SPEED_CONDA_ENV:-main}}"
OLMES_EVAL_CONDA_ENV="${OLMES_EVAL_CONDA_ENV:-${SPEED_CONDA_ENV:-main}}"
RUNTIME_CONDA_ENV="${RUNTIME_CONDA_ENV:-}"
PYTHON_BIN="${OPENINSTRUCT_PYTHON_BIN:-}"

is_true() {
  case "${1:-0}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON|y|Y) return 0 ;;
    *) return 1 ;;
  esac
}

eval_log_verbose() {
  case "${EVAL_LOG_LEVEL:-summary}" in
    verbose|debug|full) return 0 ;;
    *) return 1 ;;
  esac
}

eval_print_command() {
  local label="$1"
  shift
  if eval_log_verbose || is_true "${EVAL_PRINT_FULL_COMMAND:-0}" || is_true "${PRINT_FULL_COMMAND:-0}"; then
    printf '%s' "${label}"
    printf ' %q' "$@"
    printf '\n'
  else
    echo "${label} command=<hidden; set EVAL_LOG_LEVEL=verbose to print>"
  fi
}

normalize_local_eval_kind() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  case "${lowered}" in
    ""|oe_eval|oe|olmes|base) printf 'oe_eval\n' ;;
    downstream|qa|eval_qa) printf 'downstream\n' ;;
    *) return 1 ;;
  esac
}

normalize_inference_engine() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  case "${lowered}" in
    ""|hf) printf 'hf\n' ;;
    vllm) printf 'vllm\n' ;;
    *) return 1 ;;
  esac
}

resolve_runtime_conda_env() {
  if [[ -n "${DEFAULT_CONDA_ENV:-}" ]]; then
    printf '%s\n' "${DEFAULT_CONDA_ENV}"
    return 0
  fi

  if [[ "${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}}" == "vllm" ]]; then
    printf '%s\n' "${SPEED_VLLM_CONDA_ENV:-${SPEED_CONDA_ENV:-speed}}"
    return 0
  fi

  case "${LOCAL_EVAL_KIND:-oe_eval}" in
    downstream) printf '%s\n' "${DOWNSTREAM_EVAL_CONDA_ENV}" ;;
    *) printf '%s\n' "${OLMES_EVAL_CONDA_ENV}" ;;
  esac
}

resolve_named_conda_env_python() {
  local env_name="$1"
  local candidate=""
  local base_dir=""
  local -a prefixes=()

  [[ -n "${env_name}" ]] || return 1

  if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_PREFIX##*/}" == "${env_name}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    printf '%s\n' "${CONDA_PREFIX}/bin/python"
    return 0
  fi
  if [[ -n "${SPEED_CONDA_ENV_PATH:-}" && -x "${SPEED_CONDA_ENV_PATH}/bin/python" ]]; then
    if [[ "${env_name}" == "${SPEED_CONDA_ENV:-speed}" || "${SPEED_CONDA_ENV_PATH##*/}" == "${env_name}" ]]; then
      printf '%s\n' "${SPEED_CONDA_ENV_PATH}/bin/python"
      return 0
    fi
  fi

  if [[ -n "${CONDA_HOME:-}" ]]; then
    prefixes+=("${CONDA_HOME}")
  fi
  if [[ -n "${CONDA_EXE:-}" ]]; then
    base_dir="$(dirname "$(dirname "$(readlink -f "${CONDA_EXE}")")")"
    if [[ -n "${base_dir}" ]]; then
      prefixes+=("${base_dir}")
    fi
  fi

  for base_dir in "${prefixes[@]}"; do
    [[ -n "${base_dir}" ]] || continue
    candidate="${base_dir}/envs/${env_name}/bin/python"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

activate_runtime_python() {
  RUNTIME_CONDA_ENV="$(resolve_runtime_conda_env)"
  DEFAULT_CONDA_ENV="${RUNTIME_CONDA_ENV}"
  local python_prefix

  if [[ -z "${OPENINSTRUCT_PYTHON_BIN:-}" && "${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}}" == "vllm" && -n "${SPEED_VLLM_PYTHON_BIN:-}" ]]; then
    export OPENINSTRUCT_PYTHON_BIN="${SPEED_VLLM_PYTHON_BIN}"
  fi

  if [[ -z "${OPENINSTRUCT_PYTHON_BIN:-}" ]] && [[ -n "${RUNTIME_CONDA_ENV}" ]] && command -v conda >/dev/null 2>&1; then
    set +u
    conda activate "${RUNTIME_CONDA_ENV}" >/dev/null 2>&1 || true
    set -u
  fi

  PYTHON_BIN="${OPENINSTRUCT_PYTHON_BIN:-}"
  if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -n "${RUNTIME_CONDA_ENV}" ]] && PYTHON_BIN="$(resolve_named_conda_env_python "${RUNTIME_CONDA_ENV}")"; then
      :
    elif [[ -n "${RUNTIME_CONDA_ENV}" ]]; then
      echo "[eval_IT.sh] ERROR: requested conda env '${RUNTIME_CONDA_ENV}' is unavailable." >&2
      echo "[eval_IT.sh]        Set DEFAULT_CONDA_ENV, DOWNSTREAM_EVAL_CONDA_ENV, OLMES_EVAL_CONDA_ENV, or OPENINSTRUCT_PYTHON_BIN explicitly." >&2
      exit 2
    elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
      PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    elif command -v python >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v python)"
    else
      echo "[eval_IT.sh] ERROR: python not found." >&2
      exit 2
    fi
  fi

  if declare -F ensure_python_runtime_libs >/dev/null 2>&1; then
    ensure_python_runtime_libs "${PYTHON_BIN}"
  fi

  if [[ -x "${PYTHON_BIN}" ]]; then
    python_prefix="$(cd "$(dirname "${PYTHON_BIN}")/.." && pwd)"
    export PATH="$(dirname "${PYTHON_BIN}")${PATH:+:${PATH}}"
    if [[ "${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}}" == "vllm" ]]; then
      if [[ -n "${SPEED_CUDA_HOME:-}" && -x "${SPEED_CUDA_HOME}/bin/nvcc" ]]; then
        export CUDA_HOME="${SPEED_CUDA_HOME}"
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
        export PATH="${CUDA_HOME}/bin:${PATH}"
      elif [[ -x "${python_prefix}/bin/nvcc" && -f "${python_prefix}/targets/x86_64-linux/include/cuda.h" ]]; then
        export CUDA_HOME="${python_prefix}"
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
        export PATH="${CUDA_HOME}/bin:${PATH}"
      elif [[ -x "${python_prefix}/bin/nvcc" ]]; then
        export CUDA_HOME="${python_prefix}"
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
        export PATH="${CUDA_HOME}/bin:${PATH}"
      else
        export CUDA_HOME="${CUDA_HOME:-${python_prefix}}"
      fi
      if [[ -d "${python_prefix}/targets/x86_64-linux/lib" ]]; then
        export CUDA_PATH="${python_prefix}/targets/x86_64-linux"
        export CUDA_TOOLKIT_ROOT="${python_prefix}/targets/x86_64-linux"
        export CUDA_BIN_PATH="${python_prefix}/bin"
        export CUDA_INC_PATH="${python_prefix}/targets/x86_64-linux/include"
        export CUDA_LIB_PATH="${python_prefix}/targets/x86_64-linux/lib"
        export LD_LIBRARY_PATH="${python_prefix}/targets/x86_64-linux/lib:${python_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        if [[ -f "${python_prefix}/targets/x86_64-linux/lib/stubs/libcuda.so" ]]; then
          mkdir -p "${python_prefix}/lib/stubs" 2>/dev/null || true
          ln -sf "${python_prefix}/targets/x86_64-linux/lib/stubs/libcuda.so" "${python_prefix}/lib/stubs/libcuda.so" 2>/dev/null || true
          export LIBRARY_PATH="${python_prefix}/targets/x86_64-linux/lib/stubs:${python_prefix}/lib/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
        fi
      else
        export LD_LIBRARY_PATH="${python_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      fi
      for nvidia_cuda_dir in "${python_prefix}"/lib/python*/site-packages/nvidia/*/include; do
        if [[ -d "${nvidia_cuda_dir}" ]]; then
          export CPATH="${nvidia_cuda_dir}${CPATH:+:${CPATH}}"
        fi
      done
      for nvidia_cuda_dir in "${python_prefix}"/lib/python*/site-packages/nvidia/*/lib; do
        if [[ -d "${nvidia_cuda_dir}" ]]; then
          export LIBRARY_PATH="${nvidia_cuda_dir}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
          export LD_LIBRARY_PATH="${nvidia_cuda_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        fi
      done
      export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
      export VLLM_DO_NOT_TRACK="${VLLM_DO_NOT_TRACK:-1}"
      export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
    elif [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
      export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  fi
}

normalize_inference_mode() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  case "${lowered}" in
    "") printf '\n' ;;
    vanilla) printf 'vanilla\n' ;;
    speed) printf 'speed\n' ;;
    *) return 1 ;;
  esac
}

normalize_chat_template_mode() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  case "${lowered}" in
    ""|auto) printf '\n' ;;
    hf|hf_tokenizer|huggingface|huggingface_tokenizer|tokenizer|tokenizer_template|none|null)
      printf 'hf_tokenizer\n'
      ;;
    tulu|olmo|llama2|xwin|zephyr|tulu_thinker|tulu_thinker_r1_style)
      printf '%s\n' "${lowered}"
      ;;
    *)
      return 1
      ;;
  esac
}

normalize_optional_bool() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  case "${lowered}" in
    "") printf '\n' ;;
    1|true|yes|on|y) printf 'true\n' ;;
    0|false|no|off|n) printf 'false\n' ;;
    *) return 1 ;;
  esac
}

normalize_prompt_alignment_preset() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  lowered="${lowered//-/_}"
  case "${lowered}" in
    ""|auto) printf 'auto\n' ;;
    train_it|trainit|it) printf 'train_IT\n' ;;
    none|off|disabled) printf 'none\n' ;;
    *) return 1 ;;
  esac
}

normalize_fusion_mode() {
  local raw lowered
  raw="$(printf '%s' "${1:-auto}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  lowered="${lowered//-/_}"
  case "${lowered}" in
    ""|auto) printf 'auto\n' ;;
    upper_only|upperonly|upper) printf 'upper_only\n' ;;
    inband) printf 'inband\n' ;;
    *) return 1 ;;
  esac
}

normalize_attention_gate_mode() {
  local raw lowered
  raw="$(printf '%s' "${1:-auto}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  lowered="${lowered//-/_}"
  case "${lowered}" in
    ""|auto) printf 'auto\n' ;;
    off|none|disabled|disable|false|0) printf 'off\n' ;;
    paper|sdpa_gate|sigmoid_after_sdpa|sdpa_elementwise_sigmoid|sdpa_sigmoid)
      printf 'sdpa_sigmoid\n'
      ;;
    *)
      return 1
      ;;
  esac
}

normalize_replay_module() {
  local raw lowered
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  lowered="${raw// /}"
  lowered="${lowered//-/_}"
  case "${lowered}" in
    ""|none|off|disabled) printf 'none\n' ;;
    cross|cross_attention|crossattn|cross_attn) printf 'cross\n' ;;
    self|self_attention|selfattn|self_attn) printf 'self\n' ;;
    *) return 1 ;;
  esac
}

normalize_replay_per_layers() {
  local raw="${1:-}"
  if [[ -z "${raw}" ]]; then
    printf '\n'
    return
  fi
  if [[ "${raw}" == "-1" ]]; then
    printf '%s\n' '-1'
    return
  fi
  if [[ "${raw}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' "${raw}"
    return
  fi
  return 1
}

num_suffix_specials_enabled() {
  [[ "${NUM_SUFFIX_SPECIALS:-}" =~ ^[0-9]+$ ]] && (( NUM_SUFFIX_SPECIALS > 0 ))
}

model_location_has_attention_gate_suffix() {
  [[ "${1:-}" =~ -sdpagate(-no_system)?$ ]]
}

model_location_attention_gate_mode() {
  local model_location="$1"
  if model_location_has_attention_gate_suffix "${model_location}"; then
    printf 'sdpa_sigmoid\n'
    return 0
  fi
  return 1
}

strip_attention_gate_suffix() {
  local model_location="$1"
  if [[ "${model_location}" =~ -sdpagate-no_system$ ]]; then
    printf '%s\n' "${model_location/%-sdpagate-no_system/-no_system}"
    return 0
  fi
  if [[ "${model_location}" =~ -sdpagate$ ]]; then
    printf '%s\n' "${model_location/%-sdpagate/}"
    return 0
  fi
  printf '%s\n' "${model_location}"
}

model_location_has_fusion_suffix() {
  [[ "${1:-}" =~ -(upper|inband)fusion[0-9]+(-no_system)?$ ]]
}

model_location_fusion_mode() {
  local model_location="$1"
  if [[ "${model_location}" =~ -inbandfusion([0-9]+)(-no_system)?$ ]]; then
    printf 'inband\n'
    return 0
  fi
  if [[ "${model_location}" =~ -upperfusion([0-9]+)(-no_system)?$ ]]; then
    printf 'upper_only\n'
    return 0
  fi
  return 1
}

model_location_fusion_num_suffix_specials() {
  local model_location="$1"
  if [[ "${model_location}" =~ -(upper|inband)fusion([0-9]+)(-no_system)?$ ]]; then
    printf '%s\n' "${BASH_REMATCH[2]}"
    return 0
  fi
  return 1
}

allow_vanilla_inband_suffix_mismatch() {
  local encoded_mode="$1"
  local requested_mode="$2"
  local normalized_encoded_mode normalized_requested_mode

  normalized_encoded_mode="$(normalize_fusion_mode "${encoded_mode}")" || return 1
  normalized_requested_mode="$(normalize_fusion_mode "${requested_mode}")" || return 1

  [[ "${RESOLVED_INFERENCE_MODE:-${INFERENCE_MODE:-auto}}" == "vanilla" ]] || return 1
  [[ "${normalized_requested_mode}" == "inband" ]] || return 1
  [[ "${normalized_encoded_mode}" == "upper_only" ]] || return 1
  return 0
}

validate_model_location_fusion_suffix() {
  local model_location="$1"
  local requested_mode="$2"
  local suffix_mode suffix_num

  model_location_has_fusion_suffix "${model_location}" || return 0

  if suffix_mode="$(model_location_fusion_mode "${model_location}")"; then
    if [[ "${requested_mode}" != "auto" && "${suffix_mode}" != "${requested_mode}" ]]; then
      if ! allow_vanilla_inband_suffix_mismatch "${suffix_mode}" "${requested_mode}"; then
        echo "[eval_IT.sh] ERROR: MODEL_LOCATION='${model_location}' already encodes fusion mode '${suffix_mode}', but FUSION_MODE=${requested_mode} was requested." >&2
        echo "[eval_IT.sh]        Leave MODEL_LOCATION empty or point it at the unfused/base checkpoint to let eval_IT resolve the requested fusion variant." >&2
        exit 2
      fi
    fi
  fi

  if [[ "${NUM_SUFFIX_SPECIALS:-}" =~ ^[0-9]+$ ]] && suffix_num="$(model_location_fusion_num_suffix_specials "${model_location}")"; then
    if [[ "${suffix_num}" != "${NUM_SUFFIX_SPECIALS}" ]]; then
      echo "[eval_IT.sh] ERROR: MODEL_LOCATION='${model_location}' encodes NUM_SUFFIX_SPECIALS=${suffix_num}, but NUM_SUFFIX_SPECIALS=${NUM_SUFFIX_SPECIALS} was requested." >&2
      echo "[eval_IT.sh]        Leave MODEL_LOCATION empty or point it at the unfused/base checkpoint to let eval_IT resolve the requested suffix count." >&2
      exit 2
    fi
  fi
}

validate_model_location_attention_gate_suffix() {
  local model_location="$1"
  local requested_mode="$2"
  local suffix_mode

  model_location_has_attention_gate_suffix "${model_location}" || return 0

  if suffix_mode="$(model_location_attention_gate_mode "${model_location}")"; then
    if [[ "${requested_mode}" == "off" && "${suffix_mode}" != "${requested_mode}" ]]; then
      echo "[eval_IT.sh] ERROR: MODEL_LOCATION='${model_location}' already encodes ATTENTION_GATE_MODE='${suffix_mode}', but ATTENTION_GATE_MODE=${requested_mode} was requested." >&2
      echo "[eval_IT.sh]        Leave MODEL_LOCATION empty or point it at the ungated/base checkpoint to let eval_IT resolve the requested gated variant." >&2
      exit 2
    fi
  fi
}

validate_detected_fusion_metadata() {
  local model_location="$1"
  local requested_mode normalized_ckpt_mode suffix_mode suffix_num

  model_location_has_fusion_suffix "${model_location}" || return 0

  requested_mode="$(normalize_fusion_mode "${RESOLVED_FUSION_MODE:-auto}")" || requested_mode="auto"
  suffix_mode=""
  suffix_num=""
  normalized_ckpt_mode=""

  if ! is_true "${CKPT_METADATA_FOUND:-0}"; then
    return
  fi

  if suffix_mode="$(model_location_fusion_mode "${model_location}")" && [[ -n "${CKPT_SPEED_FUSION_MODE:-}" ]]; then
    normalized_ckpt_mode="$(normalize_fusion_mode "${CKPT_SPEED_FUSION_MODE}")" || normalized_ckpt_mode="auto"
    if [[ "${normalized_ckpt_mode}" != "auto" && "${normalized_ckpt_mode}" != "${suffix_mode}" ]]; then
      echo "[eval_IT.sh] ERROR: checkpoint metadata fusion mode '${normalized_ckpt_mode}' conflicts with MODEL_LOCATION suffix '${suffix_mode}' for '${model_location}'." >&2
      echo "[eval_IT.sh]        Check the repo naming or metadata before running evaluation." >&2
      exit 2
    fi
    if [[ "${requested_mode}" != "auto" && "${normalized_ckpt_mode}" != "auto" && "${normalized_ckpt_mode}" != "${requested_mode}" ]]; then
      if ! allow_vanilla_inband_suffix_mismatch "${normalized_ckpt_mode}" "${requested_mode}"; then
        echo "[eval_IT.sh] ERROR: checkpoint metadata fusion mode '${normalized_ckpt_mode}' conflicts with requested FUSION_MODE=${requested_mode} for '${model_location}'." >&2
        echo "[eval_IT.sh]        Leave MODEL_LOCATION empty or choose a checkpoint that matches the requested fusion mode." >&2
        exit 2
      fi
    fi
  fi

  if suffix_num="$(model_location_fusion_num_suffix_specials "${model_location}")" && [[ "${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-}" =~ ^[0-9]+$ ]]; then
    if [[ "${CKPT_SPEED_NUM_SUFFIX_SPECIALS}" != "${suffix_num}" ]]; then
      echo "[eval_IT.sh] ERROR: checkpoint metadata NUM_SUFFIX_SPECIALS=${CKPT_SPEED_NUM_SUFFIX_SPECIALS} conflicts with MODEL_LOCATION suffix count ${suffix_num} for '${model_location}'." >&2
      echo "[eval_IT.sh]        Check the repo naming or metadata before running evaluation." >&2
      exit 2
    fi
  fi
}

validate_detected_attention_gate_metadata() {
  local model_location="$1"
  local requested_mode normalized_ckpt_mode suffix_mode

  requested_mode="$(normalize_attention_gate_mode "${RESOLVED_ATTENTION_GATE_MODE:-auto}")" || requested_mode="auto"
  normalized_ckpt_mode=""
  suffix_mode=""

  if model_location_has_attention_gate_suffix "${model_location}"; then
    suffix_mode="sdpa_sigmoid"
  fi

  if ! is_true "${CKPT_METADATA_FOUND:-0}" || [[ -z "${CKPT_SPEED_ATTENTION_GATE_MODE:-}" ]]; then
    return 0
  fi

  normalized_ckpt_mode="$(normalize_attention_gate_mode "${CKPT_SPEED_ATTENTION_GATE_MODE}")" || {
    echo "[eval_IT.sh] ERROR: checkpoint metadata attention gate mode '${CKPT_SPEED_ATTENTION_GATE_MODE}' is invalid." >&2
    exit 2
  }

  if [[ -n "${suffix_mode}" && "${normalized_ckpt_mode}" != "${suffix_mode}" ]]; then
    echo "[eval_IT.sh] ERROR: checkpoint metadata ATTENTION_GATE_MODE='${normalized_ckpt_mode}' conflicts with MODEL_LOCATION suffix '${suffix_mode}' for '${model_location}'." >&2
    echo "[eval_IT.sh]        Check the repo naming or metadata before running evaluation." >&2
    exit 2
  fi
  if [[ "${requested_mode}" != "auto" && "${normalized_ckpt_mode}" != "${requested_mode}" ]]; then
    echo "[eval_IT.sh] ERROR: checkpoint metadata ATTENTION_GATE_MODE='${normalized_ckpt_mode}' conflicts with requested ATTENTION_GATE_MODE=${requested_mode} for '${model_location}'." >&2
    echo "[eval_IT.sh]        Leave MODEL_LOCATION empty or choose a checkpoint that matches the requested attention gate mode." >&2
    exit 2
  fi
}

build_fusion_mode_candidates() {
  local model_location="$1"
  local fusion_tag="$2"
  local stripped_location candidate
  local -a candidates=()

  if [[ -z "${model_location}" ]]; then
    return
  fi

  if [[ "${fusion_tag}" == -inbandfusion* && "${model_location}" =~ -no_system$ ]]; then
    stripped_location="${model_location%-no_system}"
    if [[ -n "${stripped_location}" ]]; then
      candidates+=("${stripped_location}${fusion_tag}-no_system")
    fi
  fi

  candidates+=("${model_location}${fusion_tag}")
  if [[ "${model_location}" =~ -no_system$ ]]; then
    candidates+=("${model_location}${fusion_tag}-no_system")
    stripped_location="${model_location%-no_system}"
    if [[ -n "${stripped_location}" ]]; then
      candidates+=("${stripped_location}${fusion_tag}-no_system")
    fi
  fi

  for candidate in "${candidates[@]}"; do
    [[ -n "${candidate}" ]] || continue
    printf '%s\n' "${candidate}"
  done | awk '!seen[$0]++'
}

build_attention_gate_candidates() {
  local model_location="$1"
  local stripped_location candidate
  local -a candidates=()

  if [[ -z "${model_location}" ]]; then
    return
  fi

  candidates+=("${model_location}-sdpagate")
  if [[ "${model_location}" =~ -no_system$ ]]; then
    candidates+=("${model_location}-sdpagate-no_system")
    stripped_location="${model_location%-no_system}"
    if [[ -n "${stripped_location}" ]]; then
      candidates+=("${stripped_location}-sdpagate-no_system")
    fi
  fi

  for candidate in "${candidates[@]}"; do
    [[ -n "${candidate}" ]] || continue
    printf '%s\n' "${candidate}"
  done | awk '!seen[$0]++'
}

first_existing_fusion_candidate() {
  local model_source="$1"
  shift
  local candidate
  for candidate in "$@"; do
    [[ -n "${candidate}" ]] || continue
    if probe_model_location_exists "${candidate}" "${model_source}"; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

first_list_candidate() {
  local candidate
  for candidate in "$@"; do
    [[ -n "${candidate}" ]] || continue
    printf '%s\n' "${candidate}"
    return 0
  done
  return 1
}

probe_model_location_exists() {
  local candidate_location="$1"
  local candidate_source="$2"

  if [[ -z "${candidate_location}" ]]; then
    return 1
  fi
  if [[ "${candidate_source}" == "local" ]]; then
    [[ -d "${candidate_location}" ]]
    return
  fi
  if [[ "${candidate_source}" != "hf" ]]; then
    return 1
  fi

  PROBE_MODEL_LOCATION_ENV="${candidate_location}" \
  PROBE_MODEL_REVISION_ENV="${MODEL_REVISION:-main}" \
  PROBE_HF_TOKEN_ENV="${HF_TOKEN:-}" \
  "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import os

from huggingface_hub import HfApi, hf_hub_download

repo_id = (os.environ.get("PROBE_MODEL_LOCATION_ENV") or "").strip()
revision = (os.environ.get("PROBE_MODEL_REVISION_ENV") or "main").strip() or "main"
token = (os.environ.get("PROBE_HF_TOKEN_ENV") or "").strip() or None

if not repo_id:
    raise SystemExit(1)

api = HfApi(token=token)
try:
    api.model_info(repo_id=repo_id, revision=revision, token=token)
    hf_hub_download(
        repo_id=repo_id,
        filename="config.json",
        revision=revision,
        token=token,
    )
except Exception:
    raise SystemExit(1)
raise SystemExit(0)
PY
}

resolve_fusion_model_location() {
  local base_location="$1"
  local model_source="$2"
  local raw_fusion_mode normalized_fusion_mode
  local suffix_mode=""
  local first_upper_candidate first_inband_candidate
  local resolved_location="" resolved_source="unchanged"
  local -a existing_labels=()
  local -a existing_locations=()
  local -a upper_candidates=()
  local -a inband_candidates=()
  local candidate
  local idx

  raw_fusion_mode="${FUSION_MODE:-auto}"
  normalized_fusion_mode="$(normalize_fusion_mode "${raw_fusion_mode}")" || {
    echo "[eval_IT.sh] ERROR: unknown FUSION_MODE=${raw_fusion_mode}. Use auto, upper_only, or inband." >&2
    exit 2
  }
  RESOLVED_FUSION_MODE="${normalized_fusion_mode}"
  RESOLVED_FUSION_PATH_SOURCE="unchanged"
  RESOLVED_FUSION_MODEL_LOCATION="${base_location}"

  if [[ -z "${base_location}" ]]; then
    return
  fi

  if ! num_suffix_specials_enabled; then
    RESOLVED_FUSION_MODE="auto"
    RESOLVED_FUSION_PATH_SOURCE="disabled:num_suffix_specials=0"
    return
  fi

  if model_location_has_fusion_suffix "${base_location}"; then
    validate_model_location_fusion_suffix "${base_location}" "${normalized_fusion_mode}"
    if suffix_mode="$(model_location_fusion_mode "${base_location}")" \
      && [[ "${normalized_fusion_mode}" != "auto" && "${suffix_mode}" != "${normalized_fusion_mode}" ]] \
      && allow_vanilla_inband_suffix_mismatch "${suffix_mode}" "${normalized_fusion_mode}"; then
      RESOLVED_FUSION_PATH_SOURCE="explicit_suffix:vanilla_runtime_inband"
    else
      RESOLVED_FUSION_PATH_SOURCE="explicit_suffix"
    fi
    return
  fi

  mapfile -t upper_candidates < <(build_fusion_mode_candidates "${base_location}" "-upperfusion${NUM_SUFFIX_SPECIALS}")
  mapfile -t inband_candidates < <(build_fusion_mode_candidates "${base_location}" "-inbandfusion${NUM_SUFFIX_SPECIALS}")
  first_upper_candidate="$(first_list_candidate "${upper_candidates[@]}")" || first_upper_candidate=""
  first_inband_candidate="$(first_list_candidate "${inband_candidates[@]}")" || first_inband_candidate=""

  case "${normalized_fusion_mode}" in
    upper_only)
      if resolved_location="$(first_existing_fusion_candidate "${model_source}" "${upper_candidates[@]}")"; then
        resolved_source="probe:upper_only"
      else
        resolved_location="${first_upper_candidate}"
        resolved_source="synthesized:upper_only"
      fi
      ;;
    inband)
      if resolved_location="$(first_existing_fusion_candidate "${model_source}" "${inband_candidates[@]}")"; then
        resolved_source="probe:inband"
      else
        resolved_location="${first_inband_candidate}"
        resolved_source="synthesized:inband"
      fi
      ;;
    auto)
      for candidate in "${upper_candidates[@]}"; do
        if probe_model_location_exists "${candidate}" "${model_source}"; then
          existing_labels+=("upper_only")
          existing_locations+=("${candidate}")
          break
        fi
      done
      for candidate in "${inband_candidates[@]}"; do
        if probe_model_location_exists "${candidate}" "${model_source}"; then
          existing_labels+=("inband")
          existing_locations+=("${candidate}")
          break
        fi
      done

      if (( ${#existing_locations[@]} == 1 )); then
        resolved_location="${existing_locations[0]}"
        resolved_source="probe:auto:${existing_labels[0]}"
      elif (( ${#existing_locations[@]} > 1 )); then
        echo "[eval_IT.sh] ERROR: automatic fusion path resolution is ambiguous for base MODEL_LOCATION='${base_location}'." >&2
        for idx in "${!existing_locations[@]}"; do
          echo "[eval_IT.sh]   candidate[${existing_labels[idx]}]=${existing_locations[idx]}" >&2
        done
        echo "[eval_IT.sh] Set FUSION_MODE=upper_only or FUSION_MODE=inband explicitly." >&2
        exit 2
      else
        resolved_location="${first_upper_candidate:-${first_inband_candidate}}"
        resolved_source="synthesized:auto_upper"
      fi
      ;;
  esac

  RESOLVED_FUSION_PATH_SOURCE="${resolved_source}"
  RESOLVED_FUSION_MODEL_LOCATION="${resolved_location}"
}

resolve_attention_gate_model_location() {
  local base_location="$1"
  local model_source="$2"
  local requested_mode_input="${3:-${ATTENTION_GATE_MODE:-auto}}"
  local normalized_attention_gate_mode
  local resolved_location="" resolved_source="unchanged"
  local first_gate_candidate
  local -a gate_candidates=()

  normalized_attention_gate_mode="$(normalize_attention_gate_mode "${requested_mode_input}")" || {
    echo "[eval_IT.sh] ERROR: unknown ATTENTION_GATE_MODE=${requested_mode_input}. Use auto, off, or sdpa_sigmoid." >&2
    exit 2
  }
  RESOLVED_ATTENTION_GATE_MODE="${normalized_attention_gate_mode}"
  RESOLVED_ATTENTION_GATE_PATH_SOURCE="unchanged"
  RESOLVED_ATTENTION_GATE_MODEL_LOCATION="${base_location}"

  if [[ -z "${base_location}" ]]; then
    return
  fi

  if model_location_has_attention_gate_suffix "${base_location}"; then
    validate_model_location_attention_gate_suffix "${base_location}" "${normalized_attention_gate_mode}"
    RESOLVED_ATTENTION_GATE_MODE="sdpa_sigmoid"
    RESOLVED_ATTENTION_GATE_PATH_SOURCE="explicit_suffix"
    return
  fi

  case "${normalized_attention_gate_mode}" in
    off)
      RESOLVED_ATTENTION_GATE_PATH_SOURCE="explicit:off"
      ;;
    auto)
      RESOLVED_ATTENTION_GATE_PATH_SOURCE="auto:unchanged"
      ;;
    sdpa_sigmoid)
      mapfile -t gate_candidates < <(build_attention_gate_candidates "${base_location}")
      first_gate_candidate="$(first_list_candidate "${gate_candidates[@]}")" || first_gate_candidate=""
      if resolved_location="$(first_existing_fusion_candidate "${model_source}" "${gate_candidates[@]}")"; then
        resolved_source="probe:sdpa_sigmoid"
      else
        resolved_location="${first_gate_candidate}"
        resolved_source="synthesized:sdpa_sigmoid"
      fi
      RESOLVED_ATTENTION_GATE_PATH_SOURCE="${resolved_source}"
      RESOLVED_ATTENTION_GATE_MODEL_LOCATION="${resolved_location}"
      ;;
  esac
}

resolve_runtime_knobs() {
  local raw_lower_upper_position raw_replay_module raw_replay_per_layers

  RESOLVED_LOWER_LAYERS="${LOWER_LAYERS:-${RUNTIME_PREFILL_LAYERS:-${PREFILL_LAYERS:-}}}"
  RESOLVED_PREFILL_ATTN="${PREFILL_ATTN:-${RUNTIME_PREFILL_ATTN:-}}"
  if [[ -z "${SPEED_UPPER_TARGETS:-}" ]]; then
    RESOLVED_SPEED_UPPER_TARGETS="bos,assistant"
  else
    RESOLVED_SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${SPEED_UPPER_TARGETS}")"
  fi
  raw_lower_upper_position="${LOWER_UPPER_POSITION:-${SPEED_LOWER_UPPER_POSITION:-compact}}"
  RESOLVED_LOWER_UPPER_POSITION="$(speed_normalize_lower_upper_position "${raw_lower_upper_position}")" || exit $?
  export LOWER_UPPER_POSITION="${RESOLVED_LOWER_UPPER_POSITION}"
  export SPEED_LOWER_UPPER_POSITION="${RESOLVED_LOWER_UPPER_POSITION}"
  RESOLVED_USE_CONTEXT_MODE="${USE_CONTEXT_MODE:-0}"
  RESOLVED_NO_UPPER_ATTN="${NO_UPPER_ATTN:-}"
  RESOLVED_SPEED_SEE_PAST_ASSISTANT="${SPEED_SEE_PAST_ASSISTANT:-}"

  raw_replay_module="${REPLAY_MODULE:-${LAST_LAYER_MODULE:-}}"
  if [[ -n "${raw_replay_module}" ]]; then
    RESOLVED_REPLAY_MODULE="$(normalize_replay_module "${raw_replay_module}")" || {
      echo "[eval_IT.sh] ERROR: unknown REPLAY_MODULE=${raw_replay_module}. Use none, cross, or self." >&2
      exit 2
    }
  else
    RESOLVED_REPLAY_MODULE=""
  fi

  raw_replay_per_layers="${REPLAY_PER_LAYERS:-}"
  if [[ -n "${raw_replay_per_layers}" ]]; then
    RESOLVED_REPLAY_PER_LAYERS="$(normalize_replay_per_layers "${raw_replay_per_layers}")" || {
      echo "[eval_IT.sh] ERROR: REPLAY_PER_LAYERS must be -1 or a positive integer." >&2
      exit 2
    }
  else
    RESOLVED_REPLAY_PER_LAYERS=""
  fi
}

resolve_prompt_alignment_preset() {
  local normalized_preset raw_preset

  raw_preset="${PROMPT_ALIGNMENT_PRESET:-auto}"
  normalized_preset="$(normalize_prompt_alignment_preset "${raw_preset}")" || {
    echo "[eval_IT.sh] ERROR: unknown PROMPT_ALIGNMENT_PRESET=${raw_preset}. Use auto, train_IT, or none." >&2
    exit 2
  }

  if [[ "${normalized_preset}" == "auto" ]]; then
    if is_true "${CKPT_TRAIN_IT_COMPATIBLE:-0}"; then
      RESOLVED_PROMPT_ALIGNMENT_PRESET="train_IT"
      RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE="checkpoint_metadata"
    else
      RESOLVED_PROMPT_ALIGNMENT_PRESET="none"
      RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE="auto_default"
    fi
  else
    RESOLVED_PROMPT_ALIGNMENT_PRESET="${normalized_preset}"
    if is_true "${PROMPT_ALIGNMENT_PRESET_EXPLICIT:-0}"; then
      RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE="explicit"
    else
      RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE="default"
    fi
  fi
}

resolve_prompt_controls() {
  local normalized_add_bos normalized_chat_template_mode normalized_use_chat_format
  local raw_add_bos raw_chat_template_mode

  RESOLVED_TOKENIZER_NAME="${TOKENIZER_NAME:-}"
  if [[ -z "${RESOLVED_TOKENIZER_NAME}" && -n "${CHAT_TEMPLATE_SOURCE_MODEL:-}" ]]; then
    RESOLVED_TOKENIZER_NAME="${CHAT_TEMPLATE_SOURCE_MODEL}"
  fi

  RESOLVED_SYSTEM_PROMPT=""
  RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING=""
  if is_true "${SYSTEM_PROMPT_EXPLICIT:-0}"; then
    RESOLVED_SYSTEM_PROMPT="${SYSTEM_PROMPT:-${SYSTEM_PROMPT_OVERRIDE:-}}"
  elif [[ "${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none}" == "train_IT" ]]; then
    RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING="You are a helpful assistant."
  fi

  raw_chat_template_mode="${CHAT_TEMPLATE_MODE:-}"
  if [[ "${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none}" == "train_IT" ]] && ! is_true "${CHAT_TEMPLATE_MODE_EXPLICIT:-0}"; then
    raw_chat_template_mode="hf_tokenizer"
  fi

  normalized_chat_template_mode="$(normalize_chat_template_mode "${raw_chat_template_mode}")" || {
    echo "[eval_IT.sh] ERROR: unknown CHAT_TEMPLATE_MODE=${CHAT_TEMPLATE_MODE}. Use hf_tokenizer, tulu, olmo, llama2, xwin, zephyr, tulu_thinker, or tulu_thinker_r1_style." >&2
    exit 2
  }
  if [[ -n "${normalized_chat_template_mode}" ]]; then
    RESOLVED_CHAT_TEMPLATE_MODE="${normalized_chat_template_mode}"
  elif is_true "${USE_HF_TOKENIZER_TEMPLATE:-1}"; then
    RESOLVED_CHAT_TEMPLATE_MODE="hf_tokenizer"
  else
    RESOLVED_CHAT_TEMPLATE_MODE="tulu"
  fi

  normalized_use_chat_format="$(normalize_optional_bool "${USE_CHAT_FORMAT:-}")" || {
    echo "[eval_IT.sh] ERROR: USE_CHAT_FORMAT must be a boolean (0/1, true/false)." >&2
    exit 2
  }
  RESOLVED_USE_CHAT_FORMAT="${normalized_use_chat_format}"

  raw_add_bos="${ADD_BOS:-}"
  if [[ "${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none}" == "train_IT" ]] && ! is_true "${ADD_BOS_EXPLICIT:-0}"; then
    raw_add_bos="true"
  fi

  normalized_add_bos="$(normalize_optional_bool "${raw_add_bos}")" || {
    echo "[eval_IT.sh] ERROR: ADD_BOS must be a boolean (0/1, true/false)." >&2
    exit 2
  }
  RESOLVED_ADD_BOS="${normalized_add_bos}"
}

resolve_inference_engine() {
  local raw_engine normalized_engine

  raw_engine="${INFERENCE_ENGINE:-hf}"
  normalized_engine="$(normalize_inference_engine "${raw_engine}")" || {
    echo "[eval_IT.sh] ERROR: unsupported INFERENCE_ENGINE=${raw_engine}. Use hf or vllm." >&2
    exit 2
  }

  RESOLVED_INFERENCE_ENGINE="${normalized_engine}"
  export INFERENCE_ENGINE="${normalized_engine}"
  export MODEL_TYPE="${MODEL_TYPE:-hf}"
}

resolve_inference_mode() {
  local raw_mode normalized_mode

  raw_mode="${INFERENCE_MODE:-speed}"
  normalized_mode="$(normalize_inference_mode "${raw_mode}")" || {
    echo "[eval_IT.sh] ERROR: unsupported INFERENCE_MODE=${raw_mode}. Use speed or vanilla." >&2
    exit 2
  }

  RESOLVED_INFERENCE_MODE="${normalized_mode}"
  RESOLVED_INFERENCE_MODE_SOURCE="default"
  if is_true "${INFERENCE_MODE_EXPLICIT:-0}"; then
    RESOLVED_INFERENCE_MODE_SOURCE="explicit"
  fi

  case "${RESOLVED_INFERENCE_ENGINE}/${RESOLVED_INFERENCE_MODE}" in
    hf/vanilla) RESOLVED_EVAL_RUNTIME_PATH="vanilla" ;;
    hf/speed) RESOLVED_EVAL_RUNTIME_PATH="speed" ;;
    vllm/vanilla) RESOLVED_EVAL_RUNTIME_PATH="vllm_vanilla" ;;
    vllm/speed) RESOLVED_EVAL_RUNTIME_PATH="vllm_speed" ;;
  esac

  export INFERENCE_MODE="${RESOLVED_INFERENCE_MODE}"
}

detect_checkpoint_metadata() {
  local metadata_location="$1"
  local metadata_source="$2"

  eval "$(
    CKPT_MODEL_LOCATION_ENV="${metadata_location}" \
    CKPT_MODEL_SOURCE_ENV="${metadata_source}" \
    CKPT_MODEL_REVISION_ENV="${MODEL_REVISION:-main}" \
    "${PYTHON_BIN}" - <<'PY'
import json
import os
import shlex
from pathlib import Path

from huggingface_hub import hf_hub_download


def emit(name: str, value) -> None:
    if isinstance(value, bool):
        value = "1" if value else "0"
    elif value is None:
        value = ""
    else:
        value = str(value)
    print(f"{name}={shlex.quote(value)}")


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return False


def release_get(mapping, name):
    value = mapping.get(name)
    if value not in (None, ""):
        return value
    return None


def read_text_if_exists(path: Path):
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def parse_speed_info(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
        elif ":" in line:
            key, value = line.split(":", 1)
        else:
            continue
        parsed[key.strip()] = value.strip()
    return parsed


source = (os.environ.get("CKPT_MODEL_SOURCE_ENV") or "").strip()
location = (os.environ.get("CKPT_MODEL_LOCATION_ENV") or "").strip()
revision = (os.environ.get("CKPT_MODEL_REVISION_ENV") or "main").strip() or "main"
token = os.environ.get("HF_TOKEN") or None

result = {
    "CKPT_METADATA_FOUND": 0,
    "CKPT_METADATA_SOURCE": "",
    "CKPT_METADATA_ERROR": "",
    "CKPT_SPEED_ENABLED": 0,
    "CKPT_SPEED_FUSION_MODE": "",
    "CKPT_SPEED_ATTENTION_GATE_MODE": "",
    "CKPT_SPEED_NUM_SUFFIX_SPECIALS": "",
    "CKPT_SPEED_LOWER_LAYERS": "",
    "CKPT_SPEED_PREFILL_MODE": "",
    "CKPT_SPEED_PREFILL_ATTN": "",
    "CKPT_SPEED_UPPER_TARGETS": "",
    "CKPT_SPEED_NO_UPPER_ATTN": "",
    "CKPT_SPEED_REPLAY_MODULE": "",
    "CKPT_SPEED_REPLAY_PER_LAYERS": "",
    "CKPT_HAS_CHAT_TEMPLATE_JINJA": 0,
    "CKPT_TRAIN_IT_COMPATIBLE": 0,
}

config_data = {}
speed_info = {}
errors: list[str] = []

try:
    if source == "local":
      base_dir = Path(location)
      result["CKPT_METADATA_SOURCE"] = f"local:{base_dir}"

      config_text = read_text_if_exists(base_dir / "config.json")
      if config_text is not None:
          config_data = json.loads(config_text)
          result["CKPT_METADATA_FOUND"] = 1

      speed_text = read_text_if_exists(base_dir / "speed_info.txt")
      if speed_text is not None:
          speed_info = parse_speed_info(speed_text)
          result["CKPT_METADATA_FOUND"] = 1

      if (base_dir / "chat_template.jinja").is_file():
          result["CKPT_HAS_CHAT_TEMPLATE_JINJA"] = 1
          result["CKPT_METADATA_FOUND"] = 1
    elif source == "hf":
        result["CKPT_METADATA_SOURCE"] = f"hf:{location}@{revision}"

        try:
            config_path = hf_hub_download(
                repo_id=location,
                filename="config.json",
                revision=revision,
                token=token,
            )
            config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
            result["CKPT_METADATA_FOUND"] = 1
        except Exception as exc:
            errors.append(f"config.json: {exc}")

        try:
            speed_path = hf_hub_download(
                repo_id=location,
                filename="speed_info.txt",
                revision=revision,
                token=token,
            )
            speed_info = parse_speed_info(Path(speed_path).read_text(encoding="utf-8"))
            result["CKPT_METADATA_FOUND"] = 1
        except Exception:
            pass

        try:
            hf_hub_download(
                repo_id=location,
                filename="chat_template.jinja",
                revision=revision,
                token=token,
            )
            result["CKPT_HAS_CHAT_TEMPLATE_JINJA"] = 1
            result["CKPT_METADATA_FOUND"] = 1
        except Exception:
            pass
    else:
        errors.append(f"unsupported model source: {source}")
except Exception as exc:
    errors.append(str(exc))

speed_enabled = parse_bool(release_get(config_data, "speed_enabled"))
speed_info_enabled = release_get(speed_info, "speed_enabled")
if speed_info_enabled is not None:
    speed_enabled = parse_bool(speed_info_enabled)
result["CKPT_SPEED_ENABLED"] = 1 if speed_enabled else 0

fusion_mode = speed_info.get("fusion_mode") or release_get(config_data, "speed_fusion_mode")
attention_gate_mode = speed_info.get("attention_gate_mode") or release_get(config_data, "speed_attention_gate_mode")
num_suffix_specials = speed_info.get("num_suffix_specials") or release_get(config_data, "speed_num_suffix_specials")
lower_layers = speed_info.get("lower_k") or release_get(speed_info, "speed_lower_layers") or release_get(config_data, "speed_lower_layers")
prefill_mode = speed_info.get("prefill_mode") or release_get(config_data, "speed_prefill_mode")
prefill_attn = speed_info.get("prefill_attn") or release_get(config_data, "speed_prefill_attn")
speed_upper_targets = speed_info.get("speed_upper_targets") or release_get(config_data, "speed_upper_targets")
replay_module = (
    speed_info.get("replay_module")
    or release_get(config_data, "speed_replay_module")
    or speed_info.get("last_layer_module")
    or release_get(config_data, "speed_last_layer_module")
)
replay_per_layers = speed_info.get("replay_per_layers") or release_get(config_data, "speed_replay_per_layers")
no_upper_attn = speed_info.get("no_upper_attn")
if no_upper_attn is None:
    no_upper_attn = release_get(config_data, "speed_no_upper_attn")

if lower_layers not in (None, ""):
    result["CKPT_SPEED_LOWER_LAYERS"] = lower_layers
if fusion_mode not in (None, ""):
    result["CKPT_SPEED_FUSION_MODE"] = fusion_mode
if attention_gate_mode not in (None, ""):
    result["CKPT_SPEED_ATTENTION_GATE_MODE"] = attention_gate_mode
if num_suffix_specials not in (None, ""):
    result["CKPT_SPEED_NUM_SUFFIX_SPECIALS"] = num_suffix_specials
if prefill_mode not in (None, ""):
    result["CKPT_SPEED_PREFILL_MODE"] = prefill_mode
if prefill_attn not in (None, ""):
    result["CKPT_SPEED_PREFILL_ATTN"] = prefill_attn
if speed_upper_targets not in (None, ""):
    result["CKPT_SPEED_UPPER_TARGETS"] = speed_upper_targets
if replay_module not in (None, ""):
    result["CKPT_SPEED_REPLAY_MODULE"] = replay_module
if replay_per_layers not in (None, ""):
    result["CKPT_SPEED_REPLAY_PER_LAYERS"] = replay_per_layers
if no_upper_attn not in (None, ""):
    result["CKPT_SPEED_NO_UPPER_ATTN"] = 1 if parse_bool(no_upper_attn) else 0

location_lower = location.lower()
compatibility_markers = (
    "base_sft",
    "tulu3_8b_sft",
    "it_models",
    "model_from_base",
    "model_from_base_official",
)
if (
    result["CKPT_HAS_CHAT_TEMPLATE_JINJA"]
    or result["CKPT_SPEED_ENABLED"]
    or any(marker in location_lower for marker in compatibility_markers)
):
    result["CKPT_TRAIN_IT_COMPATIBLE"] = 1

if errors:
    result["CKPT_METADATA_ERROR"] = "; ".join(errors)

for key in (
    "CKPT_METADATA_FOUND",
    "CKPT_METADATA_SOURCE",
    "CKPT_METADATA_ERROR",
    "CKPT_SPEED_ENABLED",
    "CKPT_SPEED_FUSION_MODE",
    "CKPT_SPEED_ATTENTION_GATE_MODE",
    "CKPT_SPEED_NUM_SUFFIX_SPECIALS",
    "CKPT_SPEED_LOWER_LAYERS",
    "CKPT_SPEED_PREFILL_MODE",
    "CKPT_SPEED_PREFILL_ATTN",
    "CKPT_SPEED_UPPER_TARGETS",
    "CKPT_SPEED_NO_UPPER_ATTN",
    "CKPT_SPEED_REPLAY_MODULE",
    "CKPT_SPEED_REPLAY_PER_LAYERS",
    "CKPT_HAS_CHAT_TEMPLATE_JINJA",
    "CKPT_TRAIN_IT_COMPATIBLE",
):
    emit(key, result[key])
PY
  )"
}

ensure_alpaca_eval_runtime_deps() {
  local import_error=""
  local alpaca_eval_install_spec="alpaca_eval @ git+https://github.com/tatsu-lab/alpaca_eval.git@cd543a149df89434d8a54582c0151c0b945c3d20"

  if ! task_list_contains_alpaca_eval; then
    return
  fi

  if ! import_error="$(
    "${PYTHON_BIN}" - <<'PY' 2>&1 >/dev/null
import importlib

importlib.import_module("alpaca_eval")
PY
  )"; then
    echo "[eval_IT.sh] ERROR: AlpacaEval runtime dependencies are incomplete in ${PYTHON_BIN}." >&2
    if [[ -n "${import_error}" ]]; then
      echo "[eval_IT.sh] Import failure details:" >&2
      printf '%s\n' "${import_error}" >&2
    fi
    echo "[eval_IT.sh] Example fix:" >&2
    echo "[eval_IT.sh]   conda activate ${DEFAULT_CONDA_ENV}" >&2
    if [[ "${import_error}" == *"No module named 'alpaca_eval'"* ]]; then
      echo "[eval_IT.sh]   python -m pip install \"${alpaca_eval_install_spec}\"" >&2
      echo "[eval_IT.sh]   # If the build still fails, retry with: python -m pip install --force-reinstall 'setuptools<80'" >&2
    else
      echo "[eval_IT.sh]   python -m pip install --force-reinstall 'setuptools<80'" >&2
      echo "[eval_IT.sh]   python -m pip install \"${alpaca_eval_install_spec}\"" >&2
    fi
    exit 2
  fi
}

ensure_alpaca_eval_auth() {
  if ! task_list_contains_alpaca_eval; then
    return
  fi

  ensure_alpaca_eval_runtime_deps
  "${PYTHON_BIN}" -m speed.model_gateway
}

sanitize_name() {
  printf '%s' "$1" | tr '/ :@' '_' | tr -cs 'A-Za-z0-9._-' '_'
}

append_see_past_assistant_tag() {
  local tag="$1"
  if is_true "${RESOLVED_SPEED_SEE_PAST_ASSISTANT:-0}"; then
    if [[ "${tag}" == *-seepastassistant ]]; then
      :
    elif [[ "${tag}" == *-seepast ]]; then
      tag="${tag%-seepast}-seepastassistant"
    else
      tag="${tag}-seepastassistant"
    fi
  fi
  printf '%s\n' "${tag}"
}

looks_like_model_dir() {
  local dir="$1"
  [[ -d "${dir}" ]] || return 1
  [[ -f "${dir}/config.json" ]] && return 0
  [[ -f "${dir}/adapter_config.json" ]] && return 0
  [[ -f "${dir}/tokenizer_config.json" ]] && return 0
  [[ -f "${dir}/backbone.json" ]] && return 0
  [[ -f "${dir}/modeling_speed.py" ]] && return 0
  [[ -f "${dir}/modeling_speed.py" ]] && return 0
  [[ -f "${dir}/model.safetensors" ]] && return 0
  [[ -f "${dir}/pytorch_model.bin" ]] && return 0
  return 1
}

resolve_local_model_dir() {
  local input_dir="$1"
  if looks_like_model_dir "${input_dir}"; then
    printf '%s\n' "${input_dir}"
    return
  fi

  local candidate
  for candidate in best_GC best final checkpoint-final; do
    if looks_like_model_dir "${input_dir}/${candidate}"; then
      echo "[eval_IT.sh] Using nested model directory: ${input_dir}/${candidate}" >&2
      printf '%s\n' "${input_dir}/${candidate}"
      return
    fi
  done

  local latest_ckpt=""
  latest_ckpt="$(find "${input_dir}" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1 || true)"
  if [[ -n "${latest_ckpt}" ]]; then
    echo "[eval_IT.sh] Using latest checkpoint directory: ${latest_ckpt}" >&2
    printf '%s\n' "${latest_ckpt}"
    return
  fi

  printf '%s\n' "${input_dir}"
}

warn_if_set() {
  local name="$1"
  local value="${!name:-}"
  case "${value}" in
    ""|0|false|False|FALSE|no|No|NO|off|Off|OFF)
      return
      ;;
  esac
  if [[ -n "${value}" ]]; then
    echo "[eval_IT.sh][warn] ${name} is ignored in local OLMES mode." >&2
  fi
}

normalize_task_token() {
  local token="$1"
  case "${token}" in
    TULU_3_DEV|tulu_3_dev) echo "tulu_3_dev" ;;
    TULU_3_UNSEEN|tulu_3_unseen) echo "tulu_3_unseen" ;;
    *) echo "${token}" ;;
  esac
}

append_tasks() {
  local task
  for task in "$@"; do
    if [[ -n "${task}" ]]; then
      TASK_ARR+=("${task}")
    fi
  done
}

append_alpaca_eval_task_if_enabled() {
  local task="$1"
  if is_true "${LOCAL_INCLUDE_ALPACA_EVAL:-1}"; then
    append_tasks "${task}"
    return
  fi
  echo "[eval_IT.sh][warn] Skipping ${task} because LOCAL_INCLUDE_ALPACA_EVAL=0." >&2
}

normalize_task_group_token() {
  local token="$1"
  local lowered
  lowered="$(printf '%s' "${token}" | tr '[:upper:]' '[:lower:]')"
  case "${lowered}" in
    docqa|doc_qa|doc-qa|qa_doc) echo "docqa" ;;
    math) echo "math" ;;
    coding|code) echo "coding" ;;
    summary|summarization) echo "summary" ;;
    reasoning|reasoning_cot|cot) echo "reasoning" ;;
    knowledge|knowledge_qa|knowledgeqa) echo "knowledge" ;;
    instruction|instruction_following|alignment|chat) echo "instruction" ;;
    all) echo "all" ;;
    tulu_3_dev|dev) echo "tulu_3_dev" ;;
    tulu_3_unseen|unseen) echo "tulu_3_unseen" ;;
    *) echo "${token}" ;;
  esac
}

expand_task_group() {
  local group_name="$1"

  case "${group_name}" in
    docqa)
      append_tasks \
        "drop:chat" \
        "popqa::tulu"
      ;;
    math)
      append_tasks \
        "gsm8k::tulu" \
        "minerva_math::tulu"
      ;;
    coding)
      append_tasks \
        "codex_humaneval::tulu" \
        "codex_humanevalplus::tulu"
      ;;
    summary)
      append_tasks "mmlu:cot::summarize"
      ;;
    reasoning)
      append_tasks "bbh:cot-v1::tulu"
      ;;
    knowledge)
      append_tasks \
        "mmlu:mc::tulu" \
        "truthfulqa::tulu"
      ;;
    instruction)
      append_tasks "ifeval::tulu"
      append_alpaca_eval_task_if_enabled "alpaca_eval_v3::tulu"
      ;;
    all)
      expand_local_task_suite "tulu_3_dev"
      ;;
    tulu_3_dev|tulu_3_unseen)
      expand_local_task_suite "${group_name}"
      ;;
    *)
      TASK_ARR+=("${group_name}")
      ;;
  esac
}

dedupe_tasks() {
  local task
  local deduped=()
  declare -A seen=()

  for task in "${TASK_ARR[@]}"; do
    if [[ -z "${task}" || -n "${seen[${task}]+x}" ]]; then
      continue
    fi
    seen["${task}"]=1
    deduped+=("${task}")
  done

  TASK_ARR=("${deduped[@]}")
}

task_list_contains_alpaca_eval() {
  local task
  for task in "${TASK_ARR[@]}"; do
    if [[ "${task}" == alpaca_eval_* ]]; then
      return 0
    fi
  done
  return 1
}

prepare_local_alpaca_eval_dataset() {
  ALPACA_EVAL_LOCAL_DIR="${ALPACA_EVAL_LOCAL_DIR:-${SCRIPT_DIR}/eval_datasets/alpaca_eval}"
  mkdir -p "${ALPACA_EVAL_LOCAL_DIR}"

  ALPACA_EVAL_LOCAL_DIR_ENV="${ALPACA_EVAL_LOCAL_DIR}" \
  "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

local_dir = Path(Path(__import__("os").environ["ALPACA_EVAL_LOCAL_DIR_ENV"]))
local_dir.mkdir(parents=True, exist_ok=True)

for filename in ("alpaca_eval.json", "alpaca_eval_gpt4_baseline.json"):
    dst = local_dir / filename
    if dst.exists():
        continue
    src = Path(
        hf_hub_download(
            repo_id="tatsu-lab/alpaca_eval",
            revision="2edc6fad8be6b14ea7230aabfd08188da6b8b814",
            filename=filename,
            repo_type="dataset",
        )
    )
    shutil.copy2(src, dst)
PY

  export OE_EVAL_ALPACA_EVAL_LOCAL_DIR="${ALPACA_EVAL_LOCAL_DIR}"
}

expand_local_task_suite() {
  local suite_name="$1"
  local include_alpaca_eval="${LOCAL_INCLUDE_ALPACA_EVAL:-1}"

  case "${suite_name}" in
    tulu_3_dev)
      local tulu_3_dev_tasks=(
        "gsm8k::tulu"
        "bbh:cot-v1::tulu"
        "drop::llama3"
        "drop:chat"
        "minerva_math::tulu"
        "codex_humaneval::tulu"
        "codex_humanevalplus::tulu"
        "ifeval::tulu"
        "popqa::tulu"
        "mmlu:mc::tulu"
        "mmlu:cot::summarize"
        "alpaca_eval_v3::tulu"
        "truthfulqa::tulu"
      )
      local task
      for task in "${tulu_3_dev_tasks[@]}"; do
        if [[ "${task}" == alpaca_eval_* ]] && ! is_true "${include_alpaca_eval}"; then
          echo "[eval_IT.sh][warn] Skipping ${task} in local Slurm mode." >&2
          echo "[eval_IT.sh][warn] Set LOCAL_INCLUDE_ALPACA_EVAL=1 to include it again." >&2
          continue
        fi
        TASK_ARR+=("${task}")
      done
      ;;
    tulu_3_unseen)
      append_tasks \
        "agi_eval_english:0shot_cot::tulu3" \
        "gpqa:0shot_cot::tulu3" \
        "mmlu_pro:0shot_cot::tulu3" \
        "deepmind_math:0shot_cot::tulu3" \
        "bigcodebench_hard::tulu" \
        "gpqa:0shot_cot::llama3.1" \
        "mmlu_pro:cot::llama3.1" \
        "bigcodebench::tulu"
      ;;
    *)
      TASK_ARR+=("${suite_name}")
      ;;
  esac
}

ensure_python_deps() {
  if is_true "${DRY_RUN:-0}"; then
    return
  fi
  if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import huggingface_hub, transformers  # noqa: F401
PY
  then
    echo "[eval_IT.sh] ERROR: missing runtime deps in ${PYTHON_BIN}." >&2
    echo "[eval_IT.sh] Required: transformers, huggingface_hub" >&2
    exit 2
  fi
}

ensure_olmes_runtime_deps() {
  if is_true "${DRY_RUN:-0}"; then
    return
  fi
  local check_mode="$1"
  local import_target="oe_eval.launch"
  local import_error=""
  if [[ "${check_mode}" == "olmes_src" ]]; then
    import_target="olmes"
  fi

  if ! import_error="$(
    IMPORT_TARGET="${import_target}" "${PYTHON_BIN}" - <<'PY' 2>&1 >/dev/null
import importlib
import os

importlib.import_module(os.environ["IMPORT_TARGET"])
importlib.import_module("lm_eval.api.instance")
PY
  )"; then
    echo "[eval_IT.sh] ERROR: OLMES runtime dependencies are incomplete in ${PYTHON_BIN}." >&2
    echo "[eval_IT.sh] Required at minimum: lm_eval and the packages needed by ${import_target}." >&2
    if [[ -n "${import_error}" ]]; then
      echo "[eval_IT.sh] Import failure details:" >&2
      printf '%s\n' "${import_error}" >&2
    fi
    echo "[eval_IT.sh] Example fix:" >&2
    echo "[eval_IT.sh]   conda activate ${DEFAULT_CONDA_ENV}" >&2
    echo "[eval_IT.sh]   python -m pip install -e ${OLMES_DIR} --no-deps" >&2
    echo "[eval_IT.sh]   python -m pip install 'lm_eval==0.4.3'" >&2
    exit 2
  fi
}

prepare_olmes_pythonpath() {
  local olmes_path="$1"

  if is_true "${OLMES_DISABLE_VLLM_IMPORT:-1}"; then
    local stub_root="${TMPDIR:-/tmp}/${USER:-user}/speed_olmes_stubs_${SLURM_JOB_ID:-$$}"
    local stub_pkg="${stub_root}/vllm"
    mkdir -p "${stub_pkg}"
    cat > "${stub_pkg}/__init__.py" <<'PY'
raise ModuleNotFoundError("vllm disabled for SPEED local OLMES HF evaluation")
PY
    export PYTHONPATH="${stub_root}${PYTHONPATH:+:${PYTHONPATH}}"
  fi

  export PYTHONPATH="${olmes_path}${PYTHONPATH:+:${PYTHONPATH}}"
}

setup_olmes_runner() {
  local auto_clone="${AUTO_CLONE_OLMES:-0}"
  if [[ ! -d "${OLMES_DIR}" ]] && is_true "${auto_clone}"; then
    echo "[eval_IT.sh] ERROR: This checkout includes OLMES. Point OLMES_DIR to its olmes directory." >&2
    exit 2
  fi

  if [[ -f "${OLMES_DIR}/pyproject.toml" && -f "${OLMES_DIR}/oe_eval/launch.py" ]]; then
    prepare_olmes_pythonpath "${OLMES_DIR}"
    ensure_olmes_runtime_deps "source"
    OLMES_CMD=("${PYTHON_BIN}" -m oe_eval.launch)
    OLMES_MODE="source"
    return
  fi

  if [[ -f "${OLMES_DIR}/pyproject.toml" && -d "${OLMES_DIR}/src/olmes" ]]; then
    prepare_olmes_pythonpath "${OLMES_DIR}/src"
    ensure_olmes_runtime_deps "olmes_src"
    OLMES_CMD=("${PYTHON_BIN}" -m olmes)
    OLMES_MODE="source"
    return
  fi

  if command -v olmes >/dev/null 2>&1; then
    OLMES_CMD=(olmes)
    OLMES_MODE="installed"
    return
  fi

  echo "[eval_IT.sh] ERROR: OLMES not found." >&2
  echo "[eval_IT.sh] Install the vendored olmes package with: python -m pip install -e ${OLMES_DIR} --no-deps" >&2
  exit 2
}

is_packaged_speed_model_dir() {
  local candidate_dir="$1"
  [[ -d "${candidate_dir}" ]] || return 1
  [[ -f "${candidate_dir}/config.json" ]] || return 1
  [[ -f "${candidate_dir}/modeling_speed.py" || -f "${candidate_dir}/modeling_speed.py" ]] || return 1
  [[ -f "${candidate_dir}/speed_inference.py" ]] || return 1
  return 0
}

infer_local_backbone_ref() {
  local candidate_dir="$1"
  [[ -d "${candidate_dir}" ]] || return 1

  CANDIDATE_DIR_ENV="${candidate_dir}" "${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

candidate = Path(os.environ["CANDIDATE_DIR_ENV"])
checks = (
    ("backbone.json", ("backbone",)),
    ("adapter_config.json", ("base_model_name_or_path",)),
    ("config.json", ("_name_or_path", "name_or_path")),
)
for filename, keys in checks:
    path = candidate / filename
    if not path.is_file():
        continue
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(data, dict):
        continue
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            print(str(value))
            raise SystemExit(0)
raise SystemExit(1)
PY
}

package_speed_local_model() {
  local src_dir="$1"
  local dst_dir="$2"
  local lock_dir="${dst_dir}.lock"
  local tmp_dir="${dst_dir}.tmp.${SLURM_JOB_ID:-$$}.${RANDOM}"
  local wait_secs=0

  mkdir -p "$(dirname "${dst_dir}")"
  while ! mkdir "${lock_dir}" 2>/dev/null; do
    if is_packaged_speed_model_dir "${dst_dir}"; then
      return 0
    fi
    sleep 1
    wait_secs=$((wait_secs + 1))
    if (( wait_secs >= 300 )); then
      echo "[eval_IT.sh] ERROR: timed out waiting for packaging lock: ${lock_dir}" >&2
      return 2
    fi
  done

  if is_packaged_speed_model_dir "${dst_dir}"; then
    rmdir "${lock_dir}" >/dev/null 2>&1 || true
    return 0
  fi

  rm -rf "${tmp_dir}" "${dst_dir}"
  if ! cp -a "${src_dir}" "${tmp_dir}"; then
    rm -rf "${tmp_dir}"
    rmdir "${lock_dir}" >/dev/null 2>&1 || true
    return 1
  fi

  if ! REPO_DIR_FOR_PKG="${REPO_DIR}" \
    PKG_DIR="${tmp_dir}" \
    BACKBONE_MODEL_NAME_ENV="${BACKBONE_MODEL_NAME}" \
    MODELING_FAMILY_ENV="${MODELING_FAMILY}" \
    SPEED_MODELING_PATH_ENV="${SPEED_MODELING_PATH}" \
    MODEL_REVISION_ENV="${MODEL_REVISION}" \
    "${PYTHON_BIN}" - <<'PY'
import os
import sys
from pathlib import Path

repo_dir = Path(os.environ["REPO_DIR_FOR_PKG"])
sys.path.insert(0, str(repo_dir / "SPEED"))

import speed_train  # type: ignore

speed_train._prepare_hf_repo(
    Path(os.environ["PKG_DIR"]),
    model_name=os.environ["BACKBONE_MODEL_NAME_ENV"],
    model_family=os.environ["MODELING_FAMILY_ENV"],
    speed_modeling_path=os.environ["SPEED_MODELING_PATH_ENV"],
    cache_dir=os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME"),
    revision=os.environ.get("MODEL_REVISION_ENV") or None,
    token=os.environ.get("HF_TOKEN") or None,
    local_files_only=False,
)
PY
  then
    rm -rf "${tmp_dir}"
    rmdir "${lock_dir}" >/dev/null 2>&1 || true
    return 1
  fi

  rm -rf "${dst_dir}"
  if ! mv "${tmp_dir}" "${dst_dir}"; then
    rm -rf "${tmp_dir}"
    rmdir "${lock_dir}" >/dev/null 2>&1 || true
    return 1
  fi

  rmdir "${lock_dir}" >/dev/null 2>&1 || true
}

resolve_model_location() {
  VANILLA_MODEL_LOCATION="${VANILLA_MODEL_LOCATION:-${MODEL_ROOT}/base_sft-vanilla}"
  SPEED_MODEL_LOCATION="${SPEED_MODEL_LOCATION:-${MODEL_ROOT}/base_sft-speed-k16}"
  MODEL_LOCATION="${MODEL_LOCATION:-}"
  MODEL_SOURCE="${MODEL_SOURCE:-auto}" # auto, local, or hf
  MODEL_NAME="${MODEL_NAME:-}"
  FUSION_MODE="${FUSION_MODE:-auto}"
  ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-auto}"
  MODEL_REVISION="${MODEL_REVISION:-main}"
  BACKBONE_MODEL_NAME="${BACKBONE_MODEL_NAME:-}"
  _SPEED_MODELING_FAMILY_SOURCE="${MODEL_LOCATION:-${MODEL_NAME:-${SPEED_MODEL_LOCATION:-${VANILLA_MODEL_LOCATION:-}}}}"
  MODELING_FAMILY="${MODELING_FAMILY:-$(speed_infer_modeling_family "${_SPEED_MODELING_FAMILY_SOURCE}")}"
  SPEED_MODELING_PATH="${SPEED_MODELING_PATH:-$(speed_modeling_path_for_family "${MODELING_FAMILY}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}")}"
  PACKAGE_SPEED_LOCAL="${PACKAGE_SPEED_LOCAL:-1}"
  FORCE_REPACKAGE="${FORCE_REPACKAGE:-0}"
  PACKAGED_MODEL_ROOT="${PACKAGED_MODEL_ROOT:-${SPEED_EVAL_MODEL_PACKAGES_ROOT}}"
  CKPT_METADATA_FOUND="${CKPT_METADATA_FOUND:-0}"
  CKPT_METADATA_SOURCE="${CKPT_METADATA_SOURCE:-}"
  CKPT_METADATA_ERROR="${CKPT_METADATA_ERROR:-}"
  CKPT_SPEED_ENABLED="${CKPT_SPEED_ENABLED:-0}"
  CKPT_SPEED_FUSION_MODE="${CKPT_SPEED_FUSION_MODE:-}"
  CKPT_SPEED_ATTENTION_GATE_MODE="${CKPT_SPEED_ATTENTION_GATE_MODE:-}"
  CKPT_SPEED_NUM_SUFFIX_SPECIALS="${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-}"
  CKPT_SPEED_LOWER_LAYERS="${CKPT_SPEED_LOWER_LAYERS:-}"
  CKPT_SPEED_PREFILL_MODE="${CKPT_SPEED_PREFILL_MODE:-}"
  CKPT_SPEED_PREFILL_ATTN="${CKPT_SPEED_PREFILL_ATTN:-}"
  CKPT_SPEED_UPPER_TARGETS="${CKPT_SPEED_UPPER_TARGETS:-}"
  CKPT_SPEED_NO_UPPER_ATTN="${CKPT_SPEED_NO_UPPER_ATTN:-}"
  CKPT_SPEED_REPLAY_MODULE="${CKPT_SPEED_REPLAY_MODULE:-}"
  CKPT_SPEED_REPLAY_PER_LAYERS="${CKPT_SPEED_REPLAY_PER_LAYERS:-}"
  CKPT_HAS_CHAT_TEMPLATE_JINJA="${CKPT_HAS_CHAT_TEMPLATE_JINJA:-0}"
  CKPT_TRAIN_IT_COMPATIBLE="${CKPT_TRAIN_IT_COMPATIBLE:-0}"
  RESOLVED_FUSION_MODE="${FUSION_MODE:-auto}"
  RESOLVED_FUSION_PATH_SOURCE="${RESOLVED_FUSION_PATH_SOURCE:-unchanged}"
  RESOLVED_ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-auto}"
  RESOLVED_ATTENTION_GATE_PATH_SOURCE="${RESOLVED_ATTENTION_GATE_PATH_SOURCE:-unchanged}"
  RESOLVED_ATTENTION_GATE_MODEL_LOCATION="${RESOLVED_ATTENTION_GATE_MODEL_LOCATION:-}"

  if [[ -z "${MODEL_LOCATION}" ]]; then
    if [[ "${RESOLVED_INFERENCE_MODE}" == "vanilla" ]]; then
      MODEL_LOCATION="${VANILLA_MODEL_LOCATION}"
    else
      MODEL_LOCATION="${SPEED_MODEL_LOCATION}"
    fi
  fi

  if [[ -z "${MODEL_LOCATION}" ]]; then
    echo "[eval_IT.sh] ERROR: MODEL_LOCATION is empty." >&2
    exit 2
  fi

  if [[ "${MODEL_SOURCE}" == "auto" ]]; then
    case "${MODEL_LOCATION}" in
      /*) MODEL_SOURCE="local" ;;
      *) MODEL_SOURCE="hf" ;;
    esac
  fi

  local requested_attention_gate_mode base_model_location_for_fusion
  requested_attention_gate_mode="$(normalize_attention_gate_mode "${ATTENTION_GATE_MODE}")" || {
    echo "[eval_IT.sh] ERROR: unknown ATTENTION_GATE_MODE=${ATTENTION_GATE_MODE}. Use auto, off, or sdpa_sigmoid." >&2
    exit 2
  }
  base_model_location_for_fusion="${MODEL_LOCATION}"
  if model_location_has_attention_gate_suffix "${MODEL_LOCATION}"; then
    validate_model_location_attention_gate_suffix "${MODEL_LOCATION}" "${requested_attention_gate_mode}"
    base_model_location_for_fusion="$(strip_attention_gate_suffix "${MODEL_LOCATION}")"
    if [[ "${requested_attention_gate_mode}" == "auto" ]]; then
      requested_attention_gate_mode="sdpa_sigmoid"
    fi
  fi

  resolve_fusion_model_location "${base_model_location_for_fusion}" "${MODEL_SOURCE}"
  MODEL_LOCATION="${RESOLVED_FUSION_MODEL_LOCATION}"
  resolve_attention_gate_model_location "${MODEL_LOCATION}" "${MODEL_SOURCE}" "${requested_attention_gate_mode}"
  MODEL_LOCATION="${RESOLVED_ATTENTION_GATE_MODEL_LOCATION}"

  if [[ -z "${MODEL_NAME}" ]]; then
    MODEL_NAME="$(sanitize_name "${MODEL_LOCATION}")"
  fi

  EVAL_MODEL_LOCATION="${MODEL_LOCATION}"

  if [[ "${MODEL_SOURCE}" == "local" ]]; then
    if [[ ! -d "${MODEL_LOCATION}" ]]; then
      echo "[eval_IT.sh] ERROR: local model dir not found: ${MODEL_LOCATION}" >&2
      exit 2
    fi
    EVAL_MODEL_LOCATION="$(realpath "${MODEL_LOCATION}")"
    EVAL_MODEL_LOCATION="$(resolve_local_model_dir "${EVAL_MODEL_LOCATION}")"

    local inferred_backbone_ref=""
    inferred_backbone_ref="$(infer_local_backbone_ref "${EVAL_MODEL_LOCATION}" 2>/dev/null || true)"
    if [[ -n "${inferred_backbone_ref}" ]]; then
      if [[ -z "${BACKBONE_MODEL_NAME:-}" ]]; then
        BACKBONE_MODEL_NAME="${inferred_backbone_ref}"
      fi
    fi
  fi

  detect_checkpoint_metadata "${EVAL_MODEL_LOCATION}" "${MODEL_SOURCE}"
  validate_detected_fusion_metadata "${MODEL_LOCATION}"
  validate_detected_attention_gate_metadata "${MODEL_LOCATION}"

  local ckpt_attention_gate_mode=""
  if [[ -n "${CKPT_SPEED_ATTENTION_GATE_MODE:-}" ]]; then
    ckpt_attention_gate_mode="$(normalize_attention_gate_mode "${CKPT_SPEED_ATTENTION_GATE_MODE}")" || {
      echo "[eval_IT.sh] ERROR: checkpoint metadata attention gate mode '${CKPT_SPEED_ATTENTION_GATE_MODE}' is invalid." >&2
      exit 2
    }
    CKPT_SPEED_ATTENTION_GATE_MODE="${ckpt_attention_gate_mode}"
  fi

  if ! is_true "${ATTENTION_GATE_MODE_EXPLICIT:-0}" && [[ -n "${ckpt_attention_gate_mode}" ]]; then
    RESOLVED_ATTENTION_GATE_MODE="${ckpt_attention_gate_mode}"
    RESOLVED_ATTENTION_GATE_PATH_SOURCE="checkpoint_metadata"
  elif [[ "${RESOLVED_ATTENTION_GATE_MODE:-auto}" == "auto" ]]; then
    if model_location_has_attention_gate_suffix "${MODEL_LOCATION}"; then
      RESOLVED_ATTENTION_GATE_MODE="sdpa_sigmoid"
    else
      RESOLVED_ATTENTION_GATE_MODE="off"
    fi
  fi

  if is_true "${CKPT_SPEED_ENABLED:-0}"; then
    if ! is_true "${LOWER_LAYERS_EXPLICIT:-0}" && [[ -n "${CKPT_SPEED_LOWER_LAYERS:-}" ]]; then
      RESOLVED_LOWER_LAYERS="${CKPT_SPEED_LOWER_LAYERS}"
    fi
    if ! is_true "${PREFILL_ATTN_EXPLICIT:-0}" && [[ -n "${CKPT_SPEED_PREFILL_ATTN:-}" ]]; then
      RESOLVED_PREFILL_ATTN="${CKPT_SPEED_PREFILL_ATTN}"
    fi
    if ! is_true "${SPEED_UPPER_TARGETS_EXPLICIT:-0}"; then
      if [[ -n "${CKPT_SPEED_UPPER_TARGETS:-}" ]]; then
        RESOLVED_SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${CKPT_SPEED_UPPER_TARGETS}")"
      fi
    fi
    if ! is_true "${NO_UPPER_ATTN_EXPLICIT:-0}" && [[ -n "${CKPT_SPEED_NO_UPPER_ATTN:-}" ]]; then
      RESOLVED_NO_UPPER_ATTN="${CKPT_SPEED_NO_UPPER_ATTN}"
    fi
    if ! is_true "${REPLAY_MODULE_EXPLICIT:-0}" && [[ -n "${CKPT_SPEED_REPLAY_MODULE:-}" ]]; then
      RESOLVED_REPLAY_MODULE="$(normalize_replay_module "${CKPT_SPEED_REPLAY_MODULE}")" || {
        echo "[eval_IT.sh] ERROR: checkpoint metadata replay module '${CKPT_SPEED_REPLAY_MODULE}' is invalid." >&2
        exit 2
      }
    fi
    if ! is_true "${REPLAY_PER_LAYERS_EXPLICIT:-0}" && [[ -n "${CKPT_SPEED_REPLAY_PER_LAYERS:-}" ]]; then
      RESOLVED_REPLAY_PER_LAYERS="$(normalize_replay_per_layers "${CKPT_SPEED_REPLAY_PER_LAYERS}")" || {
        echo "[eval_IT.sh] ERROR: checkpoint metadata replay_per_layers '${CKPT_SPEED_REPLAY_PER_LAYERS}' is invalid." >&2
        exit 2
      }
    fi
  fi

  if [[ "${RESOLVED_INFERENCE_MODE}" == "speed" ]]; then
    if [[ -z "${RESOLVED_REPLAY_MODULE:-}" ]]; then
      RESOLVED_REPLAY_MODULE="none"
    fi
    if [[ -z "${RESOLVED_REPLAY_PER_LAYERS:-}" ]]; then
      RESOLVED_REPLAY_PER_LAYERS="-1"
    fi
    if is_true "${RESOLVED_NO_UPPER_ATTN:-0}" && [[ "${RESOLVED_REPLAY_MODULE}" != "none" ]]; then
      echo "[eval_IT.sh] ERROR: REPLAY_MODULE=${RESOLVED_REPLAY_MODULE} cannot be combined with NO_UPPER_ATTN=1." >&2
      exit 2
    fi
    if is_true "${RESOLVED_SPEED_SEE_PAST_ASSISTANT:-0}" && [[ "${RESOLVED_REPLAY_MODULE}" != "none" ]]; then
      echo "[eval_IT.sh] ERROR: SPEED_SEE_PAST_ASSISTANT=1 cannot be combined with REPLAY_MODULE=${RESOLVED_REPLAY_MODULE}." >&2
      echo "[eval_IT.sh]        Keeping user prompts out of upper layers requires REPLAY_MODULE=none." >&2
      exit 2
    fi
  fi

  if [[ "${MODEL_SOURCE}" == "local" && "${RESOLVED_INFERENCE_MODE}" != "vanilla" && "${RESOLVED_INFERENCE_ENGINE}" == "hf" ]]; then
    local needs_package=0
    local modeling_adapter=""
    if [[ -f "${EVAL_MODEL_LOCATION}/modeling_speed.py" ]]; then
      modeling_adapter="${EVAL_MODEL_LOCATION}/modeling_speed.py"
    elif [[ -f "${EVAL_MODEL_LOCATION}/modeling_speed.py" ]]; then
      modeling_adapter="${EVAL_MODEL_LOCATION}/modeling_speed.py"
    fi
    if [[ -z "${modeling_adapter}" ]]; then
      needs_package=1
    fi
    if [[ -n "${modeling_adapter}" ]]; then
      if grep -q "from speed_inference import load_speed_model" "${modeling_adapter}"; then
        needs_package=1
      fi
    fi
    if [[ ! -f "${EVAL_MODEL_LOCATION}/speed_inference.py" ]]; then
      needs_package=1
    else
      local attach_name="_attach_speed_generate"
      if ! grep -q "${attach_name}" "${EVAL_MODEL_LOCATION}/speed_inference.py"; then
        needs_package=1
      fi
    fi
    if is_true "${FORCE_REPACKAGE}"; then
      needs_package=1
    fi

    if (( needs_package == 1 )); then
      if ! is_true "${PACKAGE_SPEED_LOCAL}"; then
        echo "[eval_IT.sh] ERROR: local SPEED checkpoint is not packaged for HF loading: ${EVAL_MODEL_LOCATION}" >&2
        echo "[eval_IT.sh]        Re-run with PACKAGE_SPEED_LOCAL=1 or package it manually." >&2
        exit 2
      fi
      local pkg_name
      pkg_name="$(sanitize_name "$(basename "${EVAL_MODEL_LOCATION}")")_olmes_pkg"
      local pkg_dir="${PACKAGED_MODEL_ROOT}/${pkg_name}"
      if ! is_true "${FORCE_REPACKAGE}" && is_packaged_speed_model_dir "${pkg_dir}"; then
        echo "[eval_IT.sh] Reusing packaged local SPEED checkpoint"
        echo "[eval_IT.sh]   dst=${pkg_dir}"
      else
        echo "[eval_IT.sh] Packaging local SPEED checkpoint for evaluation"
        echo "[eval_IT.sh]   src=${EVAL_MODEL_LOCATION}"
        echo "[eval_IT.sh]   dst=${pkg_dir}"
        package_speed_local_model "${EVAL_MODEL_LOCATION}" "${pkg_dir}"
      fi
      EVAL_MODEL_LOCATION="${pkg_dir}"
    fi
  fi
}

build_task_list() {
  OE_EVAL_TASK_SUITE="${OE_EVAL_TASK_SUITE:-TULU_3_DEV}"
  OE_EVAL_TASKS="${OE_EVAL_TASKS:-}"
  TASK="${TASK:-}"
  RESUME_FROM_OUTPUT_DIR="${RESUME_FROM_OUTPUT_DIR:-}"
  TASK_ARR=()

  if [[ -n "${OE_EVAL_TASKS}" ]]; then
    local IFS=','
    read -r -a raw_tasks <<< "${OE_EVAL_TASKS}"
    for task in "${raw_tasks[@]}"; do
      task="${task## }"
      task="${task%% }"
      if [[ -n "${task}" ]]; then
        TASK_ARR+=("${task}")
      fi
    done
  elif [[ -n "${TASK}" ]]; then
    local task_groups_raw
    task_groups_raw="${TASK//,/ }"
    read -r -a task_group_tokens <<< "${task_groups_raw}"
    for token in "${task_group_tokens[@]}"; do
      local norm
      norm="$(normalize_task_group_token "${token}")"
      if [[ -n "${norm}" ]]; then
        expand_task_group "${norm}"
      fi
    done
  else
    read -r -a suite_tokens <<< "${OE_EVAL_TASK_SUITE}"
    for token in "${suite_tokens[@]}"; do
      local norm
      norm="$(normalize_task_token "${token}")"
      case "${norm}" in
        tulu_3_dev|tulu_3_unseen)
          expand_local_task_suite "${norm}"
          ;;
        SAFETY_EVAL|SAFETY_EVAL_REASONING|safety::olmo3|safety_reasoning::olmo3)
          echo "[eval_IT.sh] ERROR: safety evals are not wired in this local Slurm script." >&2
          exit 2
          ;;
        *)
          TASK_ARR+=("${norm}")
          ;;
      esac
    done
  fi

  dedupe_tasks

  if (( ${#TASK_ARR[@]} == 0 )); then
    echo "[eval_IT.sh] ERROR: no tasks selected." >&2
    exit 2
  fi

  if [[ -n "${RESUME_FROM_OUTPUT_DIR}" && ! -d "${RESUME_FROM_OUTPUT_DIR}" ]]; then
    echo "[eval_IT.sh] ERROR: RESUME_FROM_OUTPUT_DIR does not exist: ${RESUME_FROM_OUTPUT_DIR}" >&2
    exit 2
  fi
}

dataset_default_split() {
  case "$1" in
    nq) printf 'dev\n' ;;
    omni_math) printf 'test\n' ;;
    mathbench) printf 'test\n' ;;
    bigcodebench) printf '%s\n' "${BIGCODEBENCH_SPLIT:-v0.1.4}" ;;
    longbench)
      case "${LONGBENCH_DATASET:-THUDM/LongBench}" in
        *LongBench-v2*) printf 'train\n' ;;
        *) printf 'test\n' ;;
      esac
      ;;
    hotpotqa|triviaqa|cnn_dailymail|sniah) printf 'validation\n' ;;
    *)
      echo "[eval_IT.sh] ERROR: unsupported downstream dataset '$1'." >&2
      exit 2
      ;;
  esac
}

build_downstream_dataset_list() {
  DOWNSTREAM_DATASETS_RAW="${DOWNSTREAM_DATASETS:-${DATASETS:-${DATASET:-hotpotqa nq triviaqa cnn_dailymail sniah}}}"
  DOWNSTREAM_DATASETS_RAW="${DOWNSTREAM_DATASETS_RAW//,/ }"
  read -r -a raw_dataset_arr <<< "${DOWNSTREAM_DATASETS_RAW}"

  DATASET_ARR=()
  local ds
  local ds_canonical
  local -A seen_datasets=()
  for ds in "${raw_dataset_arr[@]}"; do
    [[ -n "${ds}" ]] || continue
    case "${ds}" in
      hotpotqa|nq|triviaqa|cnn_dailymail|sniah)
        ds_canonical="${ds}"
        ;;
      omni_math|omni-math|omnimath|KbsdJames/Omni-MATH)
        ds_canonical="omni_math"
        ;;
      mathbench|MathBench|open-compass/MathBench|https://github.com/open-compass/MathBench)
        ds_canonical="mathbench"
        ;;
      bigcodebench|bigcode|bcb|bigcodebench:v0.1.4::tulu|bigcode/bigcodebench)
        ds_canonical="bigcodebench"
        ;;
      longbench|longbench_v1|longbench-v1|LongBench|THUDM/LongBench|longbench_v2|longbench-v2|THUDM/LongBench-v2)
        ds_canonical="longbench"
        ;;
      *)
        echo "[eval_IT.sh] ERROR: unsupported downstream dataset '${ds}'." >&2
        exit 2
        ;;
    esac
    if [[ -n "${seen_datasets[${ds_canonical}]+x}" ]]; then
      continue
    fi
    DATASET_ARR+=("${ds_canonical}")
    seen_datasets["${ds_canonical}"]=1
  done

  if (( ${#DATASET_ARR[@]} == 0 )); then
    echo "[eval_IT.sh] ERROR: no downstream datasets selected." >&2
    exit 2
  fi
}

ensure_downstream_runtime_deps() {
  if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import datasets, huggingface_hub, transformers  # noqa: F401
PY
  then
    echo "[eval_IT.sh] ERROR: downstream runtime deps are missing in ${PYTHON_BIN}." >&2
    echo "[eval_IT.sh] Required: datasets, transformers, huggingface_hub" >&2
    echo "[eval_IT.sh] Repair the SPEED environment with:" >&2
    echo "[eval_IT.sh]   bash ${REPO_DIR}/scripts/setup_env.sh" >&2
    echo "[eval_IT.sh] Minimal repair for this specific error:" >&2
    echo "[eval_IT.sh]   ${PYTHON_BIN} -m pip install 'datasets>=3.1,<4' 'transformers>=4.57,<5' 'huggingface_hub>=0.30,<1.0' 'fsspec==2023.5.0'" >&2
    exit 2
  fi
}

resolve_downstream_max_new_tokens() {
  local dataset="$1"
  local default_value="${MAX_NEW_TOKENS:-10000}"

  if [[ "${dataset}" == "longbench" ]]; then
    printf '%s\n' "${LONGBENCH_MAX_NEW_TOKENS:-512}"
    return
  fi

  if is_true "${MAX_NEW_TOKENS_EXPLICIT:-0}"; then
    printf '%s\n' "${default_value}"
    return
  fi

  case "${dataset}" in
    cnn_dailymail)
      printf '%s\n' "${CNNDM_MAX_NEW_TOKENS:-${SUMMARY_MAX_NEW_TOKENS:-256}}"
      ;;
    omni_math)
      printf '%s\n' "${OMNI_MATH_MAX_NEW_TOKENS:-${MATH_MAX_NEW_TOKENS:-${default_value}}}"
      ;;
    mathbench)
      printf '%s\n' "${MATHBENCH_MAX_NEW_TOKENS:-${MATH_MAX_NEW_TOKENS:-${default_value}}}"
      ;;
    bigcodebench)
      printf '%s\n' "${BIGCODEBENCH_MAX_NEW_TOKENS:-${CODE_MAX_NEW_TOKENS:-1024}}"
      ;;
    *)
      printf '%s\n' "${default_value}"
      ;;
  esac
}

resolve_downstream_max_samples() {
  local dataset="$1"
  local requested
  case "${dataset}" in
    mathbench)
      requested="${MATHBENCH_MAX_SAMPLES:-${MAX_SAMPLES:-1000}}"
      if [[ "${requested}" =~ ^[0-9]+$ ]] && (( requested <= 0 )); then
        printf '1000\n'
      elif [[ "${requested}" =~ ^[0-9]+$ ]] && (( requested > 1000 )); then
        printf '1000\n'
      else
        printf '%s\n' "${requested}"
      fi
      ;;
    *)
      printf '%s\n' "${MAX_SAMPLES:-1000}"
      ;;
  esac
}

resolve_downstream_fewshot_split() {
  local dataset="$1"
  case "${dataset}" in
    omni_math)
      printf '%s\n' "${OMNI_MATH_FEWSHOT_SPLIT:-test}"
      ;;
    mathbench)
      printf '%s\n' "${MATHBENCH_FEWSHOT_SPLIT:-test}"
      ;;
    bigcodebench)
      printf '%s\n' "${BIGCODEBENCH_FEWSHOT_SPLIT:-${BIGCODEBENCH_SPLIT:-v0.1.4}}"
      ;;
    *)
      printf '%s\n' "${FEWSHOT_SPLIT:-train}"
      ;;
  esac
}

resolve_downstream_num_fewshot() {
  local dataset="$1"
  local default_value="${NUM_FEWSHOT:-0}"

  case "${dataset}" in
    sniah|longbench)
      printf '0\n'
      ;;
    *)
      printf '%s\n' "${default_value}"
      ;;
  esac
}

dataset_in_list() {
  local needle="$1"
  local list="$2"
  local item

  list="${list//,/ }"
  for item in ${list}; do
    if [[ "${item}" == "all" || "${item}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

resolve_downstream_fewshot_source() {
  local dataset="$1"
  local default_source="${FEWSHOT_SOURCE:-dataset}"
  local train_jsonl_datasets="${FEWSHOT_TRAIN_JSONL_DATASETS:-hotpotqa,nq,triviaqa}"

  if [[ "${dataset}" == "mathbench" ]]; then
    printf '%s\n' "${MATHBENCH_FEWSHOT_SOURCE:-dataset}"
    return
  fi

  case "${default_source}" in
    train|train_jsonl|prepared_jsonl)
      if dataset_in_list "${dataset}" "${train_jsonl_datasets}"; then
        printf '%s\n' "${default_source}"
      else
        printf 'dataset\n'
      fi
      ;;
    *)
      printf '%s\n' "${default_source}"
      ;;
  esac
}

resolve_downstream_fewshot_answer_file() {
  local dataset="$1"
  if [[ "${dataset}" == "mathbench" ]]; then
    printf '%s\n' "${MATHBENCH_FEWSHOT_ANSWER_FILE:-${FEWSHOT_ANSWER_FILE:-}}"
    return
  fi
  printf '%s\n' "${FEWSHOT_ANSWER_FILE:-}"
}

run_downstream_eval() {
  if [[ -z "${PROMPT_TEMPLATE_MODE_EXPLICIT+x}" ]]; then
    if [[ -n "${PROMPT_TEMPLATE_MODE+x}" ]]; then
      PROMPT_TEMPLATE_MODE_EXPLICIT=1
    else
      PROMPT_TEMPLATE_MODE_EXPLICIT=0
    fi
  fi
  if [[ -z "${USE_DOCS_EXPLICIT+x}" ]]; then
    if [[ -n "${USE_DOCS+x}" ]]; then
      USE_DOCS_EXPLICIT=1
    else
      USE_DOCS_EXPLICIT=0
    fi
  fi

  PROMPT_TEMPLATE_MODE="${PROMPT_TEMPLATE_MODE:-default}"
  if [[ -z "${PROMPT_TEMPLATE_MODE}" ]]; then
    PROMPT_TEMPLATE_MODE="default"
  fi

  MAX_SAMPLES="${MAX_SAMPLES:-1000}"
  MAX_DOC_TOKENS="${MAX_DOC_TOKENS:-100000}"
  USE_DOCS="${USE_DOCS:-1}"
  HOTPOT_CONFIG="${HOTPOT_CONFIG:-distractor}"
  HOTPOT_CONTEXT_MODE="${HOTPOT_CONTEXT_MODE:-full}"
  NQ_DATASET="${NQ_DATASET:-Tevatron/wikipedia-nq}"
  NQ_CONFIG="${NQ_CONFIG:-}"
  NQ_PASSAGE_USAGE="${NQ_PASSAGE_USAGE:-all}"
  NQ_SHUFFLE_PASSAGES="${NQ_SHUFFLE_PASSAGES:-1}"
  NQ_SHUFFLE_SEED="${NQ_SHUFFLE_SEED:-42}"
  TRIVIAQA_CONFIG="${TRIVIAQA_CONFIG:-rc}"
  TRIVIAQA_DOC_SOURCE="${TRIVIAQA_DOC_SOURCE:-auto}"
  TRIVIAQA_MAX_DOCS="${TRIVIAQA_MAX_DOCS:-0}"
  CNNDM_DATASET="${CNNDM_DATASET:-abisee/cnn_dailymail}"
  CNNDM_CONFIG="${CNNDM_CONFIG:-3.0.0}"
  SNIAH_DATASET="${SNIAH_DATASET:-tonychenxyz/ruler-full}"
  SNIAH_CONFIG="${SNIAH_CONFIG:-plain}"
  SNIAH_TASK="${SNIAH_TASK:-niah_single}"
  SNIAH_CONTEXT_LENGTH="${SNIAH_CONTEXT_LENGTH:-0}"
  SNIAH_SHUFFLE="${SNIAH_SHUFFLE:-1}"
  SNIAH_SHUFFLE_SEED="${SNIAH_SHUFFLE_SEED:-42}"
  SNIAH_STRATIFY="${SNIAH_STRATIFY:-1}"
  SNIAH_DOC_TOKENS_MAX="${SNIAH_DOC_TOKENS_MAX:-0}"
  OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
  OMNI_MATH_CONFIG="${OMNI_MATH_CONFIG:-}"
  MATHBENCH_DATA_DIR="${MATHBENCH_DATA_DIR:-}"
  MATHBENCH_DATA_URL="${MATHBENCH_DATA_URL:-https://github.com/open-compass/MathBench/files/15384594/mathbench_v1.zip}"
  MATHBENCH_SAMPLE_SEED="${MATHBENCH_SAMPLE_SEED:-${FEWSHOT_SEED:-1234}}"
  NEMOTRON_MATH_DATASET="${NEMOTRON_MATH_DATASET:-nvidia/Nemotron-Math-v2}"
  NEMOTRON_MATH_CONFIG="${NEMOTRON_MATH_CONFIG:-default}"
  NEMOTRON_MATH_SPLITS="${NEMOTRON_MATH_SPLITS:-high_part00 high_part01 high_part02}"
  BIGCODEBENCH_DATASET="${BIGCODEBENCH_DATASET:-bigcode/bigcodebench}"
  BIGCODEBENCH_CONFIG="${BIGCODEBENCH_CONFIG:-default}"
  BIGCODEBENCH_PROMPT_VARIANT="${BIGCODEBENCH_PROMPT_VARIANT:-instruct}"
  BIGCODEBENCH_TIMEOUT="${BIGCODEBENCH_TIMEOUT:-10}"
  BIGCODEBENCH_RUN_TESTS="${BIGCODEBENCH_RUN_TESTS:-1}"
  LONGBENCH_DATASET="${LONGBENCH_DATASET:-THUDM/LongBench}"
  LONGBENCH_CONFIG="${LONGBENCH_CONFIG:-}"
  LONGBENCH_PROMPT_STYLE="${LONGBENCH_PROMPT_STYLE:-official}"
  LONGBENCH_COT_MAX_NEW_TOKENS="${LONGBENCH_COT_MAX_NEW_TOKENS:-1024}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-10000}"
  NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
  FEWSHOT_SEED="${FEWSHOT_SEED:-1234}"
  FEWSHOT_SPLIT="${FEWSHOT_SPLIT:-train}"
  FEWSHOT_FORMAT="${FEWSHOT_FORMAT:-multi_turn}"
  FEWSHOT_SOURCE="${FEWSHOT_SOURCE:-dataset}"
  FEWSHOT_FILE="${FEWSHOT_FILE:-}"
  FEWSHOT_TRAIN_JSONL_DATASETS="${FEWSHOT_TRAIN_JSONL_DATASETS:-hotpotqa,nq,triviaqa}"
  FEWSHOT_ANSWER_FILE="${FEWSHOT_ANSWER_FILE:-}"
  QA_MAX_NEW_TOKENS="${QA_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
  DOCQA_MAX_NEW_TOKENS="${DOCQA_MAX_NEW_TOKENS:-${QA_MAX_NEW_TOKENS}}"
  SUMMARY_MAX_NEW_TOKENS="${SUMMARY_MAX_NEW_TOKENS:-256}"
  CNNDM_MAX_NEW_TOKENS="${CNNDM_MAX_NEW_TOKENS:-${SUMMARY_MAX_NEW_TOKENS}}"
  SNIAH_MAX_NEW_TOKENS="${SNIAH_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
  MIN_LENGTH="${MIN_LENGTH:-1}"
  STOP_SEQUENCE_PRESET="${STOP_SEQUENCE_PRESET:-auto}"
  TEMPERATURE="${TEMPERATURE:-0.0}"
  TOP_P="${TOP_P:-1.0}"
  TOP_K="${TOP_K:-0}"
  DO_SAMPLE="${DO_SAMPLE:-0}"
  DTYPE="${DTYPE:-bf16}"
  ATTN_IMPL="${ATTN_IMPL:-auto}"
  FORCE_EAGER="${FORCE_EAGER:-0}"
  ENABLE_THINKING="${ENABLE_THINKING:-auto}"
  NUMBER_OF_LORA="${NUMBER_OF_LORA:-1}"
  USE_TRAIN_LORA="${USE_TRAIN_LORA:-1}"
  PRUNE_METHOD="${PRUNE_METHOD:-none}"
  PRUNE_KEEP_LAYERS="${PRUNE_KEEP_LAYERS:-0}"
  PRUNE_KEEP_STRATEGY="${PRUNE_KEEP_STRATEGY:-lower}"
  STRUCTURED_GATE_PATH="${STRUCTURED_GATE_PATH:-}"
  STRUCTURED_GATE_THRESHOLD="${STRUCTURED_GATE_THRESHOLD:-0.5}"
  STRUCTURED_GATE_HARD="${STRUCTURED_GATE_HARD:-1}"
  STRUCTURED_GATE_ATTN_ONLY="${STRUCTURED_GATE_ATTN_ONLY:-0}"
  STRUCTURED_GATE_MLP_ONLY="${STRUCTURED_GATE_MLP_ONLY:-0}"
  STRUCTURED_GATE_AUTO_NO_UPPER_ATTN="${STRUCTURED_GATE_AUTO_NO_UPPER_ATTN:-1}"
  USE_TRAIN_PRUNE="${USE_TRAIN_PRUNE:-1}"
  SPECIALS="${SPECIALS:-0}"
  ANSWER_EXTRACT="${ANSWER_EXTRACT:-boxed_or_last_line}"
  LOG_CUDA_MEM="${LOG_CUDA_MEM:-0}"
  LOG_CUDA_MEM_EVERY="${LOG_CUDA_MEM_EVERY:-1}"
  EMPTY_CACHE_EACH_SAMPLE="${EMPTY_CACHE_EACH_SAMPLE:-0}"
  BERTSCORE_MODEL="${BERTSCORE_MODEL:-roberta-large}"
  BERTSCORE_LANG="${BERTSCORE_LANG:-en}"
  BERTSCORE_RESCALE="${BERTSCORE_RESCALE:-1}"
  VLLM_BATCH_SIZE="${VLLM_BATCH_SIZE:-${BATCH_SIZE:-0}}"
  case "$(printf '%s' "${VLLM_BATCH_SIZE}" | tr '[:upper:]' '[:lower:]')" in
    auto|dynamic|full)
      VLLM_BATCH_SIZE="0"
      ;;
  esac
  VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-1}"
  VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.95}"
  VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-0}"
  VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-0}"
  VLLM_CONTEXT_OVERHEAD_TOKENS="${VLLM_CONTEXT_OVERHEAD_TOKENS:-2048}"
  VLLM_DTYPE="${VLLM_DTYPE:-auto}"
  VLLM_OPTIMIZATION_PROFILE="${VLLM_OPTIMIZATION_PROFILE:-${SPEED_VLLM_OPTIMIZATION_PROFILE:-safe}}"
  if [[ -z "${VLLM_ENFORCE_EAGER+x}" && "${VLLM_OPTIMIZATION_PROFILE}" == "graph" ]]; then
    VLLM_ENFORCE_EAGER=0
  else
    VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
  fi
  VLLM_ENABLE_CHUNKED_PREFILL="${VLLM_ENABLE_CHUNKED_PREFILL:-1}"
  VLLM_USE_INSTALLED="${VLLM_USE_INSTALLED:-0}"
  VLLM_REPETITION_DETECTION_MAX_PATTERN_SIZE="${VLLM_REPETITION_DETECTION_MAX_PATTERN_SIZE:-0}"
  VLLM_REPETITION_DETECTION_MIN_PATTERN_SIZE="${VLLM_REPETITION_DETECTION_MIN_PATTERN_SIZE:-8}"
  VLLM_REPETITION_DETECTION_MIN_COUNT="${VLLM_REPETITION_DETECTION_MIN_COUNT:-3}"
  DRY_RUN="${DRY_RUN:-0}"
  OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT}}"
  OUTPUT_DIR="${OUTPUT_DIR:-}"
  INFERENCE_ENGINE="${INFERENCE_ENGINE:-${RESOLVED_INFERENCE_ENGINE:-hf}}"
  MODEL_TYPE="${MODEL_TYPE:-hf}"

  if [[ "${MODEL_TYPE}" != "hf" ]]; then
    echo "[eval_IT.sh] ERROR: unsupported MODEL_TYPE=${MODEL_TYPE}. Use hf." >&2
    exit 2
  fi

  case "${RESOLVED_EVAL_RUNTIME_PATH}" in
    vanilla|speed|vllm_vanilla|vllm_speed)
      ;;
    *)
      echo "[eval_IT.sh] ERROR: LOCAL_EVAL_KIND=downstream supports INFERENCE_MODE=speed|vanilla and INFERENCE_ENGINE=hf|vllm." >&2
      exit 2
      ;;
  esac

  EFFECTIVE_MODEL_TYPE="${MODEL_TYPE}"

  DOWNSTREAM_SYSTEM_PROMPT="${RESOLVED_SYSTEM_PROMPT:-${RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING:-}}"
  DOWNSTREAM_PREFILL_LAYERS="${RESOLVED_LOWER_LAYERS:-24}"
  DOWNSTREAM_PREFILL_ATTN="${RESOLVED_PREFILL_ATTN:-causal}"
  DOWNSTREAM_SPEED_UPPER_TARGETS="${RESOLVED_SPEED_UPPER_TARGETS:-bos,assistant}"
  DOWNSTREAM_LOWER_UPPER_POSITION="${RESOLVED_LOWER_UPPER_POSITION:-compact}"
  DOWNSTREAM_USE_CONTEXT_MODE="${RESOLVED_USE_CONTEXT_MODE:-0}"
  DOWNSTREAM_NO_UPPER_ATTN="${RESOLVED_NO_UPPER_ATTN:-0}"
  DOWNSTREAM_SPEED_SEE_PAST_ASSISTANT="${RESOLVED_SPEED_SEE_PAST_ASSISTANT:-0}"
  DOWNSTREAM_REPLAY_MODULE="${RESOLVED_REPLAY_MODULE:-none}"
  DOWNSTREAM_REPLAY_PER_LAYERS="${RESOLVED_REPLAY_PER_LAYERS:--1}"
  PREFILL_MODE="${PREFILL_MODE:-lower}"

  MODEL_TAG="$(sanitize_name "${MODEL_NAME}")"
  case "${RESOLVED_INFERENCE_ENGINE}/${RESOLVED_INFERENCE_MODE}" in
    vllm/speed)
      [[ "${MODEL_TAG}" == *-vllm-speed ]] || MODEL_TAG="${MODEL_TAG}-vllm-speed"
      ;;
    vllm/vanilla)
      [[ "${MODEL_TAG}" == *-vllm-vanilla ]] || MODEL_TAG="${MODEL_TAG}-vllm-vanilla"
      ;;
    hf/speed)
      [[ "${MODEL_TAG}" == *-speed ]] || MODEL_TAG="${MODEL_TAG}-speed"
      ;;
    *)
      [[ "${MODEL_TAG}" == *-vanilla ]] || MODEL_TAG="${MODEL_TAG}-vanilla"
      ;;
  esac
  MODEL_TAG="$(append_see_past_assistant_tag "${MODEL_TAG}")"

  DATASET_TAG="$(sanitize_name "${DATASET_ARR[*]}")"
  if [[ -z "${OUTPUT_DIR}" ]]; then
    OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_TAG}/${DATASET_TAG}_$(date +%Y%m%d_%H%M%S)"
  fi
  mkdir -p "${OUTPUT_DIR}"

  echo "[eval_IT.sh] Downstream evaluation"
  if eval_log_verbose; then
    echo "  MODEL_SOURCE=${MODEL_SOURCE} | MODEL_NAME=${MODEL_NAME} | MODEL_LOCATION=${MODEL_LOCATION}"
    echo "  EVAL_MODEL_LOCATION=${EVAL_MODEL_LOCATION}"
    echo "  INFERENCE_MODE=${RESOLVED_INFERENCE_MODE} | INFERENCE_ENGINE=${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}} | MODE_SOURCE=${RESOLVED_INFERENCE_MODE_SOURCE:-default}"
    echo "  FUSION_MODE=${RESOLVED_FUSION_MODE:-auto} | FUSION_PATH_SOURCE=${RESOLVED_FUSION_PATH_SOURCE:-<none>} | ATTENTION_GATE_MODE=${RESOLVED_ATTENTION_GATE_MODE:-off} | ATTENTION_GATE_PATH_SOURCE=${RESOLVED_ATTENTION_GATE_PATH_SOURCE:-<none>} | NUM_SUFFIX_SPECIALS=${NUM_SUFFIX_SPECIALS:-0}"
    echo "  CKPT_METADATA_FOUND=${CKPT_METADATA_FOUND:-0} | CKPT_METADATA_SOURCE=${CKPT_METADATA_SOURCE:-<none>} | CKPT_METADATA_ERROR=${CKPT_METADATA_ERROR:-<none>}"
    echo "  CKPT_SPEED_ENABLED=${CKPT_SPEED_ENABLED:-0} | CKPT_SPEED_FUSION_MODE=${CKPT_SPEED_FUSION_MODE:-<none>} | CKPT_SPEED_ATTENTION_GATE_MODE=${CKPT_SPEED_ATTENTION_GATE_MODE:-<none>} | CKPT_SPEED_NUM_SUFFIX_SPECIALS=${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-<none>} | CKPT_SPEED_PREFILL_MODE=${CKPT_SPEED_PREFILL_MODE:-<none>} | CKPT_SPEED_REPLAY_MODULE=${CKPT_SPEED_REPLAY_MODULE:-<none>} | CKPT_SPEED_REPLAY_PER_LAYERS=${CKPT_SPEED_REPLAY_PER_LAYERS:-<none>} | CKPT_HAS_CHAT_TEMPLATE_JINJA=${CKPT_HAS_CHAT_TEMPLATE_JINJA:-0} | CKPT_TRAIN_IT_COMPATIBLE=${CKPT_TRAIN_IT_COMPATIBLE:-0}"
    echo "  LOWER_LAYERS=${DOWNSTREAM_PREFILL_LAYERS} | PREFILL_ATTN=${DOWNSTREAM_PREFILL_ATTN} | SPEED_UPPER_TARGETS=${DOWNSTREAM_SPEED_UPPER_TARGETS} | LOWER_UPPER_POSITION=${DOWNSTREAM_LOWER_UPPER_POSITION} | USE_CONTEXT_MODE=${DOWNSTREAM_USE_CONTEXT_MODE} | NO_UPPER_ATTN=${DOWNSTREAM_NO_UPPER_ATTN} | SPEED_SEE_PAST_ASSISTANT=${DOWNSTREAM_SPEED_SEE_PAST_ASSISTANT} | REPLAY_MODULE=${DOWNSTREAM_REPLAY_MODULE} | REPLAY_PER_LAYERS=${DOWNSTREAM_REPLAY_PER_LAYERS}"
    echo "  PROMPT_ALIGNMENT_PRESET=${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none} | SOURCE=${RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE:-<none>}"
    echo "  TOKENIZER_NAME=${RESOLVED_TOKENIZER_NAME:-<model default>} | CHAT_TEMPLATE_MODE=${RESOLVED_CHAT_TEMPLATE_MODE:-<auto>} | SYSTEM_PROMPT=${DOWNSTREAM_SYSTEM_PROMPT:-<empty>} | DEFAULT_SYSTEM_PROMPT_IF_MISSING=${RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING:-<none>}"
    echo "  PROMPT_TEMPLATE_MODE=${PROMPT_TEMPLATE_MODE} | FEWSHOT_FORMAT=${FEWSHOT_FORMAT} | FEWSHOT_SOURCE=${FEWSHOT_SOURCE} | FEWSHOT_TRAIN_JSONL_DATASETS=${FEWSHOT_TRAIN_JSONL_DATASETS} | FEWSHOT_FILE=${FEWSHOT_FILE:-<none>} | FEWSHOT_ANSWER_FILE=${FEWSHOT_ANSWER_FILE:-<none>} | MODEL_TYPE=${MODEL_TYPE} | EFFECTIVE_MODEL_TYPE=${EFFECTIVE_MODEL_TYPE}"
  else
    echo "  model=${MODEL_NAME} | source=${MODEL_SOURCE} | inference=${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}}/${RESOLVED_INFERENCE_MODE}"
    echo "  speed=K${DOWNSTREAM_PREFILL_LAYERS},${DOWNSTREAM_PREFILL_ATTN},upper=${DOWNSTREAM_SPEED_UPPER_TARGETS},pos=${DOWNSTREAM_LOWER_UPPER_POSITION},context=${DOWNSTREAM_USE_CONTEXT_MODE},replay=${DOWNSTREAM_REPLAY_MODULE}:${DOWNSTREAM_REPLAY_PER_LAYERS}"
    echo "  prompt=${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none} | chat_template=${RESOLVED_CHAT_TEMPLATE_MODE:-<auto>} | fewshot=${FEWSHOT_SOURCE}:${FEWSHOT_FORMAT}:${NUM_FEWSHOT}"
  fi
  echo "  datasets=${DATASET_ARR[*]}"
  echo "  output_dir=${OUTPUT_DIR}"

  cd "${SCRIPT_DIR}"

  run_one_downstream_dataset() {
    local dataset="$1"
    local split="$2"
    local dataset_dir="${OUTPUT_DIR}/${dataset}"
    local dataset_max_samples
    local dataset_max_new_tokens
    local dataset_num_fewshot
    local dataset_fewshot_source
    local dataset_fewshot_split
    local dataset_fewshot_answer_file
    local file_model_tag
    local save_preds
    local save_results_csv
    local single_dataset=0
    local -a cmd

    mkdir -p "${dataset_dir}"
    if (( ${#DATASET_ARR[@]} == 1 )); then
      single_dataset=1
    fi
    dataset_max_samples="$(resolve_downstream_max_samples "${dataset}")"
    dataset_max_new_tokens="$(resolve_downstream_max_new_tokens "${dataset}")"
    dataset_num_fewshot="$(resolve_downstream_num_fewshot "${dataset}")"
    dataset_fewshot_source="$(resolve_downstream_fewshot_source "${dataset}")"
    dataset_fewshot_split="$(resolve_downstream_fewshot_split "${dataset}")"
    dataset_fewshot_answer_file="$(resolve_downstream_fewshot_answer_file "${dataset}")"
    dataset_vllm_max_model_len="${VLLM_MAX_MODEL_LEN}"
    if [[ "${RESOLVED_INFERENCE_ENGINE}" == "vllm" && "${dataset_vllm_max_model_len}" == "0" && "${MAX_DOC_TOKENS}" != "0" ]]; then
      dataset_vllm_max_model_len="$((MAX_DOC_TOKENS + dataset_max_new_tokens + VLLM_CONTEXT_OVERHEAD_TOKENS))"
    fi

    file_model_tag="$(sanitize_name "${MODEL_TAG}")"
    if (( single_dataset == 1 )) && [[ -n "${SAVE_PREDS:-}" ]]; then
      save_preds="${SAVE_PREDS}"
    else
      save_preds="${dataset_dir}/${file_model_tag}_${dataset}_responses.jsonl"
    fi
    if (( single_dataset == 1 )) && [[ -n "${SAVE_RESULTS_CSV:-}" ]]; then
      save_results_csv="${SAVE_RESULTS_CSV}"
    else
      save_results_csv="${dataset_dir}/${file_model_tag}_${dataset}_results.csv"
    fi

    cmd=("${PYTHON_BIN}" -m speed.eval_qa
      --best_dir "${EVAL_MODEL_LOCATION}"
      --model_name "${BACKBONE_MODEL_NAME}"
      --inference_mode "${RESOLVED_INFERENCE_MODE}"
      --inference_engine "${RESOLVED_INFERENCE_ENGINE}"
      --prompt_template_mode "${PROMPT_TEMPLATE_MODE}"
      --system "${DOWNSTREAM_SYSTEM_PROMPT}"
      --dataset "${dataset}"
      --split "${split}"
      --max_samples "${dataset_max_samples}"
      --max_doc_tokens "${MAX_DOC_TOKENS}"
      --num_fewshot "${dataset_num_fewshot}"
      --fewshot_seed "${FEWSHOT_SEED}"
      --fewshot_split "${dataset_fewshot_split}"
      --fewshot_format "${FEWSHOT_FORMAT}"
      --fewshot_source "${dataset_fewshot_source}"
      --fewshot_file "${FEWSHOT_FILE}"
      --fewshot_answer_file "${dataset_fewshot_answer_file}"
      --use_docs "${USE_DOCS}"
      --hotpot_config "${HOTPOT_CONFIG}"
      --hotpot_context_mode "${HOTPOT_CONTEXT_MODE}"
      --nq_dataset "${NQ_DATASET}"
      --nq_passage_usage "${NQ_PASSAGE_USAGE}"
      --nq_shuffle_seed "${NQ_SHUFFLE_SEED}"
      --triviaqa_config "${TRIVIAQA_CONFIG}"
      --triviaqa_doc_source "${TRIVIAQA_DOC_SOURCE}"
      --triviaqa_max_docs "${TRIVIAQA_MAX_DOCS}"
      --cnndm_dataset "${CNNDM_DATASET}"
      --cnndm_config "${CNNDM_CONFIG}"
      --omni_math_dataset "${OMNI_MATH_DATASET}"
      --omni_math_config "${OMNI_MATH_CONFIG}"
      --mathbench_data_dir "${MATHBENCH_DATA_DIR}"
      --mathbench_data_url "${MATHBENCH_DATA_URL}"
      --mathbench_sample_seed "${MATHBENCH_SAMPLE_SEED}"
      --nemotron_math_dataset "${NEMOTRON_MATH_DATASET}"
      --nemotron_math_config "${NEMOTRON_MATH_CONFIG}"
      --nemotron_math_splits "${NEMOTRON_MATH_SPLITS}"
      --bigcodebench_dataset "${BIGCODEBENCH_DATASET}"
      --bigcodebench_config "${BIGCODEBENCH_CONFIG}"
      --bigcodebench_prompt_variant "${BIGCODEBENCH_PROMPT_VARIANT}"
      --bigcodebench_timeout "${BIGCODEBENCH_TIMEOUT}"
      --bigcodebench_run_tests "${BIGCODEBENCH_RUN_TESTS}"
      --longbench_dataset "${LONGBENCH_DATASET}"
      --longbench_prompt_style "${LONGBENCH_PROMPT_STYLE}"
      --longbench_cot_max_new_tokens "${LONGBENCH_COT_MAX_NEW_TOKENS}"
      --sniah_dataset "${SNIAH_DATASET}"
      --sniah_config "${SNIAH_CONFIG}"
      --sniah_task "${SNIAH_TASK}"
      --sniah_context_length "${SNIAH_CONTEXT_LENGTH}"
      --sniah_shuffle_seed "${SNIAH_SHUFFLE_SEED}"
      --sniah_doc_tokens_max "${SNIAH_DOC_TOKENS_MAX}"
      --bertscore_model "${BERTSCORE_MODEL}"
      --bertscore_lang "${BERTSCORE_LANG}"
      --bertscore_rescale "${BERTSCORE_RESCALE}"
      --max_new_tokens "${dataset_max_new_tokens}"
      --min_length "${MIN_LENGTH}"
      --stop_sequence_preset "${STOP_SEQUENCE_PRESET}"
      --temperature "${TEMPERATURE}"
      --top_p "${TOP_P}"
      --prefill_layers "${DOWNSTREAM_PREFILL_LAYERS}"
      --prefill_mode "${PREFILL_MODE}"
      --prefill_attn "${DOWNSTREAM_PREFILL_ATTN}"
      --speed_upper_targets "${DOWNSTREAM_SPEED_UPPER_TARGETS}"
      --lower_upper_position "${DOWNSTREAM_LOWER_UPPER_POSITION}"
      --use_context_mode "${DOWNSTREAM_USE_CONTEXT_MODE}"
      --speed_see_past_assistant "${DOWNSTREAM_SPEED_SEE_PAST_ASSISTANT}"
      --replay_module "${DOWNSTREAM_REPLAY_MODULE}"
      --replay_per_layers "${DOWNSTREAM_REPLAY_PER_LAYERS}"
      --prune_method "${PRUNE_METHOD}"
      --prune_keep_layers "${PRUNE_KEEP_LAYERS}"
      --prune_keep_strategy "${PRUNE_KEEP_STRATEGY}"
      --structured_gate_threshold "${STRUCTURED_GATE_THRESHOLD}"
      --num_specials "${SPECIALS}"
      --num_suffix_specials "${NUM_SUFFIX_SPECIALS}"
      --fusion_mode "${RESOLVED_FUSION_MODE}"
      --enable_thinking "${ENABLE_THINKING}"
      --number_of_lora "${NUMBER_OF_LORA}"
      --dtype "${DTYPE}"
      --answer_extract "${ANSWER_EXTRACT}"
      --save_predictions "${save_preds}"
      --save_results_csv "${save_results_csv}"
    )

    if is_true "${SYSTEM_PROMPT_EXPLICIT:-0}" || [[ "${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none}" != "train_IT" ]]; then
      cmd+=(--no_use_train_system)
    fi
    if is_true "${LOWER_LAYERS_EXPLICIT:-0}" || is_true "${PREFILL_ATTN_EXPLICIT:-0}" || is_true "${SPEED_UPPER_TARGETS_EXPLICIT:-0}" || is_true "${LOWER_UPPER_POSITION_EXPLICIT:-0}" || is_true "${NO_UPPER_ATTN_EXPLICIT:-0}"; then
      cmd+=(--no_use_train_prefill)
    fi
    if is_true "${REPLAY_MODULE_EXPLICIT:-0}" || is_true "${REPLAY_PER_LAYERS_EXPLICIT:-0}"; then
      cmd+=(--no_use_train_replay)
    fi
    if [[ "${RESOLVED_INFERENCE_MODE}" == "vanilla" ]]; then
      cmd+=(--no_use_train_modeling)
    fi
    if is_true "${PROMPT_TEMPLATE_MODE_EXPLICIT:-0}" || is_true "${USE_DOCS_EXPLICIT:-0}" || [[ "${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none}" != "train_IT" ]]; then
      cmd+=(--no_use_train_prompt)
    fi

    if [[ "${RESOLVED_INFERENCE_MODE}" == "vanilla" ]]; then
      # Match eval_IT.sh vanilla behavior: do not activate SPEED custom modeling.
      cmd+=(--speed_modeling_path "")
    else
      cmd+=(--speed_modeling_path "${SPEED_MODELING_PATH}")
      cmd+=(--modeling_family "${MODELING_FAMILY}")
    fi

    if [[ "${MODEL_SOURCE}" == "hf" ]]; then
      cmd+=(--best_dir_is_hf_repo)
      if [[ -n "${MODEL_REVISION}" ]]; then
        cmd+=(--best_dir_revision "${MODEL_REVISION}")
      fi
    fi

    if [[ -n "${RESOLVED_TOKENIZER_NAME}" ]]; then
      cmd+=(--tokenizer_name "${RESOLVED_TOKENIZER_NAME}")
    fi

    if [[ -n "${BACKBONE_DIR:-}" ]]; then
      cmd+=(--backbone_dir "${BACKBONE_DIR}")
    fi

    if is_true "${USE_TRAIN_LORA}"; then
      cmd+=(--use_train_lora)
    else
      cmd+=(--no_use_train_lora)
    fi

    if is_true "${USE_TRAIN_PRUNE}"; then
      cmd+=(--use_train_prune)
    else
      cmd+=(--no_use_train_prune)
    fi

    if is_true "${FORCE_EAGER}"; then
      cmd+=(--force_eager)
    else
      cmd+=(--no_force_eager)
      cmd+=(--attn_impl "${ATTN_IMPL}")
    fi

    if [[ "${RESOLVED_INFERENCE_ENGINE}" == "vllm" ]]; then
      cmd+=(--vllm_batch_size "${VLLM_BATCH_SIZE}")
      cmd+=(--vllm_tensor_parallel_size "${VLLM_TENSOR_PARALLEL_SIZE}")
      cmd+=(--vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION}")
      cmd+=(--vllm_dtype "${VLLM_DTYPE}")
      cmd+=(--vllm_optimization_profile "${VLLM_OPTIMIZATION_PROFILE}")
      if [[ "${VLLM_MAX_NUM_BATCHED_TOKENS}" != "0" ]]; then
        cmd+=(--vllm_max_num_batched_tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}")
      fi
      if [[ "${dataset_vllm_max_model_len}" != "0" ]]; then
        cmd+=(--vllm_max_model_len "${dataset_vllm_max_model_len}")
      fi
      if is_true "${VLLM_USE_INSTALLED}"; then
        cmd+=(--vllm_use_installed)
      fi
      if is_true "${VLLM_ENFORCE_EAGER}"; then
        cmd+=(--vllm_enforce_eager)
      else
        cmd+=(--no_vllm_enforce_eager)
      fi
      if is_true "${VLLM_ENABLE_CHUNKED_PREFILL}"; then
        cmd+=(--vllm_enable_chunked_prefill)
      else
        cmd+=(--no_vllm_enable_chunked_prefill)
      fi
      if [[ "${VLLM_REPETITION_DETECTION_MAX_PATTERN_SIZE}" != "0" ]]; then
        cmd+=(--vllm_repetition_detection_max_pattern_size "${VLLM_REPETITION_DETECTION_MAX_PATTERN_SIZE}")
        cmd+=(--vllm_repetition_detection_min_pattern_size "${VLLM_REPETITION_DETECTION_MIN_PATTERN_SIZE}")
        cmd+=(--vllm_repetition_detection_min_count "${VLLM_REPETITION_DETECTION_MIN_COUNT}")
      fi
    fi

    if [[ -n "${NQ_CONFIG}" ]]; then
      cmd+=(--nq_config "${NQ_CONFIG}")
    fi

    if [[ -n "${LONGBENCH_CONFIG}" ]]; then
      cmd+=(--longbench_config "${LONGBENCH_CONFIG}")
    fi

    if [[ "${TOP_K}" != "0" ]]; then
      cmd+=(--top_k "${TOP_K}")
    fi

    if is_true "${NQ_SHUFFLE_PASSAGES}"; then
      cmd+=(--nq_shuffle_passages)
    fi

    if is_true "${SNIAH_SHUFFLE}"; then
      cmd+=(--sniah_shuffle)
    fi

    if is_true "${SNIAH_STRATIFY}"; then
      cmd+=(--sniah_stratify_context_length)
    fi

    if is_true "${DO_SAMPLE}"; then
      cmd+=(--do_sample)
    fi

    if is_true "${DOWNSTREAM_NO_UPPER_ATTN}"; then
      cmd+=(--no_upper_attn)
    fi
    if [[ "${SPEED_INPUT_IDS:-1}" == "0" || "${SPEED_INPUT_IDS:-1}" == "false" || "${SPEED_INPUT_IDS:-1}" == "False" ]]; then
      cmd+=(--no_speed_input_ids)
    fi

    if [[ -n "${STRUCTURED_GATE_PATH}" ]]; then
      cmd+=(--structured_gate_path "${STRUCTURED_GATE_PATH}")
    fi

    if is_true "${STRUCTURED_GATE_HARD}"; then
      cmd+=(--structured_gate_hard)
    else
      cmd+=(--no_structured_gate_hard)
    fi

    if is_true "${STRUCTURED_GATE_ATTN_ONLY}"; then
      cmd+=(--structured_gate_attn_only)
    fi

    if is_true "${STRUCTURED_GATE_MLP_ONLY}"; then
      cmd+=(--structured_gate_mlp_only)
    fi

    if is_true "${STRUCTURED_GATE_AUTO_NO_UPPER_ATTN}"; then
      cmd+=(--structured_gate_auto_no_upper_attn)
    else
      cmd+=(--no_structured_gate_auto_no_upper_attn)
    fi

    if is_true "${LOG_CUDA_MEM}"; then
      cmd+=(--log_cuda_mem)
      cmd+=(--log_cuda_mem_every "${LOG_CUDA_MEM_EVERY}")
    fi

    if is_true "${EMPTY_CACHE_EACH_SAMPLE}"; then
      cmd+=(--empty_cache_each_sample)
    fi

    echo "[eval_IT.sh][${dataset}] split=${split} | max_samples=${dataset_max_samples} | max_doc_tokens=${MAX_DOC_TOKENS} | max_new_tokens=${dataset_max_new_tokens} | vllm_max_model_len=${dataset_vllm_max_model_len} | fewshot=${dataset_num_fewshot} | fewshot_source=${dataset_fewshot_source}:${dataset_fewshot_split}"
    echo "[eval_IT.sh][${dataset}] output_dir=${dataset_dir}"
    echo "[eval_IT.sh][${dataset}] files=$(basename "${save_preds}"),$(basename "${save_results_csv}")"
    eval_print_command "[eval_IT.sh][${dataset}]" "${cmd[@]}"

    if is_true "${DRY_RUN}"; then
      return
    fi

    if [[ "${RESOLVED_INFERENCE_ENGINE}" == "vllm" ]]; then
      env \
        -u VLLM_BATCH_SIZE \
        -u VLLM_DTYPE \
        -u VLLM_ENABLE_CHUNKED_PREFILL \
        -u VLLM_ENFORCE_EAGER \
        -u VLLM_GPU_MEMORY_UTILIZATION \
        -u VLLM_MAX_MODEL_LEN \
        -u VLLM_MAX_NUM_BATCHED_TOKENS \
        -u VLLM_OPTIMIZATION_PROFILE \
        -u VLLM_REPETITION_DETECTION_MAX_PATTERN_SIZE \
        -u VLLM_REPETITION_DETECTION_MIN_COUNT \
        -u VLLM_REPETITION_DETECTION_MIN_PATTERN_SIZE \
        -u VLLM_TENSOR_PARALLEL_SIZE \
        -u VLLM_USE_INSTALLED \
        "${cmd[@]}"
    else
      "${cmd[@]}"
    fi
  }

  local dataset split
  for dataset in "${DATASET_ARR[@]}"; do
    split="${SPLIT:-}"
    if [[ -z "${split}" ]]; then
      split="$(dataset_default_split "${dataset}")"
    fi
    run_one_downstream_dataset "${dataset}" "${split}"
  done
}

build_task_args_json() {
  local existing_task_args="${TASK_ARGS_JSON:-}"

  if [[ -z "${existing_task_args}" && -z "${RESOLVED_SYSTEM_PROMPT:-}" && -z "${RESOLVED_USE_CHAT_FORMAT:-}" ]]; then
    RESOLVED_TASK_ARGS_JSON=""
    return
  fi

  RESOLVED_TASK_ARGS_JSON="$(
    EXISTING_TASK_ARGS_ENV="${existing_task_args}" \
    SYSTEM_PROMPT_ENV="${RESOLVED_SYSTEM_PROMPT:-}" \
    USE_CHAT_FORMAT_ENV="${RESOLVED_USE_CHAT_FORMAT:-}" \
    TASK_ARGS_ASSISTANT_PREFIX_POLICY_ENV="${TASK_ARGS_ASSISTANT_PREFIX_POLICY:-task_native}" \
    ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE_ENV="${ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE:-0}" \
    "${PYTHON_BIN}" - <<'PY'
import json
import os
import sys

raw_existing = (os.environ.get("EXISTING_TASK_ARGS_ENV") or "").strip()
system_prompt = os.environ.get("SYSTEM_PROMPT_ENV") or ""
use_chat_format = (os.environ.get("USE_CHAT_FORMAT_ENV") or "").strip().lower()
prefix_policy = (os.environ.get("TASK_ARGS_ASSISTANT_PREFIX_POLICY_ENV") or "task_native").strip().lower()
allow_prefix_override = (os.environ.get("ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE_ENV") or "").strip().lower()
if raw_existing:
    try:
        data = json.loads(raw_existing)
    except Exception as exc:
        raise SystemExit(f"[eval_IT.sh] ERROR: TASK_ARGS_JSON must be valid JSON: {exc}")
    if not isinstance(data, dict):
        raise SystemExit("[eval_IT.sh] ERROR: TASK_ARGS_JSON must decode to a JSON object.")
else:
    data = {}

valid_prefix_policies = {"task_native", "past_unified", "strip_global", "as_is", "keep", "keep_global"}
if prefix_policy not in valid_prefix_policies:
    raise SystemExit(
        "[eval_IT.sh] ERROR: TASK_ARGS_ASSISTANT_PREFIX_POLICY must be one of "
        f"{sorted(valid_prefix_policies)}."
    )

keep_global_prefix = allow_prefix_override in {"1", "true", "yes", "on", "y"} or prefix_policy in {
    "as_is",
    "keep",
    "keep_global",
}
if not keep_global_prefix:
    removed_paths = []

    context_kwargs = data.get("context_kwargs")
    if isinstance(context_kwargs, dict) and "assistant_prefix" in context_kwargs:
        context_kwargs.pop("assistant_prefix")
        removed_paths.append("context_kwargs.assistant_prefix")
        if not context_kwargs:
            data.pop("context_kwargs", None)

    chat_overrides = data.get("chat_overrides")
    if isinstance(chat_overrides, dict):
        chat_context_kwargs = chat_overrides.get("context_kwargs")
        if isinstance(chat_context_kwargs, dict) and "assistant_prefix" in chat_context_kwargs:
            chat_context_kwargs.pop("assistant_prefix")
            removed_paths.append("chat_overrides.context_kwargs.assistant_prefix")
            if not chat_context_kwargs:
                chat_overrides.pop("context_kwargs", None)
            if not chat_overrides:
                data.pop("chat_overrides", None)

    if removed_paths:
        sys.stderr.write(
            "[eval_IT.sh][warn] Removed global TASK_ARGS_JSON assistant_prefix override "
            f"({', '.join(removed_paths)}). Task-native prefixes will be used. "
            "Set ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE=1 or "
            "TASK_ARGS_ASSISTANT_PREFIX_POLICY=as_is to keep a global prefix override.\n"
        )

if system_prompt:
    context_kwargs = data.get("context_kwargs")
    if context_kwargs is None:
        context_kwargs = {}
    elif not isinstance(context_kwargs, dict):
        raise SystemExit(
            "[eval_IT.sh] ERROR: TASK_ARGS_JSON.context_kwargs must be a JSON object when overriding SYSTEM_PROMPT."
        )
    context_kwargs["system_prompt"] = system_prompt
    data["context_kwargs"] = context_kwargs

if use_chat_format:
    data["use_chat_format"] = (use_chat_format == "true")

sys.stdout.write(json.dumps(data, ensure_ascii=True))
PY
  )"
}

build_model_args_json() {
  OLMES_MAX_LENGTH="${OE_EVAL_MAX_LENGTH:-4096}"
  TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
  PROCESS_OUTPUT="${PROCESS_OUTPUT:-r1_style}"
  ATTN_IMPL="${ATTN_IMPL:-auto}"
  MODEL_ARGS_JSON="$(
    OLMES_MAX_LENGTH_ENV="${OLMES_MAX_LENGTH}" \
    TRUST_REMOTE_CODE_ENV="${TRUST_REMOTE_CODE}" \
    PROCESS_OUTPUT_ENV="${PROCESS_OUTPUT}" \
    ATTN_IMPL_ENV="${ATTN_IMPL}" \
    INFERENCE_MODE_ENV="${RESOLVED_INFERENCE_MODE}" \
    MODELING_FAMILY_ENV="${MODELING_FAMILY:-}" \
    SPEED_MODELING_PATH_ENV="${SPEED_MODELING_PATH:-}" \
    LOWER_LAYERS_ENV="${RESOLVED_LOWER_LAYERS}" \
    PREFILL_ATTN_ENV="${RESOLVED_PREFILL_ATTN}" \
    SPEED_UPPER_TARGETS_ENV="${RESOLVED_SPEED_UPPER_TARGETS}" \
    LOWER_UPPER_POSITION_ENV="${RESOLVED_LOWER_UPPER_POSITION:-compact}" \
    NO_UPPER_ATTN_ENV="${RESOLVED_NO_UPPER_ATTN}" \
    SPEED_SEE_PAST_ASSISTANT_ENV="${RESOLVED_SPEED_SEE_PAST_ASSISTANT}" \
    REPLAY_MODULE_ENV="${RESOLVED_REPLAY_MODULE:-}" \
    REPLAY_PER_LAYERS_ENV="${RESOLVED_REPLAY_PER_LAYERS:-}" \
    NUM_SUFFIX_SPECIALS_ENV="${NUM_SUFFIX_SPECIALS:-0}" \
    FUSION_MODE_ENV="${RESOLVED_FUSION_MODE:-auto}" \
    TOKENIZER_NAME_ENV="${RESOLVED_TOKENIZER_NAME:-}" \
    CHAT_TEMPLATE_MODE_ENV="${RESOLVED_CHAT_TEMPLATE_MODE:-}" \
    ADD_BOS_ENV="${RESOLVED_ADD_BOS:-}" \
    DEFAULT_SYSTEM_PROMPT_IF_MISSING_ENV="${RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING:-}" \
    INFERENCE_ENGINE_ENV="${RESOLVED_INFERENCE_ENGINE}" \
    VLLM_BATCH_SIZE_ENV="${VLLM_BATCH_SIZE:-0}" \
    VLLM_TENSOR_PARALLEL_SIZE_ENV="${VLLM_TENSOR_PARALLEL_SIZE:-1}" \
    VLLM_GPU_MEMORY_UTILIZATION_ENV="${VLLM_GPU_MEMORY_UTILIZATION:-0.95}" \
    VLLM_MAX_NUM_BATCHED_TOKENS_ENV="${VLLM_MAX_NUM_BATCHED_TOKENS:-0}" \
    VLLM_MAX_MODEL_LEN_ENV="${VLLM_MAX_MODEL_LEN:-0}" \
    VLLM_DTYPE_ENV="${VLLM_DTYPE:-auto}" \
    VLLM_OPTIMIZATION_PROFILE_ENV="${VLLM_OPTIMIZATION_PROFILE:-safe}" \
    VLLM_ENFORCE_EAGER_ENV="${VLLM_ENFORCE_EAGER:-1}" \
    VLLM_ENABLE_CHUNKED_PREFILL_ENV="${VLLM_ENABLE_CHUNKED_PREFILL:-1}" \
    VLLM_USE_INSTALLED_ENV="${VLLM_USE_INSTALLED:-0}" \
    "${PYTHON_BIN}" - <<'PY'
import json
import os

trust = os.environ["TRUST_REMOTE_CODE_ENV"].lower() in {"1", "true", "yes", "on"}
data = {
    "max_length": int(os.environ["OLMES_MAX_LENGTH_ENV"]),
    "trust_remote_code": trust,
}
if os.environ.get("PROCESS_OUTPUT_ENV"):
    data["process_output"] = os.environ["PROCESS_OUTPUT_ENV"]
raw_attn_impl = (os.environ.get("ATTN_IMPL_ENV") or "").strip()
if raw_attn_impl and raw_attn_impl != "auto":
    data["attn_impl"] = raw_attn_impl
    data["attn_implementation"] = raw_attn_impl
    data["_attn_implementation"] = raw_attn_impl
default_system_prompt_if_missing = (
    os.environ.get("DEFAULT_SYSTEM_PROMPT_IF_MISSING_ENV") or ""
).strip()
if default_system_prompt_if_missing:
    data["default_system_prompt_if_missing"] = default_system_prompt_if_missing
mode = (os.environ.get("INFERENCE_MODE_ENV") or "speed").strip().lower()
modeling_family = (os.environ.get("MODELING_FAMILY_ENV") or "").strip()
modeling_path = (os.environ.get("SPEED_MODELING_PATH_ENV") or "").strip()
raw_layers = (os.environ.get("LOWER_LAYERS_ENV") or "").strip()
raw_attn = (os.environ.get("PREFILL_ATTN_ENV") or "").strip()
raw_speed_upper_targets = (os.environ.get("SPEED_UPPER_TARGETS_ENV") or "").strip()
raw_lower_upper_position = (os.environ.get("LOWER_UPPER_POSITION_ENV") or "").strip()
raw_no_upper = (os.environ.get("NO_UPPER_ATTN_ENV") or "").strip().lower()
raw_see_past_assistant = (os.environ.get("SPEED_SEE_PAST_ASSISTANT_ENV") or "").strip().lower()
raw_replay_module = (os.environ.get("REPLAY_MODULE_ENV") or "").strip().lower()
raw_replay_per_layers = (os.environ.get("REPLAY_PER_LAYERS_ENV") or "").strip()
raw_num_suffix_specials = (os.environ.get("NUM_SUFFIX_SPECIALS_ENV") or "").strip()
raw_fusion_mode = (os.environ.get("FUSION_MODE_ENV") or "auto").strip().lower()
raw_tokenizer = (os.environ.get("TOKENIZER_NAME_ENV") or "").strip()
raw_chat_template_mode = (os.environ.get("CHAT_TEMPLATE_MODE_ENV") or "").strip().lower()
raw_add_bos = (os.environ.get("ADD_BOS_ENV") or "").strip().lower()
raw_engine = (os.environ.get("INFERENCE_ENGINE_ENV") or "hf").strip().lower()

if raw_tokenizer:
    data["tokenizer"] = raw_tokenizer
    if mode != "vanilla":
        data["tokenizer_name"] = raw_tokenizer
if raw_chat_template_mode:
    if raw_chat_template_mode == "hf_tokenizer":
        data["chat_template"] = None
    else:
        data["chat_template"] = raw_chat_template_mode
if raw_add_bos in {"true", "false"}:
    data["add_bos_token"] = (raw_add_bos == "true")

if mode != "vanilla":
    if modeling_family:
        data["modeling_family"] = modeling_family
    if modeling_path:
        data["speed_modeling_path"] = modeling_path
    data["force_custom_modeling"] = True

if mode == "speed":
    data["speed_generate"] = True
    data["speed_seed_mode"] = "prefill_header"
    if raw_layers:
        data["speed_layers"] = int(raw_layers)
    if raw_attn:
        data["speed_attn"] = raw_attn
    if raw_speed_upper_targets:
        data["speed_upper_targets"] = [x.strip() for x in raw_speed_upper_targets.split(",") if x.strip()]
    if raw_lower_upper_position:
        data["lower_upper_position"] = raw_lower_upper_position
    if raw_replay_module:
        data["speed_replay_module"] = raw_replay_module
        data["speed_last_layer_module"] = raw_replay_module
    if raw_replay_per_layers:
        data["speed_replay_per_layers"] = int(raw_replay_per_layers)
    if raw_no_upper in {"1", "true", "yes", "on"}:
        data["speed_no_upper_attn"] = True
    if raw_see_past_assistant in {"1", "true", "yes", "on"}:
        data["speed_see_past_assistant"] = True
if raw_engine == "vllm":
    data["inference_engine"] = "vllm"
    data["vllm_batch_size"] = int(os.environ.get("VLLM_BATCH_SIZE_ENV") or 0)
    data["vllm_tensor_parallel_size"] = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE_ENV") or 1)
    data["vllm_gpu_memory_utilization"] = float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION_ENV") or 0.95)
    data["vllm_max_num_batched_tokens"] = int(os.environ.get("VLLM_MAX_NUM_BATCHED_TOKENS_ENV") or 0)
    data["vllm_max_model_len"] = int(os.environ.get("VLLM_MAX_MODEL_LEN_ENV") or 0)
    data["vllm_dtype"] = os.environ.get("VLLM_DTYPE_ENV") or "auto"
    data["vllm_optimization_profile"] = os.environ.get("VLLM_OPTIMIZATION_PROFILE_ENV") or "safe"
    data["vllm_enforce_eager"] = (os.environ.get("VLLM_ENFORCE_EAGER_ENV") or "1").lower() in {"1", "true", "yes", "on"}
    data["vllm_enable_chunked_prefill"] = (os.environ.get("VLLM_ENABLE_CHUNKED_PREFILL_ENV") or "1").lower() in {"1", "true", "yes", "on"}
    data["vllm_use_installed"] = (os.environ.get("VLLM_USE_INSTALLED_ENV") or "0").lower() in {"1", "true", "yes", "on"}
print(json.dumps(data, ensure_ascii=True))
PY
  )"
}

olmes_task_needs_hf_fallback() {
  return 1
}

partition_olmes_tasks_for_runtime() {
  PRIMARY_TASK_ARR=("${TASK_ARR[@]}")
  HF_FALLBACK_TASK_ARR=()

  if [[ "${RESOLVED_INFERENCE_ENGINE}" != "vllm" || "${RESOLVED_INFERENCE_MODE}" != "speed" ]]; then
    return
  fi
  if ! is_true "${OLMES_VLLM_SPEED_HF_FALLBACK:-1}"; then
    return
  fi

  PRIMARY_TASK_ARR=()
  local task
  for task in "${TASK_ARR[@]}"; do
    if olmes_task_needs_hf_fallback "${task}"; then
      HF_FALLBACK_TASK_ARR+=("${task}")
    else
      PRIMARY_TASK_ARR+=("${task}")
    fi
  done
}

build_olmes_command() {
  local -n out_cmd="$1"
  local model_args_json="$2"
  local model_type="$3"
  local batch_size="$4"
  shift 4
  local -a tasks=("$@")

  out_cmd=("${OLMES_CMD[@]}"
    --model "${EVAL_MODEL_LOCATION}"
    --task "${tasks[@]}"
    --output-dir "${OUTPUT_DIR}"
    --model-args "${model_args_json}"
    --batch-size "${batch_size}"
  )

  if [[ -n "${OE_EVAL_LIMIT}" ]]; then
    out_cmd+=(--limit "${OE_EVAL_LIMIT}")
  fi
  if [[ "${model_type}" != "hf" ]]; then
    out_cmd+=(--model-type "${model_type}")
  fi
  if [[ -n "${WANDB_RUN_PATH}" ]]; then
    out_cmd+=(--wandb-run-path "${WANDB_RUN_PATH}")
  fi
  if [[ -n "${UPLOAD_TO_HF}" ]]; then
    out_cmd+=(--hf-save-dir "${UPLOAD_TO_HF}")
  fi
  if [[ -n "${RESOLVED_TASK_ARGS_JSON:-}" ]]; then
    out_cmd+=(--task-args "${RESOLVED_TASK_ARGS_JSON}")
  fi
  if [[ -n "${RESUME_FROM_OUTPUT_DIR:-}" ]]; then
    out_cmd+=(--cached-output-dir "${RESUME_FROM_OUTPUT_DIR}")
  fi
  if is_true "${DRY_RUN}"; then
    out_cmd+=(--dry-run)
  fi
  if [[ -n "${OLMES_EXTRA_ARGS}" ]]; then
    local -a olmes_extra_arr
    read -r -a olmes_extra_arr <<< "${OLMES_EXTRA_ARGS}"
    out_cmd+=("${olmes_extra_arr[@]}")
  fi
}

LOCAL_EVAL_KIND_RAW="${LOCAL_EVAL_KIND:-oe_eval}"
LOCAL_EVAL_KIND="$(normalize_local_eval_kind "${LOCAL_EVAL_KIND_RAW}")" || {
  echo "[eval_IT.sh] ERROR: unsupported LOCAL_EVAL_KIND=${LOCAL_EVAL_KIND_RAW}. Use oe_eval or downstream." >&2
  exit 2
}

resolve_inference_engine
resolve_inference_mode
activate_runtime_python
if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
DRY_RUN="${DRY_RUN:-0}"
ensure_python_deps
resolve_runtime_knobs
resolve_model_location
resolve_prompt_alignment_preset
resolve_prompt_controls
if ! is_true "${DRY_RUN}"; then
  speed_torch_cuda_arch_preflight "[eval_IT.sh]" "${PYTHON_BIN}" "1"
fi

if [[ "${LOCAL_EVAL_KIND}" == "downstream" ]]; then
  ensure_downstream_runtime_deps
  build_downstream_dataset_list
  run_downstream_eval
  exit 0
fi

if [[ "${RESOLVED_INFERENCE_ENGINE}" == "vllm" && "${MODEL_TYPE_EXPLICIT:-0}" != "1" ]]; then
  MODEL_TYPE="vllm"
  export MODEL_TYPE
  export OLMES_DISABLE_VLLM_IMPORT="${OLMES_DISABLE_VLLM_IMPORT:-0}"
fi
setup_olmes_runner
build_task_list
ensure_alpaca_eval_auth
if task_list_contains_alpaca_eval; then
  prepare_local_alpaca_eval_dataset
fi

IS_TUNED="${IS_TUNED:-1}"
USE_HF_TOKENIZER_TEMPLATE="${USE_HF_TOKENIZER_TEMPLATE:-1}"
RUN_OE_EVAL_EXPERIMENTS="${RUN_OE_EVAL_EXPERIMENTS:-1}"
RUN_OI_EVALS="${RUN_OI_EVALS:-0}"
OE_EVAL_MAX_LENGTH="${OE_EVAL_MAX_LENGTH:-4096}"
OE_EVAL_LIMIT="${OE_EVAL_LIMIT:-${MAX_SAMPLES:-}}"
OE_EVAL_STOP_SEQUENCES="${OE_EVAL_STOP_SEQUENCES:-}"
PROCESS_OUTPUT="${PROCESS_OUTPUT:-r1_style}"
OE_EVAL_BATCH_SIZE="${OE_EVAL_BATCH_SIZE:-}"
UPLOAD_TO_HF="${UPLOAD_TO_HF:-}"
HF_UPLOAD_EXPERIMENTS="${HF_UPLOAD_EXPERIMENTS:-}"
OI_EXPERIMENTS="${OI_EXPERIMENTS:-}"
ADDITIONAL_STOP_SEQUENCES="${ADDITIONAL_STOP_SEQUENCES:-}"
GSM_STOP_AT_DOUBLE_NEWLINE="${GSM_STOP_AT_DOUBLE_NEWLINE:-0}"
BATCH_SIZE_REDUCTION="${BATCH_SIZE_REDUCTION:-}"
GPU_MULTIPLIER="${GPU_MULTIPLIER:-}"
RUN_ID="${RUN_ID:-}"
WANDB_RUN_PATH="${WANDB_RUN_PATH:-}"
STEP="${STEP:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_EVAL_BASE_OUTPUT_ROOT}}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RESUME_IN_PLACE="${RESUME_IN_PLACE:-0}"
if [[ -n "${RESUME_FROM_OUTPUT_DIR:-}" ]]; then
  RESUME_FROM_OUTPUT_DIR="$(cd "${RESUME_FROM_OUTPUT_DIR}" && pwd -P)"
fi
INFERENCE_ENGINE="${INFERENCE_ENGINE:-${RESOLVED_INFERENCE_ENGINE:-hf}}"
MODEL_TYPE="${MODEL_TYPE:-hf}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
DRY_RUN="${DRY_RUN:-0}"
OLMES_EXTRA_ARGS="${OLMES_EXTRA_ARGS:-}"
TASK_ARGS_JSON="${TASK_ARGS_JSON:-}"

if [[ -n "${OE_EVAL_LIMIT}" && ! "${OE_EVAL_LIMIT}" =~ ^[0-9]+$ ]]; then
  echo "[eval_IT.sh] ERROR: OE_EVAL_LIMIT must be a non-negative integer or blank; got '${OE_EVAL_LIMIT}'." >&2
  exit 2
fi

if ! is_true "${RUN_OE_EVAL_EXPERIMENTS}"; then
  echo "[eval_IT.sh] ERROR: local eval requires RUN_OE_EVAL_EXPERIMENTS=1." >&2
  exit 2
fi
if is_true "${RUN_OI_EVALS}"; then
  echo "[eval_IT.sh][warn] RUN_OI_EVALS=1 requested, but open-instruct eval modules are not available locally; ignoring." >&2
fi

warn_if_set HF_UPLOAD_EXPERIMENTS
warn_if_set OI_EXPERIMENTS
warn_if_set ADDITIONAL_STOP_SEQUENCES
warn_if_set GSM_STOP_AT_DOUBLE_NEWLINE
warn_if_set BATCH_SIZE_REDUCTION
warn_if_set GPU_MULTIPLIER
warn_if_set RUN_ID
warn_if_set STEP
warn_if_set OE_EVAL_STOP_SEQUENCES

case "${RESOLVED_INFERENCE_MODE}" in
  speed)
    export SPEED_GENERATION_MIXIN_DECODE=0
    ;;
esac

build_task_args_json
partition_olmes_tasks_for_runtime
build_model_args_json "${EVAL_MODEL_LOCATION}"
PRIMARY_MODEL_ARGS_JSON="${MODEL_ARGS_JSON}"

HF_FALLBACK_MODEL_ARGS_JSON=""
HF_FALLBACK_OE_EVAL_BATCH_SIZE="1"
if (( ${#HF_FALLBACK_TASK_ARR[@]} > 0 )); then
  old_resolved_inference_engine="${RESOLVED_INFERENCE_ENGINE}"
  RESOLVED_INFERENCE_ENGINE="hf"
  build_model_args_json "${EVAL_MODEL_LOCATION}"
  HF_FALLBACK_MODEL_ARGS_JSON="${MODEL_ARGS_JSON}"
  RESOLVED_INFERENCE_ENGINE="${old_resolved_inference_engine}"
  MODEL_ARGS_JSON="${PRIMARY_MODEL_ARGS_JSON}"
fi

RESOLVED_OE_EVAL_BATCH_SIZE="${OE_EVAL_BATCH_SIZE:-}"
if [[ -z "${RESOLVED_OE_EVAL_BATCH_SIZE}" ]]; then
  if [[ "${RESOLVED_INFERENCE_ENGINE}" == "vllm" ]]; then
    RESOLVED_OE_EVAL_BATCH_SIZE="auto"
  elif [[ "${RESOLVED_INFERENCE_MODE}" == "speed" ]]; then
    RESOLVED_OE_EVAL_BATCH_SIZE="1"
  else
    RESOLVED_OE_EVAL_BATCH_SIZE="auto"
  fi
fi

MODEL_TAG="$(sanitize_name "${MODEL_NAME}")"
case "${RESOLVED_INFERENCE_MODE}" in
  speed)
    [[ "${MODEL_TAG}" == *-speed ]] || MODEL_TAG="${MODEL_TAG}-speed"
    ;;
  *)
    [[ "${MODEL_TAG}" == *-vanilla ]] || MODEL_TAG="${MODEL_TAG}-vanilla"
    ;;
esac
MODEL_TAG="$(append_see_past_assistant_tag "${MODEL_TAG}")"
TASK_TAG="$(sanitize_name "${TASK_ARR[*]}")"
if [[ -z "${OUTPUT_DIR}" ]]; then
  if [[ -n "${RESUME_FROM_OUTPUT_DIR:-}" ]]; then
    if is_true "${RESUME_IN_PLACE}"; then
      OUTPUT_DIR="${RESUME_FROM_OUTPUT_DIR%/}"
    else
      OUTPUT_DIR="${RESUME_FROM_OUTPUT_DIR%/}_resume_$(date +%Y%m%d_%H%M%S)"
    fi
  else
    OUTPUT_DIR="${OUTPUT_ROOT}/${MODEL_TAG}/${TASK_TAG}_$(date +%Y%m%d_%H%M%S)"
  fi
fi
mkdir -p "${OUTPUT_DIR}"

CMD=()
HF_FALLBACK_CMD=()
if (( ${#PRIMARY_TASK_ARR[@]} > 0 )); then
  build_olmes_command CMD "${PRIMARY_MODEL_ARGS_JSON}" "${MODEL_TYPE}" "${RESOLVED_OE_EVAL_BATCH_SIZE}" "${PRIMARY_TASK_ARR[@]}"
fi
if (( ${#HF_FALLBACK_TASK_ARR[@]} > 0 )); then
  build_olmes_command HF_FALLBACK_CMD "${HF_FALLBACK_MODEL_ARGS_JSON}" "hf" "${HF_FALLBACK_OE_EVAL_BATCH_SIZE}" "${HF_FALLBACK_TASK_ARR[@]}"
fi
print_runtime_gpu_summary() {
  echo "[eval_IT.sh] Runtime GPU visibility"
  echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

  if [[ -x "${PYTHON_BIN}" ]]; then
    "${PYTHON_BIN}" - <<'PY' || true
try:
    import torch
except Exception as exc:
    print(f"  torch_cuda_probe_error={type(exc).__name__}: {exc}")
    raise SystemExit(0)

print(f"  torch_cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit(0)

print(f"  torch_cuda_device_count={torch.cuda.device_count()}")
for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    total_gib = props.total_memory / (1024 ** 3)
    print(
        f"  GPU[{idx}]={props.name} | capability={props.major}.{props.minor} "
        f"| total_memory={total_gib:.2f} GiB"
    )
PY
  elif command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits \
      | sed 's/^/  nvidia-smi GPU /' || true
  else
    echo "  gpu_probe=<unavailable>"
  fi
}

echo "[eval_IT.sh] Local Slurm OLMES evaluation"
if eval_log_verbose; then
  echo "  OLMES_MODE=${OLMES_MODE}"
  echo "  MODEL_SOURCE=${MODEL_SOURCE} | MODEL_NAME=${MODEL_NAME} | MODEL_LOCATION=${MODEL_LOCATION}"
  echo "  EVAL_MODEL_LOCATION=${EVAL_MODEL_LOCATION}"
  echo "  INFERENCE_MODE=${RESOLVED_INFERENCE_MODE} | INFERENCE_ENGINE=${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}} | MODE_SOURCE=${RESOLVED_INFERENCE_MODE_SOURCE:-default}"
  echo "  SPEED_GENERATION_MIXIN_DECODE=${SPEED_GENERATION_MIXIN_DECODE:-<unset>}"
  echo "  FUSION_MODE=${RESOLVED_FUSION_MODE:-auto} | FUSION_PATH_SOURCE=${RESOLVED_FUSION_PATH_SOURCE:-<none>} | ATTENTION_GATE_MODE=${RESOLVED_ATTENTION_GATE_MODE:-off} | ATTENTION_GATE_PATH_SOURCE=${RESOLVED_ATTENTION_GATE_PATH_SOURCE:-<none>} | NUM_SUFFIX_SPECIALS=${NUM_SUFFIX_SPECIALS:-0}"
  echo "  CKPT_METADATA_FOUND=${CKPT_METADATA_FOUND:-0} | CKPT_METADATA_SOURCE=${CKPT_METADATA_SOURCE:-<none>} | CKPT_METADATA_ERROR=${CKPT_METADATA_ERROR:-<none>}"
  echo "  CKPT_SPEED_ENABLED=${CKPT_SPEED_ENABLED:-0} | CKPT_SPEED_FUSION_MODE=${CKPT_SPEED_FUSION_MODE:-<none>} | CKPT_SPEED_ATTENTION_GATE_MODE=${CKPT_SPEED_ATTENTION_GATE_MODE:-<none>} | CKPT_SPEED_NUM_SUFFIX_SPECIALS=${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-<none>} | CKPT_SPEED_PREFILL_MODE=${CKPT_SPEED_PREFILL_MODE:-<none>} | CKPT_HAS_CHAT_TEMPLATE_JINJA=${CKPT_HAS_CHAT_TEMPLATE_JINJA:-0} | CKPT_TRAIN_IT_COMPATIBLE=${CKPT_TRAIN_IT_COMPATIBLE:-0}"
  echo "  LOWER_LAYERS=${RESOLVED_LOWER_LAYERS:-<speed_info>} | PREFILL_ATTN=${RESOLVED_PREFILL_ATTN:-<speed_info>} | SPEED_UPPER_TARGETS=${RESOLVED_SPEED_UPPER_TARGETS:-<speed_info>} | LOWER_UPPER_POSITION=${RESOLVED_LOWER_UPPER_POSITION:-compact} | USE_CONTEXT_MODE=${RESOLVED_USE_CONTEXT_MODE:-0} | NO_UPPER_ATTN=${RESOLVED_NO_UPPER_ATTN:-<speed_info>} | SPEED_SEE_PAST_ASSISTANT=${RESOLVED_SPEED_SEE_PAST_ASSISTANT:-0}"
  echo "  PROMPT_ALIGNMENT_PRESET=${RESOLVED_PROMPT_ALIGNMENT_PRESET:-none} | SOURCE=${RESOLVED_PROMPT_ALIGNMENT_PRESET_SOURCE:-<none>}"
  echo "  TOKENIZER_NAME=${RESOLVED_TOKENIZER_NAME:-<model default>} | CHAT_TEMPLATE_MODE=${RESOLVED_CHAT_TEMPLATE_MODE:-<auto>} | SYSTEM_PROMPT=${RESOLVED_SYSTEM_PROMPT:-<task default>} | DEFAULT_SYSTEM_PROMPT_IF_MISSING=${RESOLVED_DEFAULT_SYSTEM_PROMPT_IF_MISSING:-<none>} | USE_CHAT_FORMAT=${RESOLVED_USE_CHAT_FORMAT:-<task default>} | ADD_BOS=${RESOLVED_ADD_BOS:-<model default>}"
  echo "  IS_TUNED=${IS_TUNED} | USE_HF_TOKENIZER_TEMPLATE=${USE_HF_TOKENIZER_TEMPLATE}"
  echo "  TASK_GROUPS=${TASK:-<none>} | OE_EVAL_TASK_SUITE=${OE_EVAL_TASK_SUITE:-<none>}"
  echo "  TASKS=${TASK_ARR[*]}"
  if (( ${#HF_FALLBACK_TASK_ARR[@]} > 0 )); then
    echo "  HF_FALLBACK_TASKS=${HF_FALLBACK_TASK_ARR[*]}"
  fi
  echo "  MODEL_TYPE=${MODEL_TYPE} | ATTN_IMPL=${ATTN_IMPL} | OE_EVAL_MAX_LENGTH=${OE_EVAL_MAX_LENGTH} | OE_EVAL_LIMIT=${OE_EVAL_LIMIT:-<none>} | OE_EVAL_BATCH_SIZE=${RESOLVED_OE_EVAL_BATCH_SIZE} | PROCESS_OUTPUT=${PROCESS_OUTPUT:-<none>}"
  echo "  TASK_ARGS_JSON=${RESOLVED_TASK_ARGS_JSON:-<none>}"
  echo "  RESUME_FROM_OUTPUT_DIR=${RESUME_FROM_OUTPUT_DIR:-<none>} | RESUME_IN_PLACE=${RESUME_IN_PLACE}"
  echo "  OUTPUT_DIR=${OUTPUT_DIR}"
  echo "  CACHE_ROOT=${SPEED_CACHE_ROOT:-<unset>} | HF_HOME=${HF_HOME:-<unset>} | HF_HUB_CACHE=${HF_HUB_CACHE:-<unset>}"
  echo "  TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-<unset>} | TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-<unset>}"
  echo "  CUDA_CACHE_PATH=${CUDA_CACHE_PATH:-<unset>} | NUMBA_CACHE_DIR=${NUMBA_CACHE_DIR:-<unset>} | DATASET_CACHE=${SPEED_DATASET_LOCAL_CACHE_ROOT:-<unset>}"
else
  echo "  model=${MODEL_NAME} | source=${MODEL_SOURCE} | inference=${RESOLVED_INFERENCE_ENGINE:-${INFERENCE_ENGINE:-hf}}/${RESOLVED_INFERENCE_MODE}"
  echo "  speed=K${RESOLVED_LOWER_LAYERS:-<speed_info>},${RESOLVED_PREFILL_ATTN:-<speed_info>},upper=${RESOLVED_SPEED_UPPER_TARGETS:-<speed_info>},pos=${RESOLVED_LOWER_UPPER_POSITION:-compact},context=${RESOLVED_USE_CONTEXT_MODE:-0}"
  echo "  tasks=${TASK_ARR[*]} | limit=${OE_EVAL_LIMIT:-<none>} | batch=${RESOLVED_OE_EVAL_BATCH_SIZE}"
  if (( ${#HF_FALLBACK_TASK_ARR[@]} > 0 )); then
    echo "  hf_fallback_tasks=${HF_FALLBACK_TASK_ARR[*]} | hf_fallback_batch=${HF_FALLBACK_OE_EVAL_BATCH_SIZE}"
  fi
  if [[ -n "${RESUME_FROM_OUTPUT_DIR:-}" ]]; then
    echo "  resume_from=${RESUME_FROM_OUTPUT_DIR} | resume_in_place=${RESUME_IN_PLACE}"
  fi
  echo "  output_dir=${OUTPUT_DIR}"
fi
if eval_log_verbose || is_true "${EVAL_PRINT_GPU_SUMMARY:-0}"; then
  print_runtime_gpu_summary
fi

cd "${REPO_DIR}"
if (( ${#CMD[@]} > 0 )); then
  eval_print_command "[eval_IT.sh]" "${CMD[@]}"
  "${CMD[@]}"
fi
if (( ${#HF_FALLBACK_CMD[@]} > 0 )); then
  echo "[eval_IT.sh] Running HF fallback for vLLM/SPEED-incompatible OLMES tasks: ${HF_FALLBACK_TASK_ARR[*]}"
  eval_print_command "[eval_IT.sh][hf-fallback]" "${HF_FALLBACK_CMD[@]}"
  "${HF_FALLBACK_CMD[@]}"
fi
