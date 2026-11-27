#!/usr/bin/env bash

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
unset PYTORCH_CUDA_ALLOC_CONF

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR=""
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  SUBMIT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
fi

if [[ -n "${REPO_DIR:-}" && -d "${REPO_DIR}/scripts/internal" ]]; then
  REPO_DIR="$(cd "${REPO_DIR}" && pwd)"
elif [[ -n "${SPEED_ROOT:-}" && -d "${SPEED_ROOT}/scripts/internal" ]]; then
  REPO_DIR="$(cd "${SPEED_ROOT}" && pwd)"
elif [[ -n "${SUBMIT_DIR}" && -d "${SUBMIT_DIR}/scripts/internal" ]]; then
  REPO_DIR="${SUBMIT_DIR}"
else
  REPO_DIR="$(cd "${SOURCE_DIR}/../.." && pwd)"
fi
export REPO_DIR
export SPEED_ROOT="${SPEED_ROOT:-${REPO_DIR}}"
export SCRIPT_DIR="${REPO_DIR}/scripts"
export SPEED_PACKAGE_ROOT="${REPO_DIR}/src/speed"

if [ -f "${REPO_DIR}/env.sh" ]; then
  source "${REPO_DIR}/env.sh"
fi
if [ -f "${SCRIPT_DIR}/cache_defaults.sh" ]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
source "${SCRIPT_DIR}/internal/speed_switches.sh"
source "${SCRIPT_DIR}/internal/cuda_preflight.sh"
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/vllm:${SPEED_PACKAGE_ROOT}:${OPEN_INSTRUCT_DIR:-${REPO_DIR}/open-instruct}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

export HF_TOKEN="${HF_TOKEN:-}"
export TOKENIZERS_PARALLELISM=false


set -euo pipefail

# Force temp files to node-local storage to avoid NFS temp cleanup (.nfs*) issues.
LOCAL_TMPDIR="${LOCAL_TMPDIR:-/tmp/${USER}/speed/${SLURM_JOB_ID:-$$}}"
mkdir -p "${LOCAL_TMPDIR}"
export TMPDIR="${LOCAL_TMPDIR}"
export TMP="${LOCAL_TMPDIR}"
export TEMP="${LOCAL_TMPDIR}"
echo "[train_IT.sh] Using node-local temp dir: ${LOCAL_TMPDIR}"

# Launch backend: local accelerate launch on the current node.
LAUNCH_BACKEND="${LAUNCH_BACKEND:-local}"
if [[ "${LAUNCH_BACKEND}" != "local" ]]; then
  echo "[train_IT.sh] ERROR: release scripts support LAUNCH_BACKEND=local only." >&2
  exit 2
fi
DRY_RUN="${DRY_RUN:-0}"
dry_run_enabled() {
  [[ "${DRY_RUN}" == "1" || "${DRY_RUN}" == "true" || "${DRY_RUN}" == "True" ]]
}

OPEN_INSTRUCT_DIR="${OPEN_INSTRUCT_DIR:-${REPO_DIR}/open-instruct}"

if [[ ! -d "${OPEN_INSTRUCT_DIR}" ]]; then
  echo "[train_IT.sh] ERROR: open-instruct dir not found: ${OPEN_INSTRUCT_DIR}" >&2
  exit 2
fi
if [[ ! -f "${OPEN_INSTRUCT_DIR}/open_instruct/finetune.py" ]]; then
  echo "[train_IT.sh] ERROR: finetune entrypoint not found: ${OPEN_INSTRUCT_DIR}/open_instruct/finetune.py" >&2
  exit 2
fi
if [[ "${LAUNCH_BACKEND}" == "local" ]] && ! dry_run_enabled; then
  if [[ -n "${OPENINSTRUCT_PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${OPENINSTRUCT_PYTHON_BIN}"
  elif [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
      PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    elif command -v python >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v python)"
    else
      echo "[train_IT.sh] ERROR: python binary not found after conda activate." >&2
      exit 2
    fi
  fi

  if declare -F ensure_python_runtime_libs >/dev/null 2>&1; then
    ensure_python_runtime_libs "${PYTHON_BIN}"
  fi

  if [[ -z "${ACCELERATE_BIN:-}" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/accelerate" ]]; then
      ACCELERATE_BIN="${CONDA_PREFIX}/bin/accelerate"
    elif command -v accelerate >/dev/null 2>&1; then
      ACCELERATE_BIN="$(command -v accelerate)"
    fi
  fi
  if [[ -z "${ACCELERATE_BIN:-}" || ! -x "${ACCELERATE_BIN}" ]]; then
    echo "[train_IT.sh] ERROR: accelerate binary not found: ${ACCELERATE_BIN}" >&2
    exit 2
  fi

  if ! "${PYTHON_BIN}" - <<'PY'
import contextlib
import importlib
import io
import sys
import traceback

required = ("accelerate", "deepspeed", "datasets", "ray", "transformers")
failed = []
for name in required:
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            importlib.import_module(name)
    except Exception as exc:
        failed.append((name, exc, output.getvalue(), traceback.format_exc()))

if failed:
    print(f"[python-runtime-check] executable={sys.executable}", file=sys.stderr)
    print(f"[python-runtime-check] version={sys.version.split()[0]}", file=sys.stderr)
    for name, exc, output, tb in failed:
        print(
            f"[python-runtime-check] FAILED {name}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        if output:
            print("[python-runtime-check] captured import output:", file=sys.stderr)
            print(output.rstrip(), file=sys.stderr)
        print(tb.rstrip(), file=sys.stderr)
    raise SystemExit(1)
PY
  then
    echo "[train_IT.sh] ERROR: missing or broken runtime deps in ${PYTHON_BIN}." >&2
    echo "[train_IT.sh] Required: accelerate, deepspeed, datasets, ray, transformers" >&2
    echo "[train_IT.sh] Install/repair with: ${PYTHON_BIN} -m pip install -r ${REPO_DIR}/requirements.txt" >&2
    exit 2
  fi

  speed_torch_cuda_arch_preflight "[train_IT.sh]" "${PYTHON_BIN}" "1"
fi

if [[ -z "${ACCELERATE_BIN:-}" ]]; then
  ACCELERATE_BIN="accelerate"
fi
ACCELERATE_CMD="${ACCELERATE_BIN}"

if [[ ! -d "${SCRIPT_DIR}" ]]; then
  echo "[train_IT.sh] ERROR: script directory not found: ${SCRIPT_DIR}" >&2
  exit 2
fi
cd "${SCRIPT_DIR}"
mkdir -p "${SPEED_SLURM_OUTPUT_ROOT}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  RUN_ID_LOCAL="${RUN_ID_LOCAL:-$(date +%Y%m%d_%H%M%S)_$$}"
  OUT_LOG="${OUT_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/train_IT_${RUN_ID_LOCAL}.out}"
  ERR_LOG="${ERR_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/train_IT_${RUN_ID_LOCAL}.err}"
  if [[ "${TRAIN_IT_LOG_ALREADY_REDIRECTED:-0}" != "1" ]]; then
    exec > >(tee -a "${OUT_LOG}") 2> >(tee -a "${ERR_LOG}" >&2)
  fi
  echo "[train_IT.sh] Logging stdout to ${OUT_LOG}"
  echo "[train_IT.sh] Logging stderr to ${ERR_LOG}" >&2
fi

# -------------------------------
# Official Tulu3 SFT defaults (8B)
# -------------------------------
TOKENIZER_NAME_EXPLICIT=0
TOKENIZER_REVISION_EXPLICIT=0
if [[ -n "${TOKENIZER_NAME+x}" || -n "${TOKENIZER_NAME_OR_PATH+x}" ]]; then
  TOKENIZER_NAME_EXPLICIT=1
fi
if [[ -n "${TOKENIZER_REVISION+x}" ]]; then
  TOKENIZER_REVISION_EXPLICIT=1
fi

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B}"
MODEL_REVISION="${MODEL_REVISION:-main}"
MODELING_FAMILY="${MODELING_FAMILY:-$(speed_infer_modeling_family "${MODEL_NAME}")}"
SPEED_MODELING_PATH="${SPEED_MODELING_PATH:-$(speed_modeling_path_for_family "${MODELING_FAMILY}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}")}"
TOKENIZER_NAME="${TOKENIZER_NAME:-${TOKENIZER_NAME_OR_PATH:-${MODEL_NAME}}}"
TOKENIZER_REVISION="${TOKENIZER_REVISION:-${MODEL_REVISION}}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${CHAT_TEMPLATE_NAME:-}}"
if [[ -z "${LLAMA31_INSTRUCT_TEMPLATE+x}" ]]; then
  case "${MODELING_FAMILY}" in
    llama) LLAMA31_INSTRUCT_TEMPLATE=1 ;;
    *) LLAMA31_INSTRUCT_TEMPLATE=0 ;;
  esac
fi
CHAT_TEMPLATE_SOURCE_MODEL="${CHAT_TEMPLATE_SOURCE_MODEL:-}"
CHAT_TEMPLATE_SOURCE_REVISION="${CHAT_TEMPLATE_SOURCE_REVISION:-${TOKENIZER_REVISION}}"
USE_SLOW_TOKENIZER="${USE_SLOW_TOKENIZER:-1}"
ADD_BOS="${ADD_BOS:-0}"
PREFIX_BOS_SPECIAL_TOKEN="${PREFIX_BOS_SPECIAL_TOKEN:-${BOS_SPECIAL_TOKEN:-}}"

if [[ "${LLAMA31_INSTRUCT_TEMPLATE}" == "1" || "${LLAMA31_INSTRUCT_TEMPLATE}" == "true" || "${LLAMA31_INSTRUCT_TEMPLATE}" == "True" ]]; then
  if [[ -z "${CHAT_TEMPLATE_SOURCE_MODEL}" ]]; then
    CHAT_TEMPLATE_SOURCE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
  fi
fi

if [[ -n "${CHAT_TEMPLATE_SOURCE_MODEL}" ]]; then
  # Follow the template tokenizer by default so eos/bos config matches the copied chat template.
  if (( TOKENIZER_NAME_EXPLICIT == 0 )); then
    TOKENIZER_NAME="${CHAT_TEMPLATE_SOURCE_MODEL}"
  fi
  if (( TOKENIZER_REVISION_EXPLICIT == 0 )); then
    TOKENIZER_REVISION="${CHAT_TEMPLATE_SOURCE_REVISION}"
  fi
fi

# Tulu 3 SFT recipe
# IMPORTANT: use decimal for proportions in open-instruct dataset mixer ("1.0" = 100%).
DATASET_MIXER_LIST="${DATASET_MIXER_LIST:-allenai/tulu-3-sft-mixture 0.2}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
LEARNING_RATE="${LEARNING_RATE:-${LR:-5e-6}}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-linear}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-${EPOCHS:-2}}"
SEED="${SEED:-123}"
USE_LORA="${USE_LORA:-0}"
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-$(( LORA_RANK * 2 ))}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-all_linear}"
LORA_MODULES_TO_SAVE="${LORA_MODULES_TO_SAVE:-}"
LORA_CHECKPOINTING_ONLY_ADAPTER="${LORA_CHECKPOINTING_ONLY_ADAPTER:-1}"

# Batch policy: keep effective batch close to official target (EBS=128).
# 8-GPU equivalent of the 64-GPU recipe: 8 * 1 * 16 = 128.
REQUESTED_GPUS_PER_NODE="${REQUESTED_GPUS_PER_NODE:-4}"
NUM_MACHINES="${NUM_MACHINES:-1}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-${REQUESTED_GPUS_PER_NODE}}}"
TARGET_EFFECTIVE_BATCH_SIZE="${TARGET_EFFECTIVE_BATCH_SIZE:-128}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-0}"
PREPROCESSING_NUM_WORKERS="${PREPROCESSING_NUM_WORKERS:-32}"
# Cap dataset.map multiprocessing workers used by open-instruct dataset transformation.
PREPROCESSING_CPU_COUNT="${PREPROCESSING_CPU_COUNT:-32}"
export PREPROCESSING_CPU_COUNT
DATASET_CACHE_MODE="${DATASET_CACHE_MODE:-local}"
DATASET_LOCAL_CACHE_DIR="${DATASET_LOCAL_CACHE_DIR:-${SPEED_DATASET_LOCAL_CACHE_ROOT}}"
PREBUILD_DATASET_CACHE="${PREBUILD_DATASET_CACHE:-1}"
REQUIRE_DATASET_CACHE="${REQUIRE_DATASET_CACHE:-1}"
CACHE_PREBUILD_TIMEOUT="${CACHE_PREBUILD_TIMEOUT:-10800}"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-7200}"

# Runtime
MIXED_PRECISION="${MIXED_PRECISION:-${DTYPE:-bf16}}"
USE_FLASH_ATTN="${USE_FLASH_ATTN:-1}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"
FUSED_OPTIMIZER="${FUSED_OPTIMIZER:-1}"
FAIL_ON_NONFINITE_GRAD="${FAIL_ON_NONFINITE_GRAD:-0}"
GROUP_BY_LENGTH="${GROUP_BY_LENGTH:-0}"
LENGTH_GROUPED_BATCH_MULTIPLIER="${LENGTH_GROUPED_BATCH_MULTIPLIER:-50}"
VANILLA_CE_CHUNK_TOKENS="${VANILLA_CE_CHUNK_TOKENS:-0}" # 0 disables memory-efficient vanilla CE
VANILLA_CE_CHECKPOINT="${VANILLA_CE_CHECKPOINT:-1}"
SPEED_CE_CHUNK_TOKENS="${SPEED_CE_CHUNK_TOKENS:-0}" # 0 disables chunked checkpointed CE
SPEED_CE_CHECKPOINT="${SPEED_CE_CHECKPOINT:-1}"       # 1 recomputes CE chunks in backward to reduce peak memory
export SPEED_CE_CHUNK_TOKENS
export SPEED_CE_CHECKPOINT
DISTRIBUTED_BACKEND="${DISTRIBUTED_BACKEND:-deepspeed}" # deepspeed | ddp
DISTRIBUTED_BACKEND="$(printf '%s' "${DISTRIBUTED_BACKEND}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
case "${DISTRIBUTED_BACKEND}" in
  deepspeed|ds) DISTRIBUTED_BACKEND="deepspeed" ;;
  ddp|distributed|torch|pytorch) DISTRIBUTED_BACKEND="ddp" ;;
  *) echo "[train_IT.sh] ERROR: DISTRIBUTED_BACKEND must be ddp or deepspeed; got '${DISTRIBUTED_BACKEND}'." >&2; exit 2 ;;
esac
DEEPSPEED_STAGE="${DEEPSPEED_STAGE:-3}"
DEEPSPEED_STAGE="$(printf '%s' "${DEEPSPEED_STAGE}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')"
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" ]]; then
  case "${DEEPSPEED_STAGE}" in
    2|stage2|zero2|zero-2) DEEPSPEED_STAGE="2" ;;
    3|stage3|zero3|zero-3) DEEPSPEED_STAGE="3" ;;
    *) echo "[train_IT.sh] ERROR: DEEPSPEED_STAGE must be 2 or 3; got '${DEEPSPEED_STAGE}'." >&2; exit 2 ;;
  esac
fi
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" && "${DEEPSPEED_STAGE}" == "3" && "${VANILLA_CE_CHUNK_TOKENS}" =~ ^[0-9]+$ && "${VANILLA_CE_CHUNK_TOKENS}" -gt 0 ]]; then
  echo "[train_IT.sh] WARN: VANILLA_CE_CHUNK_TOKENS=${VANILLA_CE_CHUNK_TOKENS} is incompatible with DeepSpeed ZeRO-3; setting it to 0." >&2
  VANILLA_CE_CHUNK_TOKENS=0
fi
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" && "${DEEPSPEED_STAGE}" == "3" && "${SPEED_CE_CHUNK_TOKENS}" =~ ^[0-9]+$ && "${SPEED_CE_CHUNK_TOKENS}" -gt 0 ]]; then
  echo "[train_IT.sh] WARN: SPEED_CE_CHUNK_TOKENS=${SPEED_CE_CHUNK_TOKENS} is incompatible with DeepSpeed ZeRO-3; setting it to 0." >&2
  SPEED_CE_CHUNK_TOKENS=0
fi
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" && "${DEEPSPEED_STAGE}" == "3" && ( "${GRADIENT_CHECKPOINTING}" == "1" || "${GRADIENT_CHECKPOINTING}" == "true" || "${GRADIENT_CHECKPOINTING}" == "True" ) ]]; then
  echo "[train_IT.sh] WARN: GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING} can recompute ZeRO-3-sharded parameters with different metadata; setting it to 0." >&2
  GRADIENT_CHECKPOINTING=0
fi
if [[ -z "${SYNC_EACH_BATCH+x}" ]]; then
  if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" ]]; then
    # Required for accelerate+DeepSpeed ZeRO gradient partitioning, where no_sync is incompatible.
    SYNC_EACH_BATCH=1
  else
    SYNC_EACH_BATCH=0
  fi
fi
MASTER_PORT="${MASTER_PORT:-0}"
if [[ ! "${MASTER_PORT}" =~ ^[0-9]+$ ]] || (( MASTER_PORT <= 0 )); then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))
  else
    MASTER_PORT=29500
  fi
fi
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-}"
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" && -z "${DEEPSPEED_CONFIG}" ]]; then
  if [[ "${DEEPSPEED_STAGE}" == "2" ]]; then
    for cfg in \
      "${OPEN_INSTRUCT_DIR}/configs/ds_configs/stage2_accelerate.conf" \
      "${OPEN_INSTRUCT_DIR}/configs/ds_configs/deepspeed_zero2.yaml"
    do
      if [[ -f "${cfg}" ]]; then
        DEEPSPEED_CONFIG="${cfg}"
        break
      fi
    done
  else
    for cfg in \
      "${OPEN_INSTRUCT_DIR}/configs/ds_configs/stage3_no_offloading_accelerate.conf" \
      "${OPEN_INSTRUCT_DIR}/configs/ds_configs/stage3_no_offloading.conf" \
      "${OPEN_INSTRUCT_DIR}/configs/ds_configs/ds_zero3_no_offload.json"
    do
      if [[ -f "${cfg}" ]]; then
        DEEPSPEED_CONFIG="${cfg}"
        break
      fi
    done
  fi
fi
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" && ( -z "${DEEPSPEED_CONFIG}" || ! -f "${DEEPSPEED_CONFIG}" ) ]]; then
  echo "[train_IT.sh] ERROR: deepspeed config not found. Set DEEPSPEED_CONFIG explicitly." >&2
  exit 2
fi

# Logging/output
OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_MODEL_FROM_BASE_ROOT}}"
RUN_PREFIX="${RUN_PREFIX:-$(speed_backbone_run_prefix "${MODEL_NAME}")}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-epoch}"
KEEP_LAST_N_CHECKPOINTS="${KEEP_LAST_N_CHECKPOINTS:-2}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
DATASET_MIX_DIR="${DATASET_MIX_DIR:-${OUTPUT_ROOT}}"
PUSH_TO_HUB="${PUSH_TO_HUB:-0}"
HF_ENTITY="${HF_ENTITY:-}"
HF_REPO_ID="${HF_REPO_ID:-}"
HF_REPO_REVISION="${HF_REPO_REVISION:-}"
WITH_TRACKING="${WITH_TRACKING:-0}"
WANDB_PROJECT_NAME="${WANDB_PROJECT_NAME:-speed}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_MODE="${WANDB_MODE:-disabled}"  # online | offline | disabled
WANDB_API_KEY_FILE="${WANDB_API_KEY_FILE:-}"  # optional path to a file containing the API key
SYSTEM_PROMPT_OVERRIDE="${SYSTEM_PROMPT_OVERRIDE:-You are a helpful assistant.}"

SPEED="${SPEED:-1}"
if [[ "${SPEED}" == "1" || "${SPEED}" == "true" || "${SPEED}" == "True" ]]; then
  LOWER_LAYERS="${LOWER_LAYERS:-16}"
  LOWER_LAYERS_LIST="${LOWER_LAYERS_LIST:-${LOWER_LAYERS}}"
else
  LOWER_LAYERS="${LOWER_LAYERS:-0}"
  LOWER_LAYERS_LIST="${LOWER_LAYERS_LIST:-${LOWER_LAYERS}}"
fi
PREFILL_MODE="${PREFILL_MODE:-lower}"
PREFILL_ATTN="${PREFILL_ATTN:-causal}"
USE_CONTEXT_MODE="${USE_CONTEXT_MODE:-0}"
if speed_bool_enabled "${USE_CONTEXT_MODE}"; then
  SPEED_UPPER_TARGETS="bos,user,assistant"
else
  SPEED_UPPER_TARGETS="${SPEED_UPPER_TARGETS:-bos,assistant}"
  SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${SPEED_UPPER_TARGETS}")"
fi
UPPER_ATTENTION_MODE="${UPPER_ATTENTION_MODE:-causal}" # causal | self_only
SPEED_LOSS_SCOPE="${SPEED_LOSS_SCOPE:-last_turn}" # last_turn | all_assistant
SPEED_STREAM_BACKWARD="${SPEED_STREAM_BACKWARD:-0}"
SPEED_PROFILE_MEMORY_STEPS="${SPEED_PROFILE_MEMORY_STEPS:-0}"
USE_SINGLE_ONLY="${USE_SINGLE_ONLY:-1}"

# Optional passthrough args for quick experiments
EXTRA_FINETUNE_ARGS="${EXTRA_FINETUNE_ARGS:-}"

mkdir -p "${OUTPUT_ROOT}" "${DATASET_LOCAL_CACHE_DIR}"

read -r -a DATASET_MIX_ARR <<< "${DATASET_MIXER_LIST}"
if (( ${#DATASET_MIX_ARR[@]} == 0 )) || (( ${#DATASET_MIX_ARR[@]} % 2 != 0 )); then
  echo "[train_IT.sh] ERROR: DATASET_MIXER_LIST must be pairs: '<dataset> <weight> ...'" >&2
  echo "[train_IT.sh] got: ${DATASET_MIXER_LIST}" >&2
  exit 2
fi

# Common pitfall in open-instruct: "1" means 1 sample, while "1.0" means full dataset.
for ((i=1; i<${#DATASET_MIX_ARR[@]}; i+=2)); do
  if [[ "${DATASET_MIX_ARR[i]}" =~ ^[0-9]+$ ]]; then
    echo "[train_IT.sh] WARN: dataset weight '${DATASET_MIX_ARR[i]}' is an integer (sample count)." >&2
    echo "[train_IT.sh]       Use decimal form like '1.0' for full dataset fraction." >&2
  fi
done

if [[ "${NPROC_PER_NODE}" == "0" ]]; then
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a _gpu_arr <<< "${CUDA_VISIBLE_DEVICES}"
    NPROC_PER_NODE="${#_gpu_arr[@]}"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L | wc -l | tr -d ' ')"
  else
    NPROC_PER_NODE=1
  fi
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
if (( NPROC_PER_NODE < 1 )); then
  NPROC_PER_NODE=1
fi
VISIBLE_GPUS_PER_NODE=0
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
  IFS=',' read -r -a _visible_gpu_arr <<< "${CUDA_VISIBLE_DEVICES}"
  VISIBLE_GPUS_PER_NODE="${#_visible_gpu_arr[@]}"
elif [[ "${SLURM_GPUS_ON_NODE:-}" =~ ^[0-9]+$ ]]; then
  VISIBLE_GPUS_PER_NODE="${SLURM_GPUS_ON_NODE}"
fi
if (( VISIBLE_GPUS_PER_NODE > 0 && NPROC_PER_NODE > VISIBLE_GPUS_PER_NODE )); then
  echo "[train_IT.sh] WARN: NPROC_PER_NODE=${NPROC_PER_NODE} exceeds visible GPUs=${VISIBLE_GPUS_PER_NODE}; using ${VISIBLE_GPUS_PER_NODE}."
  NPROC_PER_NODE="${VISIBLE_GPUS_PER_NODE}"
fi
if (( NPROC_PER_NODE != REQUESTED_GPUS_PER_NODE )); then
  echo "[train_IT.sh] WARN: REQUESTED_GPUS_PER_NODE=${REQUESTED_GPUS_PER_NODE}, detected NPROC_PER_NODE=${NPROC_PER_NODE}."
  echo "[train_IT.sh]       Check SLURM allocation or override NPROC_PER_NODE explicitly."
fi
base_effective=$(( NPROC_PER_NODE * PER_DEVICE_TRAIN_BATCH_SIZE ))
if (( base_effective < 1 )); then
  echo "[train_IT.sh] ERROR: invalid base_effective=${base_effective}" >&2
  exit 2
fi
if (( GRADIENT_ACCUMULATION_STEPS <= 0 )); then
  GRADIENT_ACCUMULATION_STEPS=$(( (TARGET_EFFECTIVE_BATCH_SIZE + base_effective - 1) / base_effective ))
fi
if (( GRADIENT_ACCUMULATION_STEPS < 1 )); then
  GRADIENT_ACCUMULATION_STEPS=1
fi
EFFECTIVE_BATCH_SIZE=$(( base_effective * GRADIENT_ACCUMULATION_STEPS ))

if (( EFFECTIVE_BATCH_SIZE != TARGET_EFFECTIVE_BATCH_SIZE )); then
  echo "[train_IT.sh] WARN: exact target EBS=${TARGET_EFFECTIVE_BATCH_SIZE} not reached; using ${EFFECTIVE_BATCH_SIZE}."
fi

use_lora_enabled() {
  [[ "${USE_LORA}" == "1" || "${USE_LORA}" == "true" || "${USE_LORA}" == "True" ]]
}

if [[ "${LAUNCH_BACKEND}" == "local" ]] && ! dry_run_enabled && use_lora_enabled; then
  if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import peft  # noqa: F401
PY
  then
    echo "[train_IT.sh] ERROR: USE_LORA requires peft in ${PYTHON_BIN}." >&2
    exit 2
  fi
fi

wandb_enabled() {
  [[ "${WITH_TRACKING}" == "1" || "${WITH_TRACKING}" == "true" || "${WITH_TRACKING}" == "True" ]]
}

wandb_online_mode() {
  [[ "${WANDB_MODE}" != "offline" && "${WANDB_MODE}" != "disabled" ]]
}

wandb_active() {
  wandb_enabled && [[ "${WANDB_MODE}" != "disabled" ]]
}

wandb_has_auth() {
  "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
from wandb.sdk.internal.internal_api import Api as InternalApi
api = InternalApi()
raise SystemExit(0 if bool(api.api_key) else 1)
PY
}

ensure_wandb_auth() {
  if ! wandb_active; then
    return
  fi

  if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import wandb  # noqa: F401
PY
  then
    echo "[train_IT.sh] ERROR: wandb package is not installed in ${PYTHON_BIN}." >&2
    echo "[train_IT.sh] Install it in the training env (e.g., 'pip install wandb')." >&2
    exit 2
  fi

  export WANDB_MODE
  export WANDB_DISABLED=false
  export WANDB_PROJECT="${WANDB_PROJECT_NAME}"
  if [[ -n "${WANDB_ENTITY}" ]]; then
    export WANDB_ENTITY
  fi

  if ! wandb_online_mode; then
    echo "[train_IT.sh] WANDB_MODE=${WANDB_MODE}; W&B online upload is disabled by config."
    return
  fi

  local local_wandb_dir="${WANDB_DIR:-${SPEED_WANDB_DIR}}"
  local local_wandb_cache_dir="${WANDB_CACHE_DIR:-${SPEED_WANDB_CACHE_DIR}}"
  if [[ -e "${local_wandb_dir}" && ! -d "${local_wandb_dir}" ]]; then
    local_wandb_dir="${LOCAL_TMPDIR}/wandb"
  fi
  if [[ -e "${local_wandb_cache_dir}" && ! -d "${local_wandb_cache_dir}" ]]; then
    local_wandb_cache_dir="${LOCAL_TMPDIR}/wandb_cache"
  fi
  mkdir -p "${local_wandb_dir}" "${local_wandb_cache_dir}"
  export WANDB_DIR="${local_wandb_dir}"
  export WANDB_CACHE_DIR="${local_wandb_cache_dir}"

  # Optional key file path for non-interactive SLURM jobs.
  if [[ -z "${WANDB_API_KEY:-}" && -n "${WANDB_API_KEY_FILE}" ]]; then
    if [[ ! -r "${WANDB_API_KEY_FILE}" ]]; then
      echo "[train_IT.sh] ERROR: WANDB_API_KEY_FILE is not readable: ${WANDB_API_KEY_FILE}" >&2
      exit 2
    fi
    WANDB_API_KEY="$(head -n 1 "${WANDB_API_KEY_FILE}" | tr -d '\r\n')"
    export WANDB_API_KEY
  fi

  if ! wandb_has_auth; then
    if [[ -n "${WANDB_API_KEY:-}" ]]; then
      "${PYTHON_BIN}" -m wandb login --relogin --verify "${WANDB_API_KEY}" >/dev/null
    fi
  fi

  if ! wandb_has_auth; then
    echo "[train_IT.sh] ERROR: W&B authentication not found." >&2
    echo "[train_IT.sh] Set WANDB_API_KEY or WANDB_API_KEY_FILE, or run 'wandb login' in the training env." >&2
    exit 2
  fi
}

if [[ "${LAUNCH_BACKEND}" == "local" ]] && ! dry_run_enabled; then
  ensure_wandb_auth
fi

echo "[train_IT.sh] Official open-instruct SFT launch"
echo "  LAUNCH_BACKEND=${LAUNCH_BACKEND}"
if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" ]]; then
  echo "  DISTRIBUTED_BACKEND=${DISTRIBUTED_BACKEND} | DEEPSPEED_STAGE=${DEEPSPEED_STAGE} | DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG}"
else
  echo "  DISTRIBUTED_BACKEND=${DISTRIBUTED_BACKEND}"
fi
echo "  OPEN_INSTRUCT_DIR=${OPEN_INSTRUCT_DIR}"
echo "  MODEL_NAME=${MODEL_NAME}"
echo "  TOKENIZER_NAME=${TOKENIZER_NAME} | CHAT_TEMPLATE=${CHAT_TEMPLATE} | CHAT_TEMPLATE_SOURCE_MODEL=${CHAT_TEMPLATE_SOURCE_MODEL:-<none>} | LLAMA31_INSTRUCT_TEMPLATE=${LLAMA31_INSTRUCT_TEMPLATE} | ADD_BOS=${ADD_BOS} | PREFIX_BOS_SPECIAL_TOKEN=${PREFIX_BOS_SPECIAL_TOKEN:-<none>}"
echo "  DATASET_MIXER_LIST=${DATASET_MIXER_LIST}"
echo "  DATASET_CACHE_MODE=${DATASET_CACHE_MODE} | DATASET_LOCAL_CACHE_DIR=${DATASET_LOCAL_CACHE_DIR} | PREBUILD_DATASET_CACHE=${PREBUILD_DATASET_CACHE} | REQUIRE_DATASET_CACHE=${REQUIRE_DATASET_CACHE}"
echo "  MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH} | LR=${LEARNING_RATE} | LR_SCHEDULER=${LR_SCHEDULER_TYPE} | WARMUP_RATIO=${WARMUP_RATIO} | EPOCHS=${NUM_TRAIN_EPOCHS}"
echo "  REQUESTED_GPUS_PER_NODE=${REQUESTED_GPUS_PER_NODE} | NPROC_PER_NODE=${NPROC_PER_NODE} | PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE} | GRAD_ACC=${GRADIENT_ACCUMULATION_STEPS} | EFFECTIVE_BATCH=${EFFECTIVE_BATCH_SIZE}"
echo "  PREPROCESSING_CPU_COUNT=${PREPROCESSING_CPU_COUNT}"
echo "  MIXED_PRECISION=${MIXED_PRECISION} | USE_FLASH_ATTN=${USE_FLASH_ATTN} | GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING} | FUSED_OPTIMIZER=${FUSED_OPTIMIZER} | FAIL_ON_NONFINITE_GRAD=${FAIL_ON_NONFINITE_GRAD}"
echo "  GROUP_BY_LENGTH=${GROUP_BY_LENGTH} | LENGTH_GROUPED_BATCH_MULTIPLIER=${LENGTH_GROUPED_BATCH_MULTIPLIER}"
echo "  VANILLA_CE_CHUNK_TOKENS=${VANILLA_CE_CHUNK_TOKENS} | VANILLA_CE_CHECKPOINT=${VANILLA_CE_CHECKPOINT}"
echo "  SPEED_CE_CHUNK_TOKENS=${SPEED_CE_CHUNK_TOKENS} | SPEED_CE_CHECKPOINT=${SPEED_CE_CHECKPOINT}"
echo "  SYNC_EACH_BATCH=${SYNC_EACH_BATCH}"
echo "  TRAIN_TIMEOUT=${TRAIN_TIMEOUT} | CACHE_PREBUILD_TIMEOUT=${CACHE_PREBUILD_TIMEOUT}"
echo "  USE_LORA=${USE_LORA} | LORA_RANK=${LORA_RANK} | LORA_ALPHA=${LORA_ALPHA} | LORA_DROPOUT=${LORA_DROPOUT} | LORA_TARGET_MODULES=${LORA_TARGET_MODULES} | LORA_MODULES_TO_SAVE=${LORA_MODULES_TO_SAVE:-auto} | LORA_CHECKPOINTING_ONLY_ADAPTER=${LORA_CHECKPOINTING_ONLY_ADAPTER}"
echo "  OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "  DATASET_MIX_DIR=${DATASET_MIX_DIR} | CHECKPOINTING_STEPS=${CHECKPOINTING_STEPS} | KEEP_LAST_N_CHECKPOINTS=${KEEP_LAST_N_CHECKPOINTS}"
echo "  SPEED=${SPEED} | LOWER_LAYERS=${LOWER_LAYERS} | SPEED_UPPER_TARGETS=${SPEED_UPPER_TARGETS} | USE_CONTEXT_MODE=${USE_CONTEXT_MODE} | PREFILL_MODE=${PREFILL_MODE} | PREFILL_ATTN=${PREFILL_ATTN} | SPEED_LOSS_SCOPE=${SPEED_LOSS_SCOPE} | SPEED_STREAM_BACKWARD=${SPEED_STREAM_BACKWARD} | SPEED_PROFILE_MEMORY_STEPS=${SPEED_PROFILE_MEMORY_STEPS} | USE_SINGLE_ONLY=${USE_SINGLE_ONLY}"
echo "  SYSTEM_PROMPT_OVERRIDE=${SYSTEM_PROMPT_OVERRIDE}"
echo "  HF: push_to_hub=${PUSH_TO_HUB} | hf_entity=${HF_ENTITY:-<auth user>} | hf_repo_id=${HF_REPO_ID:-<run_name_basename>} | hf_repo_revision=${HF_REPO_REVISION:-<auto>}"
if wandb_active; then
  echo "  W&B: enabled (mode=${WANDB_MODE}, project=${WANDB_PROJECT_NAME}, entity=${WANDB_ENTITY:-<default>})"
else
  echo "  W&B: disabled (WITH_TRACKING=${WITH_TRACKING}, WANDB_MODE=${WANDB_MODE})"
fi

speed_run_name() {
  local speed_layers="$1"
  local upper_targets_suffix
  upper_targets_suffix="$(speed_upper_targets_run_suffix "${SPEED_UPPER_TARGETS}")"
  local name="${RUN_PREFIX}_SPEED-${speed_layers}-${upper_targets_suffix}"
  if speed_bool_enabled "${USE_CONTEXT_MODE}"; then
    name="${name}_ContextMode"
  fi
  if [[ -n "${PREFIX_BOS_SPECIAL_TOKEN}" ]]; then
    name="${name}_PrefixBoS"
  fi
  printf '%s\n' "${name}"
}

normalize_upper_attention_mode() {
  local mode_norm
  mode_norm="$(echo "${1:-causal}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')"
  case "${mode_norm}" in
    ""|causal|normal|default|full|causal_attention)
      printf '%s' "causal"
      ;;
    self|self_only|solo|solo2|solo_v2|solo_attention_v2)
      printf '%s' "self_only"
      ;;
    *)
      echo "[train_IT.sh] ERROR: Unsupported UPPER_ATTENTION_MODE='${1}'. Use causal or self_only." >&2
      exit 2
      ;;
  esac
}

run_one() {
  local run_name="$1"
  local speed_layers="$2"
  local final_run_name="${run_name}"

  local finetune_args=(
    open_instruct/finetune.py
    --model_name_or_path "${MODEL_NAME}"
    --model_revision "${MODEL_REVISION}"
    --tokenizer_name "${TOKENIZER_NAME}"
    --tokenizer_revision "${TOKENIZER_REVISION}"
    --dataset_mixer_list "${DATASET_MIX_ARR[@]}"
    --dataset_mixer_list_splits train
    --dataset_mix_dir "${DATASET_MIX_DIR}"
    --dataset_cache_mode "${DATASET_CACHE_MODE}"
    --dataset_local_cache_dir "${DATASET_LOCAL_CACHE_DIR}"
    --max_seq_length "${MAX_SEQ_LENGTH}"
    --preprocessing_num_workers "${PREPROCESSING_NUM_WORKERS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --sync_each_batch "${SYNC_EACH_BATCH}"
    --learning_rate "${LEARNING_RATE}"
    --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
    --warmup_ratio "${WARMUP_RATIO}"
    --weight_decay "${WEIGHT_DECAY}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --output_dir "${OUTPUT_ROOT}"
    --exp_name "${final_run_name}"
    --logging_steps "${LOGGING_STEPS}"
    --seed "${SEED}"
    --checkpointing_steps "${CHECKPOINTING_STEPS}"
    --keep_last_n_checkpoints "${KEEP_LAST_N_CHECKPOINTS}"
    --speed_profile_memory_steps "${SPEED_PROFILE_MEMORY_STEPS}"
    --system_prompt_override "${SYSTEM_PROMPT_OVERRIDE}"
  )

  if use_lora_enabled; then
    local lora_modules_to_save="${LORA_MODULES_TO_SAVE}"
    if [[ -z "${lora_modules_to_save}" ]]; then
      if [[ -n "${PREFIX_BOS_SPECIAL_TOKEN}" ]]; then
        lora_modules_to_save="embed_tokens"
      else
        lora_modules_to_save=""
      fi
    elif [[ "${lora_modules_to_save}" == "none" || "${lora_modules_to_save}" == "None" || "${lora_modules_to_save}" == "NONE" ]]; then
      lora_modules_to_save=""
    fi
    finetune_args+=(
      --use_lora
      --lora_rank "${LORA_RANK}"
      --lora_alpha "${LORA_ALPHA}"
      --lora_dropout "${LORA_DROPOUT}"
      --lora_target_modules "${LORA_TARGET_MODULES}"
    )
    if [[ -n "${lora_modules_to_save}" ]]; then
      finetune_args+=(--lora_modules_to_save "${lora_modules_to_save}")
    fi
    if [[ "${LORA_CHECKPOINTING_ONLY_ADAPTER}" == "1" || "${LORA_CHECKPOINTING_ONLY_ADAPTER}" == "true" || "${LORA_CHECKPOINTING_ONLY_ADAPTER}" == "True" ]]; then
      finetune_args+=(--lora_checkpointing_only_adapter True)
    else
      finetune_args+=(--lora_checkpointing_only_adapter False)
    fi
  fi

  if [[ -n "${CHAT_TEMPLATE_SOURCE_MODEL}" ]]; then
    finetune_args+=(--chat_template_source_name_or_path "${CHAT_TEMPLATE_SOURCE_MODEL}")
    if [[ -n "${CHAT_TEMPLATE_SOURCE_REVISION}" ]]; then
      finetune_args+=(--chat_template_source_revision "${CHAT_TEMPLATE_SOURCE_REVISION}")
    fi
  elif [[ -n "${CHAT_TEMPLATE}" ]]; then
    finetune_args+=(--chat_template_name "${CHAT_TEMPLATE}")
  fi

  if [[ "${PUSH_TO_HUB}" == "1" || "${PUSH_TO_HUB}" == "true" || "${PUSH_TO_HUB}" == "True" ]]; then
    finetune_args+=(--push_to_hub True)
    local hf_repo_id_arg="${HF_REPO_ID}"
    local hf_entity_arg="${HF_ENTITY}"
    local hf_repo_revision_arg="${HF_REPO_REVISION}"
    if [[ -z "${hf_repo_id_arg}" ]]; then
      hf_repo_id_arg="${final_run_name##*/}"
      hf_repo_revision_arg="${hf_repo_revision_arg:-main}"
    elif [[ "${hf_repo_id_arg}" == */* ]]; then
      hf_entity_arg="${hf_repo_id_arg%%/*}"
      hf_repo_id_arg="${hf_repo_id_arg#*/}"
    fi
    if [[ -n "${hf_entity_arg}" ]]; then
      finetune_args+=(--hf_entity "${hf_entity_arg}")
    fi
    finetune_args+=(--hf_repo_id "${hf_repo_id_arg}")
    if [[ -n "${hf_repo_revision_arg}" ]]; then
      finetune_args+=(--hf_repo_revision "${hf_repo_revision_arg}")
    fi
  else
    finetune_args+=(--push_to_hub False)
  fi

  if [[ "${USE_FLASH_ATTN}" == "1" || "${USE_FLASH_ATTN}" == "true" || "${USE_FLASH_ATTN}" == "True" ]]; then
    finetune_args+=(--use_flash_attn)
  fi
  if [[ "${USE_SLOW_TOKENIZER}" == "1" || "${USE_SLOW_TOKENIZER}" == "true" || "${USE_SLOW_TOKENIZER}" == "True" ]]; then
    finetune_args+=(--use_slow_tokenizer)
  fi
  if [[ "${GRADIENT_CHECKPOINTING}" == "1" || "${GRADIENT_CHECKPOINTING}" == "true" || "${GRADIENT_CHECKPOINTING}" == "True" ]]; then
    finetune_args+=(--gradient_checkpointing)
  fi
  if [[ "${FUSED_OPTIMIZER}" == "0" || "${FUSED_OPTIMIZER}" == "false" || "${FUSED_OPTIMIZER}" == "False" ]]; then
    finetune_args+=(--fused_optimizer False)
  fi
  if [[ "${FAIL_ON_NONFINITE_GRAD}" == "1" || "${FAIL_ON_NONFINITE_GRAD}" == "true" || "${FAIL_ON_NONFINITE_GRAD}" == "True" ]]; then
    finetune_args+=(--fail_on_nonfinite_grad True)
  fi
  if [[ "${GROUP_BY_LENGTH}" == "1" || "${GROUP_BY_LENGTH}" == "true" || "${GROUP_BY_LENGTH}" == "True" ]]; then
    finetune_args+=(--group_by_length --length_grouped_batch_multiplier "${LENGTH_GROUPED_BATCH_MULTIPLIER}")
  fi
  if (( VANILLA_CE_CHUNK_TOKENS > 0 )); then
    finetune_args+=(--vanilla_ce_chunk_tokens "${VANILLA_CE_CHUNK_TOKENS}")
    if [[ "${VANILLA_CE_CHECKPOINT}" == "0" || "${VANILLA_CE_CHECKPOINT}" == "false" || "${VANILLA_CE_CHECKPOINT}" == "False" ]]; then
      finetune_args+=(--vanilla_ce_checkpoint False)
    else
      finetune_args+=(--vanilla_ce_checkpoint True)
    fi
  fi

  if [[ "${ADD_BOS}" == "1" || "${ADD_BOS}" == "true" || "${ADD_BOS}" == "True" ]]; then
    finetune_args+=(--add_bos)
  fi
  if [[ -n "${PREFIX_BOS_SPECIAL_TOKEN}" ]]; then
    finetune_args+=(--prefix_bos_special_token "${PREFIX_BOS_SPECIAL_TOKEN}")
  fi
  finetune_args+=(--modeling_family "${MODELING_FAMILY}" --speed_modeling_path "${SPEED_MODELING_PATH}")

  if [[ "${SPEED}" == "1" || "${SPEED}" == "true" || "${SPEED}" == "True" ]]; then
    local speed_loss_scope_norm
    speed_loss_scope_norm="$(echo "${SPEED_LOSS_SCOPE}" | tr '[:upper:]' '[:lower:]')"
    case "${speed_loss_scope_norm}" in
      last|last_turn)
        speed_loss_scope_norm="last_turn"
        ;;
      all|all_assistant)
        speed_loss_scope_norm="all_assistant"
        ;;
      *)
        echo "[train_IT.sh] ERROR: Unsupported SPEED_LOSS_SCOPE='${SPEED_LOSS_SCOPE}'. Use last_turn or all_assistant." >&2
        exit 2
        ;;
    esac
    if [[ "${speed_loss_scope_norm}" == "all_assistant" ]]; then
      if [[ "${USE_SINGLE_ONLY}" == "1" || "${USE_SINGLE_ONLY}" == "true" || "${USE_SINGLE_ONLY}" == "True" ]]; then
        echo "[train_IT.sh] INFO: forcing USE_SINGLE_ONLY=0 for unified all_assistant training." >&2
      fi
    elif [[ "${USE_SINGLE_ONLY}" == "1" || "${USE_SINGLE_ONLY}" == "true" || "${USE_SINGLE_ONLY}" == "True" ]]; then
      finetune_args+=(--use_single_only)
    fi
    finetune_args+=(
      --speed
      --lower_layers "${speed_layers}"
      --prefill_mode "${PREFILL_MODE}"
      --prefill_attn "${PREFILL_ATTN}"
      --speed_upper_targets "${SPEED_UPPER_TARGETS}"
      --use_context_mode "${USE_CONTEXT_MODE}"
      --upper_attention_mode "$(normalize_upper_attention_mode "${UPPER_ATTENTION_MODE}")"
      --speed_loss_scope "${speed_loss_scope_norm}"
    )
  else
    if [[ "${USE_SINGLE_ONLY}" == "1" || "${USE_SINGLE_ONLY}" == "true" || "${USE_SINGLE_ONLY}" == "True" ]]; then
      finetune_args+=(--use_single_only)
    fi
  fi

  if [[ -n "${EXTRA_FINETUNE_ARGS}" ]]; then
    read -r -a EXTRA_ARR <<< "${EXTRA_FINETUNE_ARGS}"
    finetune_args+=("${EXTRA_ARR[@]}")
  fi

  local cmd=(
    "${ACCELERATE_CMD}" launch
    --dynamo_backend no
    --mixed_precision "${MIXED_PRECISION}"
    --num_machines "${NUM_MACHINES}"
    --num_processes "${NPROC_PER_NODE}"
  )
  if [[ "${DISTRIBUTED_BACKEND}" == "ddp" && "${NPROC_PER_NODE}" =~ ^[0-9]+$ && "${NPROC_PER_NODE}" -gt 1 ]]; then
    cmd+=(--multi_gpu)
  fi
  if [[ "${DISTRIBUTED_BACKEND}" == "deepspeed" ]]; then
    cmd+=(
      --use_deepspeed
      --deepspeed_config_file "${DEEPSPEED_CONFIG}"
      --deepspeed_multinode_launcher standard
    )
  fi
  # Pass 0 through so accelerate auto-selects a free port instead of falling back to 29500.
  cmd+=(--main_process_port "${MASTER_PORT}")
  cmd+=("${finetune_args[@]}" --timeout "${TRAIN_TIMEOUT}")
  if speed_bool_enabled "${REQUIRE_DATASET_CACHE}"; then
    cmd+=(--dataset_require_cache)
  fi
  if wandb_active; then
    cmd+=(--with_tracking --report_to wandb --wandb_project_name "${WANDB_PROJECT_NAME}")
    if [[ -n "${WANDB_ENTITY}" ]]; then
      cmd+=(--wandb_entity "${WANDB_ENTITY}")
    fi
  fi

  echo "[train_IT.sh] run=${final_run_name}"
  if speed_bool_enabled "${PREBUILD_DATASET_CACHE}"; then
    local prebuild_cmd=("${PYTHON_BIN:-python}" "${finetune_args[@]}" --cache_dataset_only --timeout "${CACHE_PREBUILD_TIMEOUT}")
    echo "[train_IT.sh] prebuild_dataset_cache: CUDA_VISIBLE_DEVICES='' ${prebuild_cmd[*]}"
  fi
  echo "[train_IT.sh] train: ${cmd[*]}"
  if dry_run_enabled; then
    echo "[train_IT.sh] DRY_RUN=1; commands not executed."
    return 0
  fi

  if speed_bool_enabled "${PREBUILD_DATASET_CACHE}"; then
    (
      cd "${OPEN_INSTRUCT_DIR}"
      CUDA_VISIBLE_DEVICES="" "${prebuild_cmd[@]}"
    )
  fi

  if wandb_active; then
    export WANDB_NAME="${final_run_name}"
    export WANDB_RUN_GROUP="${RUN_PREFIX}"
    export WANDB_TAGS="${RUN_PREFIX}"
  fi
  (
    cd "${OPEN_INSTRUCT_DIR}"
    "${cmd[@]}"
  )
}

if [[ "${SPEED}" == "1" || "${SPEED}" == "true" || "${SPEED}" == "True" ]]; then
  normalize_upper_attention_mode "${UPPER_ATTENTION_MODE}" >/dev/null
  for k in ${LOWER_LAYERS_LIST}; do
    run_one "$(speed_run_name "${k}")" "${k}"
  done
else
  vanilla_run_name="${RUN_PREFIX}_SFT"
  if [[ -n "${PREFIX_BOS_SPECIAL_TOKEN}" ]]; then
    vanilla_run_name="${vanilla_run_name}_PrefixBoS"
  fi
  run_one "${vanilla_run_name}" "0"
fi
