#! /bin/bash

set -euo pipefail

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

# -------------------------------
# User switches
# -------------------------------

# Explicit downstream inference selectors.
export INFERENCE_MODE="${INFERENCE_MODE:-speed}"      # speed | vanilla
export INFERENCE_ENGINE="${INFERENCE_ENGINE:-vllm}"   # hf | vllm

# Usually "auto" is easiest:
# - local filesystem path => local
# - HF repo id (org/name)   => hf
export MODEL_SOURCE="${MODEL_SOURCE:-auto}"
export MODEL_NAME="${MODEL_NAME:-}"
export NUM_SUFFIX_SPECIALS="${NUM_SUFFIX_SPECIALS:-0}"
export FUSION_MODE="${FUSION_MODE:-auto}"  # auto | upper_only | inband
export ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-auto}"  # auto | off | sdpa_sigmoid

# Leave MODEL_LOCATION empty to let eval_IT.sh pick the mode-specific default:
# - INFERENCE_MODE=vanilla      -> VANILLA_MODEL_LOCATION
# - INFERENCE_MODE=speed        -> SPEED_MODEL_LOCATION
#
# Keep these on the unfused/base checkpoints so eval_IT_impl.sh can resolve
# no-fusion, upper-only, inband, and sdpa_sigmoid-gated variants from the
# same control knobs.
if [[ -f "${REPO_DIR}/env.sh" ]]; then
  source "${REPO_DIR}/env.sh"
fi
if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
source "${SCRIPT_DIR}/internal/speed_switches.sh"

DEFAULT_VANILLA_MODEL_LOCATION="${SPEED_MODEL_FROM_DOWNSTREAM_ROOT:-${SPEED_ROOT}/TaskFT_models}/downstream_sft-vanilla"
export VANILLA_MODEL_LOCATION="${VANILLA_MODEL_LOCATION:-${DEFAULT_VANILLA_MODEL_LOCATION}}"
export SPEED_MODEL_LOCATION="${SPEED_MODEL_LOCATION:-${SPEED_MODEL_FROM_DOWNSTREAM_ROOT:-${SPEED_ROOT}/TaskFT_models}/downstream_sft-speed-k24}"
export MODEL_LOCATION="${MODEL_LOCATION:-}"

# Unified/public runtime knobs.
# Leave empty to use checkpoint metadata / speed_info.txt fallback.
# Set LOWER_LAYERS=24, PREFILL_ATTN=causal, etc. here to force a runtime.
# RUNTIME_PREFILL_LAYERS/PREFILL_LAYERS are accepted only as aliases and are
# collapsed into LOWER_LAYERS so downstream has one layer switch.
export LOWER_LAYERS="${LOWER_LAYERS:-${DOWNSTREAM_LOWER_LAYERS:-${PREFILL_LAYERS:-${RUNTIME_PREFILL_LAYERS:-20}}}}"
export PREFILL_ATTN="${PREFILL_ATTN:-${RUNTIME_PREFILL_ATTN:-}}"
export PREFILL_MODE="${PREFILL_MODE:-lower}"
SPEED_UPPER_TARGETS="${SPEED_UPPER_TARGETS:-bos,assistant}"
export SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${SPEED_UPPER_TARGETS}")"
export USE_CONTEXT_MODE="${USE_CONTEXT_MODE:-0}"
export NO_UPPER_ATTN="${NO_UPPER_ATTN:-0}"
export SPEED_SEE_PAST_ASSISTANT="${SPEED_SEE_PAST_ASSISTANT:-0}"
# Replay mode override for structured speed eval.
# Leave empty to follow checkpoint speed_info/config metadata.
# Options: none | cross | self
export REPLAY_MODULE="${REPLAY_MODULE:-${LAST_LAYER_MODULE:-none}}"
# Replay schedule override: -1 means last upper layer only.
# Ignored when REPLAY_MODULE=none.
# Leave empty to follow checkpoint speed_info/config metadata.
export REPLAY_PER_LAYERS="${REPLAY_PER_LAYERS:--1}"

if [[ -z "${LOWER_LAYERS}" ]]; then unset LOWER_LAYERS; fi
if [[ -z "${PREFILL_ATTN}" ]]; then unset PREFILL_ATTN; fi
if [[ -z "${SPEED_UPPER_TARGETS}" ]]; then unset SPEED_UPPER_TARGETS; fi
if [[ -z "${NO_UPPER_ATTN}" ]]; then unset NO_UPPER_ATTN; fi
if [[ -z "${REPLAY_MODULE}" ]]; then unset REPLAY_MODULE LAST_LAYER_MODULE; fi
if [[ -z "${REPLAY_PER_LAYERS}" ]]; then unset REPLAY_PER_LAYERS; fi
unset RUNTIME_PREFILL_LAYERS PREFILL_LAYERS DOWNSTREAM_LOWER_LAYERS RUNTIME_PREFILL_ATTN

export DOWNSTREAM_DATASETS="${DOWNSTREAM_DATASETS:-${DATASETS:-${DATASET:-mathbench}}}" # hotpotqa nq triviaqa cnn_dailymail sniah omni_math mathbench bigcodebench longbench
export OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_EVAL_DOWNSTREAM_OUTPUT_ROOT:-${SCRIPT_DIR}/TaskFT_eval_outputs}}"
export STOP_SEQUENCE_PRESET="${STOP_SEQUENCE_PRESET:-none}"  # auto | none | summary | prompt_restart
export MAX_DOC_TOKENS="${MAX_DOC_TOKENS:-130000}"  # input document/context truncation budget
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"   # default generation budget
export MIN_LENGTH="${MIN_LENGTH:-1}"
export DOCQA_MAX_NEW_TOKENS="${DOCQA_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
export SUMMARY_MAX_NEW_TOKENS="${SUMMARY_MAX_NEW_TOKENS:-256}"
export CNNDM_MAX_NEW_TOKENS="${CNNDM_MAX_NEW_TOKENS:-${SUMMARY_MAX_NEW_TOKENS}}"
export SNIAH_MAX_NEW_TOKENS="${SNIAH_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
export LONGBENCH_MAX_NEW_TOKENS="${LONGBENCH_MAX_NEW_TOKENS:-}"  # blank follows LongBench-v1 official per-task generation budgets
export LONGBENCH_PROMPT_STYLE="${LONGBENCH_PROMPT_STYLE:-official}"
export LONGBENCH_COT_MAX_NEW_TOKENS="${LONGBENCH_COT_MAX_NEW_TOKENS:-1024}"
export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
export OMNI_MATH_MAX_NEW_TOKENS="${OMNI_MATH_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
export MATHBENCH_MAX_SAMPLES="${MATHBENCH_MAX_SAMPLES:-${MAX_SAMPLES:-1000}}"
export MATHBENCH_MAX_NEW_TOKENS="${MATHBENCH_MAX_NEW_TOKENS:-${MAX_NEW_TOKENS}}"
export NUM_FEWSHOT="${NUM_FEWSHOT:-3}"  # set to 3 for 3-shot downstream eval
export FEWSHOT_SEED="${FEWSHOT_SEED:-1234}"

is_train_jsonl_fewshot_source() {
  case "$1" in
    train|train_jsonl|prepared_jsonl) return 0 ;;
    *) return 1 ;;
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

configure_capsule_downstream_fewshot_policy() {
  local qa_fewshot_file="${REPO_DIR}/data/teacher_cache_overall.correct_only.all.q60000.r1.jsonl"
  local mathbench_answer_file="${REPO_DIR}/data/mathbench_fewshot_solutions.seed1234.jsonl"

  # Capsule-compatible downstream policy:
  # hotpotqa/nq/triviaqa share the prepared DocQA SFT pool; the other
  # datasets keep dataset-native few-shot examples, and S-NIAH is forced
  # zero-shot by eval_IT_impl.sh.
  export FEWSHOT_SPLIT="${FEWSHOT_SPLIT:-train}"
  export FEWSHOT_FORMAT="${FEWSHOT_FORMAT:-multi_turn}"  # multi_turn | single_user
  export FEWSHOT_SOURCE="${FEWSHOT_SOURCE:-train_jsonl}"
  export FEWSHOT_TRAIN_JSONL_DATASETS="${FEWSHOT_TRAIN_JSONL_DATASETS:-hotpotqa,nq,triviaqa}"
  export FEWSHOT_FILE="${FEWSHOT_FILE:-${qa_fewshot_file}}"
  export MATHBENCH_SAMPLE_SEED="${MATHBENCH_SAMPLE_SEED:-${FEWSHOT_SEED}}"
  export MATHBENCH_FEWSHOT_SOURCE="${MATHBENCH_FEWSHOT_SOURCE:-dataset}"
  export MATHBENCH_FEWSHOT_ANSWER_FILE="${MATHBENCH_FEWSHOT_ANSWER_FILE:-${mathbench_answer_file}}"
}

configure_capsule_downstream_fewshot_policy

append_local_downstream_dataset() {
  local dataset="$1"
  if [[ -z "${dataset}" ]]; then
    return
  fi

  case " ${LOCAL_DOWNSTREAM_DATASETS} " in
    *" ${dataset} "*) ;;
    *) LOCAL_DOWNSTREAM_DATASETS="${LOCAL_DOWNSTREAM_DATASETS:+${LOCAL_DOWNSTREAM_DATASETS} }${dataset}" ;;
  esac
}

split_downstream_dataset_selection() {
  local raw_datasets="${DOWNSTREAM_DATASETS//,/ }"
  local dataset

  LOCAL_DOWNSTREAM_DATASETS=""
  for dataset in ${raw_datasets}; do
    case "${dataset}" in
      bigcodebench|bigcode|bcb|bigcodebench:v0.1.4::tulu)
        append_local_downstream_dataset "bigcodebench"
        ;;
      omni-math|omnimath|KbsdJames/Omni-MATH)
        append_local_downstream_dataset "omni_math"
        ;;
      mathbench|MathBench|open-compass/MathBench|https://github.com/open-compass/MathBench)
        append_local_downstream_dataset "mathbench"
        ;;
      longbench|longbench_v1|longbench-v1|LongBench|THUDM/LongBench|longbench_v2|longbench-v2|THUDM/LongBench-v2)
        append_local_downstream_dataset "longbench"
        ;;
      *)
        append_local_downstream_dataset "${dataset}"
        ;;
    esac
  done
}

require_selected_fewshot_files() {
  local dataset
  if ! is_train_jsonl_fewshot_source "${FEWSHOT_SOURCE}"; then
    return
  fi

  for dataset in ${LOCAL_DOWNSTREAM_DATASETS}; do
    if dataset_in_list "${dataset}" "${FEWSHOT_TRAIN_JSONL_DATASETS}"; then
      if [[ ! -f "${FEWSHOT_FILE}" ]]; then
        echo "[eval_TaskFT.sh] ERROR: ${dataset} uses FEWSHOT_SOURCE=${FEWSHOT_SOURCE}, but FEWSHOT_FILE was not found: ${FEWSHOT_FILE}" >&2
        echo "[eval_TaskFT.sh]        Restore data/teacher_cache_overall.correct_only.all.q60000.r1.jsonl or set FEWSHOT_FILE=/path/to/that file." >&2
        exit 2
      fi
      return
    fi
  done
}

split_downstream_dataset_selection
require_selected_fewshot_files

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  RUN_ID_LOCAL="${RUN_ID_LOCAL:-$(date +%Y%m%d_%H%M%S)_$$}"
  export OUT_LOG="${OUT_LOG:-${SPEED_SLURM_OUTPUT_ROOT:-${SCRIPT_DIR}/slurm_output}/eval_TaskFT_${RUN_ID_LOCAL}.out}"
  export ERR_LOG="${ERR_LOG:-${SPEED_SLURM_OUTPUT_ROOT:-${SCRIPT_DIR}/slurm_output}/eval_TaskFT_${RUN_ID_LOCAL}.err}"
fi

if [[ -n "${LOCAL_DOWNSTREAM_DATASETS}" ]]; then
  LOCAL_EVAL_KIND="downstream" \
  DOWNSTREAM_DATASETS="${LOCAL_DOWNSTREAM_DATASETS}" \
  bash "${SCRIPT_DIR}/eval_IT.sh" "$@"
fi
