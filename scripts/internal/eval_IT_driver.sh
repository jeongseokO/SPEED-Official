#! /bin/bash

set -euo pipefail

# Debug prompt boundary logging (speed_inference.py)
export DEBUG_PROMPT_BOUNDARY="${DEBUG_PROMPT_BOUNDARY:-0}"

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

if [[ -f "${REPO_DIR}/env.sh" ]]; then
  source "${REPO_DIR}/env.sh"
fi

if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
source "${SCRIPT_DIR}/internal/speed_switches.sh"

# -------------------------------
# User switches
# -------------------------------

if [[ -n "${INFERENCE_MODE+x}" ]]; then export INFERENCE_MODE_EXPLICIT=1; else export INFERENCE_MODE_EXPLICIT=0; fi
if [[ -n "${INFERENCE_ENGINE+x}" ]]; then export INFERENCE_ENGINE_EXPLICIT=1; else export INFERENCE_ENGINE_EXPLICIT=0; fi
if [[ -n "${MODEL_TYPE+x}" ]]; then export MODEL_TYPE_EXPLICIT=1; else export MODEL_TYPE_EXPLICIT=0; fi
if [[ -n "${LOWER_LAYERS:-}" || -n "${RUNTIME_PREFILL_LAYERS:-}" ]]; then export LOWER_LAYERS_EXPLICIT=1; else export LOWER_LAYERS_EXPLICIT=0; fi
if [[ -n "${PREFILL_ATTN:-}" || -n "${RUNTIME_PREFILL_ATTN:-}" ]]; then export PREFILL_ATTN_EXPLICIT=1; else export PREFILL_ATTN_EXPLICIT=0; fi
if [[ -n "${SPEED_UPPER_TARGETS:-}" ]]; then export SPEED_UPPER_TARGETS_EXPLICIT=1; else export SPEED_UPPER_TARGETS_EXPLICIT=0; fi
if [[ -n "${LOWER_UPPER_POSITION:-}" || -n "${SPEED_LOWER_UPPER_POSITION:-}" ]]; then export LOWER_UPPER_POSITION_EXPLICIT=1; else export LOWER_UPPER_POSITION_EXPLICIT=0; fi
if [[ -n "${USE_CONTEXT_MODE+x}" ]]; then export USE_CONTEXT_MODE_EXPLICIT=1; else export USE_CONTEXT_MODE_EXPLICIT=0; fi
if [[ -n "${NO_UPPER_ATTN+x}" ]]; then export NO_UPPER_ATTN_EXPLICIT=1; else export NO_UPPER_ATTN_EXPLICIT=0; fi
if [[ -n "${SPEED_SEE_PAST_ASSISTANT+x}" ]]; then export SPEED_SEE_PAST_ASSISTANT_EXPLICIT=1; else export SPEED_SEE_PAST_ASSISTANT_EXPLICIT=0; fi
if [[ -n "${PROMPT_ALIGNMENT_PRESET+x}" ]]; then export PROMPT_ALIGNMENT_PRESET_EXPLICIT=1; else export PROMPT_ALIGNMENT_PRESET_EXPLICIT=0; fi
if [[ -n "${TOKENIZER_NAME+x}" ]]; then export TOKENIZER_NAME_EXPLICIT=1; else export TOKENIZER_NAME_EXPLICIT=0; fi
if [[ -n "${CHAT_TEMPLATE_SOURCE_MODEL+x}" ]]; then export CHAT_TEMPLATE_SOURCE_MODEL_EXPLICIT=1; else export CHAT_TEMPLATE_SOURCE_MODEL_EXPLICIT=0; fi
if [[ -n "${CHAT_TEMPLATE_MODE+x}" ]]; then export CHAT_TEMPLATE_MODE_EXPLICIT=1; else export CHAT_TEMPLATE_MODE_EXPLICIT=0; fi
if [[ -n "${ADD_BOS+x}" ]]; then export ADD_BOS_EXPLICIT=1; else export ADD_BOS_EXPLICIT=0; fi
if [[ -n "${SYSTEM_PROMPT+x}" || -n "${SYSTEM_PROMPT_OVERRIDE+x}" ]]; then export SYSTEM_PROMPT_EXPLICIT=1; else export SYSTEM_PROMPT_EXPLICIT=0; fi
if [[ -n "${NUM_SUFFIX_SPECIALS+x}" ]]; then export NUM_SUFFIX_SPECIALS_EXPLICIT=1; else export NUM_SUFFIX_SPECIALS_EXPLICIT=0; fi
if [[ -n "${FUSION_MODE+x}" ]]; then export FUSION_MODE_EXPLICIT=1; else export FUSION_MODE_EXPLICIT=0; fi
if [[ -n "${ATTENTION_GATE_MODE+x}" ]]; then export ATTENTION_GATE_MODE_EXPLICIT=1; else export ATTENTION_GATE_MODE_EXPLICIT=0; fi
if [[ -z "${REPLAY_MODULE_EXPLICIT+x}" ]]; then
  if [[ -n "${REPLAY_MODULE+x}" || -n "${LAST_LAYER_MODULE+x}" ]]; then export REPLAY_MODULE_EXPLICIT=1; else export REPLAY_MODULE_EXPLICIT=0; fi
fi
if [[ -z "${REPLAY_PER_LAYERS_EXPLICIT+x}" ]]; then
  if [[ -n "${REPLAY_PER_LAYERS+x}" ]]; then export REPLAY_PER_LAYERS_EXPLICIT=1; else export REPLAY_PER_LAYERS_EXPLICIT=0; fi
fi
if [[ -n "${MAX_NEW_TOKENS+x}" ]]; then export MAX_NEW_TOKENS_EXPLICIT=1; else export MAX_NEW_TOKENS_EXPLICIT=0; fi

# Public inference selectors.
# Leave them unset to use this script's shipped defaults.
#
# INFERENCE_MODE:
# - vanilla: standard full-prefill model
# - speed: SPEED model/runtime
# INFERENCE_ENGINE:
# - hf: Hugging Face generation path
# - vllm: patched local vLLM path for OLMES or downstream eval
#
# Keep MODEL_LOCATION empty unless you want to override the selected path directly.
# Leave the default model locations on the unfused/base checkpoints so that
# NUM_SUFFIX_SPECIALS and FUSION_MODE can resolve the requested variant.
export INFERENCE_MODE="${INFERENCE_MODE:-speed}"
export INFERENCE_ENGINE="${INFERENCE_ENGINE:-hf}"
export VANILLA_MODEL_LOCATION="${VANILLA_MODEL_LOCATION:-${SPEED_MODEL_FROM_BASE_ROOT:-${SCRIPT_DIR}/IT_models}/base_sft-vanilla}"
export SPEED_MODEL_LOCATION="${SPEED_MODEL_LOCATION:-${SPEED_MODEL_FROM_BASE_ROOT:-${SCRIPT_DIR}/IT_models}/base_sft-speed-k16}"
export MODEL_LOCATION="${MODEL_LOCATION:-}"

# Usually "auto" is easiest:
# - local filesystem path => local
# - HF repo id (org/name)   => hf
export MODEL_SOURCE="${MODEL_SOURCE:-auto}"
export MODEL_NAME="${MODEL_NAME:-}"
export NUM_SUFFIX_SPECIALS="${NUM_SUFFIX_SPECIALS:-0}"
export FUSION_MODE="${FUSION_MODE:-auto}"  # auto | upper_only | inband
export ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-auto}"  # auto | off | sdpa_sigmoid

if [[ -n "${NUM_SUFFIX_SPECIALS}" ]]; then
  if [[ ! "${NUM_SUFFIX_SPECIALS}" =~ ^[0-9]+$ ]]; then
    echo "[eval_IT.sh] ERROR: NUM_SUFFIX_SPECIALS must be a non-negative integer; got '${NUM_SUFFIX_SPECIALS}'." >&2
    exit 2
  fi
fi

# Unified/public runtime knobs.
# Leave blank to use the implementation defaults / speed_info.txt fallback.
export RUNTIME_PREFILL_LAYERS="${RUNTIME_PREFILL_LAYERS:-${LOWER_LAYERS:-20}}"
export LOWER_LAYERS="${LOWER_LAYERS:-${RUNTIME_PREFILL_LAYERS:-20}}"
export PREFILL_ATTN="${PREFILL_ATTN:-${RUNTIME_PREFILL_ATTN:-causal}}"
export PREFILL_MODE="${PREFILL_MODE:-lower}"
SPEED_UPPER_TARGETS="${SPEED_UPPER_TARGETS:-bos,assistant}"
export SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${SPEED_UPPER_TARGETS}")"
export USE_CONTEXT_MODE="${USE_CONTEXT_MODE:-0}"
export NO_UPPER_ATTN="${NO_UPPER_ATTN:-0}"
export SPEED_SEE_PAST_ASSISTANT="${SPEED_SEE_PAST_ASSISTANT:-0}"
# Replay mode override for structured speed eval.
# Leave blank to follow checkpoint speed_info/config metadata.
# Options: none | cross | self
export REPLAY_MODULE="${REPLAY_MODULE:-${LAST_LAYER_MODULE:-none}}"
# Replay schedule override: -1 means last upper layer only.
# Ignored when REPLAY_MODULE=none.
# Leave blank to follow checkpoint speed_info/config metadata.
export REPLAY_PER_LAYERS="${REPLAY_PER_LAYERS:--1}"

# Prompt alignment preset.
# - auto: detect train_IT-compatible checkpoints and align eval prompts automatically
# - train_IT: force the train_IT prompt contract
# - none: do not add preset-based prompt alignment
export PROMPT_ALIGNMENT_PRESET="${PROMPT_ALIGNMENT_PRESET:-auto}"

# Prompt / tokenizer alignment knobs.
# These are the main train/eval mismatch points for train_IT.sh:
# - train tokenizer/template source: TOKENIZER_NAME / CHAT_TEMPLATE_SOURCE_MODEL
# - train system prompt: SYSTEM_PROMPT_OVERRIDE
# - train add_bos: ADD_BOS
# - train fusion specials: NUM_SUFFIX_SPECIALS / FUSION_MODE
#
# Recommended for train_IT.sh checkpoints:
# - PROMPT_ALIGNMENT_PRESET=auto
# - leave TOKENIZER_NAME empty to use the checkpoint tokenizer/template by default
# - set SYSTEM_PROMPT only if you intentionally want to override task-defined prompts
# - CHAT_TEMPLATE_MODE=hf_tokenizer
# - USE_CHAT_FORMAT defaults to each OLMES task definition
# - ADD_BOS=1
# - NUM_SUFFIX_SPECIALS=<train value> when your checkpoint naming follows the train_IT fusion suffix
# - FUSION_MODE=auto unless you want to force upper_only or inband path selection
#
# CHAT_TEMPLATE_MODE options:
# - hf_tokenizer: use tokenizer.apply_chat_template (recommended for train_IT.sh)
# - tulu | olmo | llama2 | xwin | zephyr | tulu_thinker | tulu_thinker_r1_style
# - leave empty to derive from USE_HF_TOKENIZER_TEMPLATE
export TOKENIZER_NAME="${TOKENIZER_NAME:-}"
export CHAT_TEMPLATE_SOURCE_MODEL="${CHAT_TEMPLATE_SOURCE_MODEL:-}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-${SYSTEM_PROMPT_OVERRIDE:-}}"
export SYSTEM_PROMPT_OVERRIDE="${SYSTEM_PROMPT_OVERRIDE:-${SYSTEM_PROMPT:-}}"
export USE_CHAT_FORMAT="${USE_CHAT_FORMAT:-}"
export USE_HF_TOKENIZER_TEMPLATE="${USE_HF_TOKENIZER_TEMPLATE:-1}"
export CHAT_TEMPLATE_MODE="${CHAT_TEMPLATE_MODE:-}"
export ADD_BOS="${ADD_BOS:-0}"

# Backward-compatible prefill-attention alias.
export RUNTIME_PREFILL_ATTN="${RUNTIME_PREFILL_ATTN:-${PREFILL_ATTN:-}}"

# Task selection priority:
# 1) OE_EVAL_TASKS: exact oe_eval task ids, comma-separated.
#    Example: "gsm8k::tulu,drop:chat"
# 2) TASK: logical task groups, comma- or space-separated.
#    Options:
#    - DOCQA: drop:chat, popqa::tulu
#    - MATH: gsm8k::tulu, minerva_math::tulu
#    - CODING: codex_humaneval::tulu, codex_humanevalplus::tulu
#    - SUMMARY: mmlu:cot::summarize
#    - REASONING: bbh:cot-v1::tulu
#    - KNOWLEDGE: mmlu:mc::tulu, truthfulqa::tulu
#    - INSTRUCTION: ifeval::tulu, alpaca_eval_v3::tulu
#    - ALL / TULU_3_DEV / TULU_3_UNSEEN
#    Example: TASK="DOCQA,MATH" or TASK="DOCQA MATH"
# 3) OE_EVAL_TASK_SUITE: fallback suite name(s), space-separated.
#    Options: TULU_3_DEV, TULU_3_UNSEEN
# Note: LOCAL_INCLUDE_ALPACA_EVAL=0 removes alpaca_eval from TASK=INSTRUCTION and TULU_3_DEV.
export OE_EVAL_TASK_SUITE="${OE_EVAL_TASK_SUITE:-TULU_3_UNSEEN}"
if [[ -z "${OE_EVAL_TASKS+x}" && -z "${TASK:-}" ]]; then
  export OE_EVAL_TASKS="deepmind_math:0shot_cot::tulu3"
else
  export OE_EVAL_TASKS="${OE_EVAL_TASKS:-}"
fi
export TASK="${TASK:-}"
export LOCAL_INCLUDE_ALPACA_EVAL="${LOCAL_INCLUDE_ALPACA_EVAL:-1}"
export RESUME_FROM_OUTPUT_DIR="${RESUME_FROM_OUTPUT_DIR:-}"
export RESUME_IN_PLACE="${RESUME_IN_PLACE:-0}"
export MAX_SAMPLES="${MAX_SAMPLES:-}" 

# Optional judge credential file for AlpacaEval tasks.
export SKIML_API_KEY_FILE="${SKIML_API_KEY_FILE:-}"

# Output / execution.
export OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_EVAL_BASE_OUTPUT_ROOT:-${SCRIPT_DIR}/IT_eval_outputs}}"
export OUTPUT_DIR="${OUTPUT_DIR:-}"
export MODEL_TYPE="${MODEL_TYPE:-hf}"
export ATTN_IMPL="${ATTN_IMPL:-sdpa}"  # auto | eager | sdpa | flash_attention_2
export OE_EVAL_MAX_LENGTH="${OE_EVAL_MAX_LENGTH:-4096}"
export PROCESS_OUTPUT="${PROCESS_OUTPUT:-r1_style}"
export DRY_RUN="${DRY_RUN:-0}"

# Optional advanced overrides.
export MODEL_REVISION="${MODEL_REVISION:-main}"
export BACKBONE_MODEL_NAME="${BACKBONE_MODEL_NAME:-}"
_SPEED_MODELING_FAMILY_SOURCE="${MODEL_LOCATION:-${MODEL_NAME:-${SPEED_MODEL_LOCATION:-${VANILLA_MODEL_LOCATION:-}}}}"
export MODELING_FAMILY="${MODELING_FAMILY:-$(speed_infer_modeling_family "${_SPEED_MODELING_FAMILY_SOURCE}")}"
export SPEED_MODELING_PATH="${SPEED_MODELING_PATH:-$(speed_modeling_path_for_family "${MODELING_FAMILY}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}")}"
export TASK_ARGS_JSON="${TASK_ARGS_JSON:-}"
export OLMES_EXTRA_ARGS="${OLMES_EXTRA_ARGS:-}"

# Keep task-native assistant prefixes by default. A broad global
# TASK_ARGS_JSON assistant_prefix override changes every chat task; the past
# speed evals use only each task's own prefix settings.
export TASK_ARGS_ASSISTANT_PREFIX_POLICY="${TASK_ARGS_ASSISTANT_PREFIX_POLICY:-task_native}"
export ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE="${ALLOW_GLOBAL_ASSISTANT_PREFIX_OVERRIDE:-0}"

# Downstream fewshot layout:
# - multi_turn: each example is added as user/assistant chat turns
# - single_user: all examples are packed into one final user prompt
export FEWSHOT_FORMAT="${FEWSHOT_FORMAT:-multi_turn}"

exec bash "${SCRIPT_DIR}/internal/eval_IT_impl.sh" "$@"
