#!/usr/bin/env bash

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
unset PYTORCH_CUDA_ALLOC_CONF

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

if [[ -f "${REPO_DIR}/env.sh" ]]; then
  source "${REPO_DIR}/env.sh"
fi
if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
fi
source "${SCRIPT_DIR}/internal/speed_switches.sh"
source "${SCRIPT_DIR}/internal/cuda_preflight.sh"

set -euo pipefail

# Keep model artifacts and logs under portable SPEED release paths.
WORK_ROOT="${WORK_ROOT:-${SCRIPT_DIR}}"
export SPEED_CACHE_ROOT="${SPEED_CACHE_ROOT:-${HOME:-${SCRIPT_DIR}}/.cache/speed}"
export SPEED_HOME="${SPEED_HOME:-${SPEED_CACHE_ROOT}}"
export SPEED_ROOT="${SPEED_ROOT:-${SCRIPT_DIR}}"
export SPEED_MODEL_STORAGE_ROOT="${SPEED_MODEL_STORAGE_ROOT:-${SPEED_ROOT}}"
export SPEED_MODEL_FROM_DOWNSTREAM_ROOT="${SPEED_MODEL_FROM_DOWNSTREAM_ROOT:-${SPEED_MODEL_STORAGE_ROOT}/TaskFT_models}"
export SPEED_MODEL_FROM_BASE_ROOT="${SPEED_MODEL_FROM_BASE_ROOT:-${SPEED_MODEL_STORAGE_ROOT}/IT_models}"
export SPEED_TRAINED_MODELS_ROOT="${SPEED_TRAINED_MODELS_ROOT:-${SPEED_MODEL_STORAGE_ROOT}/Aux_models}"
if [[ "${SPEED_MODEL_FROM_DOWNSTREAM_ROOT}" == "${SPEED_ROOT}/TaskFT_models" ]]; then
  export SPEED_MODEL_FROM_DOWNSTREAM_ROOT="${SPEED_MODEL_STORAGE_ROOT}/TaskFT_models"
fi
if [[ "${SPEED_MODEL_FROM_BASE_ROOT}" == "${SPEED_ROOT}/IT_models" ]]; then
  export SPEED_MODEL_FROM_BASE_ROOT="${SPEED_MODEL_STORAGE_ROOT}/IT_models"
fi
if [[ "${SPEED_TRAINED_MODELS_ROOT}" == "${SPEED_ROOT}/Aux_models" ]]; then
  export SPEED_TRAINED_MODELS_ROOT="${SPEED_MODEL_STORAGE_ROOT}/Aux_models"
fi
export SPEED_EVAL_OUTPUT_ROOT="${SPEED_EVAL_OUTPUT_ROOT:-${SCRIPT_DIR}/eval_outputs}"
export SPEED_EVAL_MODEL_PACKAGES_ROOT="${SPEED_EVAL_MODEL_PACKAGES_ROOT:-${SPEED_MODEL_STORAGE_ROOT}/eval_packages}"
if [[ "${SPEED_EVAL_MODEL_PACKAGES_ROOT}" == "${SPEED_ROOT}/eval_packages" ]]; then
  export SPEED_EVAL_MODEL_PACKAGES_ROOT="${SPEED_MODEL_STORAGE_ROOT}/eval_packages"
fi
export SPEED_PROFILE_OUTPUT_ROOT="${SPEED_PROFILE_OUTPUT_ROOT:-${SCRIPT_DIR}/profile_outputs}"
export SPEED_DATASET_LOCAL_CACHE_ROOT="${SPEED_DATASET_LOCAL_CACHE_ROOT:-${SPEED_CACHE_ROOT}/local_dataset_cache}"
TRANSFORMERS_CACHE_PREVIOUS="${TRANSFORMERS_CACHE:-}"
export HF_HOME="${HF_HOME:-${SPEED_CACHE_ROOT}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${TRANSFORMERS_CACHE_PREVIOUS:-${HF_HOME}/hub}}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HUB_CACHE}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-${HF_HOME}/assets}"
export HF_XET_CACHE="${HF_XET_CACHE:-${HF_HOME}/xet}"
unset TRANSFORMERS_CACHE TRANSFORMERS_CACHE_PREVIOUS

normalize_bool() {
  case "${1:-}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON|y|Y)
      printf '1\n'
      ;;
    *)
      printf '0\n'
      ;;
  esac
}

is_true() {
  [[ "$(normalize_bool "${1:-0}")" == "1" ]]
}

sanitize_tag() {
  local raw="${1:-}"
  local out=""
  local ch=""
  local i=0
  for ((i=0; i<${#raw}; i++)); do
    ch="${raw:i:1}"
    if [[ "${ch}" =~ [[:alnum:]._-] ]]; then
      out+="${ch}"
    else
      out+="-"
    fi
  done
  out="${out#-}"
  out="${out%-}"
  printf '%s\n' "${out:-run}"
}

set_if_empty() {
  local var_name="$1"
  local value="$2"
  local current="${!var_name:-}"
  if [[ -z "${current}" ]]; then
    printf -v "${var_name}" '%s' "${value}"
  fi
}

normalize_mode() {
  local mode_norm
  mode_norm="$(echo "${1:-auto}" | tr '[:upper:]' '[:lower:]')"
  case "${mode_norm}" in
    ""|auto)
      printf 'auto\n'
      ;;
    vanilla|baseline)
      printf 'vanilla\n'
      ;;
    speed)
      printf 'speed\n'
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: unsupported MODE='${1}'. Use auto | vanilla | speed." >&2
      exit 2
      ;;
  esac
}

normalize_target_policy() {
  local policy_norm
  policy_norm="$(echo "${1:-correct_only}" | tr '[:upper:]' '[:lower:]')"
  case "${policy_norm}" in
    correct_all)
      printf 'correct_only\n'
      ;;
    correct_first|correct_unique|correct_only|all_unique|all)
      printf '%s\n' "${policy_norm}"
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: unsupported TARGET_POLICY='${1}'." >&2
      exit 2
      ;;
  esac
}

normalize_dataset_task() {
  local task_norm
  task_norm="$(echo "${1:-qa_doc}" | tr '[:upper:]' '[:lower:]')"
  case "${task_norm}" in
    ""|docqa|doc_qa|doc-qa|qa_doc)
      printf 'qa_doc\n'
      ;;
    math)
      printf 'math\n'
      ;;
    summary|summarize|summarization)
      printf 'summary\n'
      ;;
    code|coding)
      printf 'code\n'
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: unsupported DATASET_TASK='${1}'. Use qa_doc | math | summarize/summary | coding/code." >&2
      exit 2
      ;;
  esac
}

dataset_name_from_task() {
  case "${1:-qa_doc}" in
    qa_doc)
      printf 'docqa\n'
      ;;
    math)
      printf 'nemotron_math_v2\n'
      ;;
    summary)
      printf 'cnn_dailymail\n'
      ;;
    code)
      printf 'opencodeinstruct\n'
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: cannot derive dataset name from DATASET_TASK='${1}'." >&2
      exit 2
      ;;
  esac
}

normalize_layer_list() {
  local raw="${1:-}"
  raw="${raw//,/ }"
  printf '%s\n' "${raw}"
}

normalize_replay_module() {
  local module_norm
  module_norm="$(echo "${1:-none}" | tr '[:upper:]' '[:lower:]')"
  case "${module_norm}" in
    ""|none|off|disabled)
      printf '%s\n' "none"
      ;;
    cross|cross-attention|cross_attention|crossattn|cross_attn)
      printf '%s\n' "cross"
      ;;
    self|self-attention|self_attention|selfattn|self_attn)
      printf '%s\n' "self"
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: Unsupported REPLAY_MODULE='${1}'. Use none, cross, or self." >&2
      exit 2
      ;;
  esac
}

normalize_replay_per_layers() {
  local replay_norm="${1:--1}"
  if [[ "${replay_norm}" == "-1" ]]; then
    printf '%s\n' "-1"
    return
  fi
  if [[ "${replay_norm}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' "${replay_norm}"
    return
  fi
  echo "[train_TaskFT.sh] ERROR: Unsupported REPLAY_PER_LAYERS='${1}'. Use -1 or a positive integer." >&2
  exit 2
}

replay_module_run_suffix() {
  if [[ "${MODE_RESOLVED:-}" != "speed" ]]; then
    return
  fi
  local module_norm
  local replay_per_layers_norm
  module_norm="$(normalize_replay_module "${REPLAY_MODULE}")"
  replay_per_layers_norm="$(normalize_replay_per_layers "${REPLAY_PER_LAYERS}")"
  if [[ "${module_norm}" == "none" ]]; then
    return
  fi
  if [[ "${replay_per_layers_norm}" == "-1" ]]; then
    case "${module_norm}" in
      cross)
        printf '%s' "-lastcross"
        ;;
      self)
        printf '%s' "-lastself"
        ;;
    esac
    return
  fi
  printf '%s' "-replay${module_norm}p${replay_per_layers_norm}"
}

detect_available_cpus() {
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" && "${SLURM_CPUS_PER_TASK}" =~ ^[0-9]+$ && "${SLURM_CPUS_PER_TASK}" -gt 0 ]]; then
    printf '%s\n' "${SLURM_CPUS_PER_TASK}"
    return
  fi
  if [[ -n "${PREPROCESSING_CPU_COUNT:-}" && "${PREPROCESSING_CPU_COUNT}" =~ ^[0-9]+$ && "${PREPROCESSING_CPU_COUNT}" -gt 0 ]]; then
    printf '%s\n' "${PREPROCESSING_CPU_COUNT}"
    return
  fi
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  getconf _NPROCESSORS_ONLN 2>/dev/null || printf '1\n'
}

normalize_checkpointing_steps() {
  local raw="${1:-}"
  local norm
  norm="$(echo "${raw}" | tr '[:upper:]' '[:lower:]')"
  case "${norm}" in
    ""|none|off|false|0|no)
      printf '\n'
      ;;
    epoch)
      printf 'epoch\n'
      ;;
    *)
      if [[ "${raw}" =~ ^[0-9]+$ ]] && (( raw > 0 )); then
        printf '%s\n' "${raw}"
      else
        echo "[train_TaskFT.sh] ERROR: CHECKPOINTING_STEPS must be a positive integer, 'epoch', or one of none/off/0." >&2
        exit 2
      fi
      ;;
  esac
}

ensure_writable_dir_var() {
  local var_name="$1"
  local fallback="$2"
  local current="${!var_name:-}"
  local probe=""

  if [[ -z "${current}" ]]; then
    current="${fallback}"
  fi

  if mkdir -p "${current}" 2>/dev/null; then
    probe="${current}/.write_test_${SLURM_JOB_ID:-$$}"
    if : > "${probe}" 2>/dev/null; then
      rm -f "${probe}" 2>/dev/null || true
      printf -v "${var_name}" '%s' "${current}"
      export "${var_name}"
      return 0
    fi
    rm -f "${probe}" 2>/dev/null || true
  fi

  mkdir -p "${fallback}"
  printf -v "${var_name}" '%s' "${fallback}"
  export "${var_name}"
}

mkdir -p "${SPEED_SLURM_OUTPUT_ROOT}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  RUN_ID_LOCAL="${RUN_ID_LOCAL:-$(date +%Y%m%d_%H%M%S)_$$}"
  OUT_LOG="${OUT_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/train_TaskFT_${RUN_ID_LOCAL}.out}"
  ERR_LOG="${ERR_LOG:-${SPEED_SLURM_OUTPUT_ROOT}/train_TaskFT_${RUN_ID_LOCAL}.err}"
  exec > >(tee -a "${OUT_LOG}") 2> >(tee -a "${ERR_LOG}" >&2)
  echo "[train_TaskFT.sh] Logging stdout to ${OUT_LOG}"
  echo "[train_TaskFT.sh] Logging stderr to ${ERR_LOG}" >&2
fi

DEFAULT_CONDA_ENV="${DEFAULT_CONDA_ENV:-${SPEED_CONDA_ENV:-speed}}"
PYTHON_BIN="${OPENINSTRUCT_PYTHON_BIN:-${PYTHON_BIN:-}}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "[train_TaskFT.sh] ERROR: python not found." >&2
    exit 2
  fi
fi

ACCELERATE_BIN="${ACCELERATE_BIN:-}"
if [[ -z "${ACCELERATE_BIN}" ]]; then
  if command -v accelerate >/dev/null 2>&1; then
    ACCELERATE_BIN="$(command -v accelerate)"
  elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/accelerate" ]]; then
    ACCELERATE_BIN="${CONDA_PREFIX}/bin/accelerate"
  fi
fi

LAUNCH_BACKEND="${LAUNCH_BACKEND:-local}"
NUM_MACHINES="${NUM_MACHINES:-1}"
if [[ "${LAUNCH_BACKEND}" != "local" ]]; then
  echo "[train_TaskFT.sh] ERROR: release scripts support LAUNCH_BACKEND=local only." >&2
  exit 2
fi

if [[ -z "${ACCELERATE_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "[train_TaskFT.sh] ERROR: accelerate binary not found: ${ACCELERATE_BIN:-<unset>}" >&2
  exit 2
fi
ACCELERATE_CMD="${ACCELERATE_BIN:-accelerate}"

LOCAL_TMPDIR="${LOCAL_TMPDIR:-/tmp/${USER}/speed/${SLURM_JOB_ID:-$$}}"
mkdir -p "${LOCAL_TMPDIR}"
export TMPDIR="${LOCAL_TMPDIR}"
export TMP="${LOCAL_TMPDIR}"
export TEMP="${LOCAL_TMPDIR}"
echo "[train_TaskFT.sh] Using node-local temp dir: ${LOCAL_TMPDIR}"

ensure_writable_dir_var TRITON_CACHE_DIR "${LOCAL_TMPDIR}/triton"
ensure_writable_dir_var CUDA_CACHE_PATH "${LOCAL_TMPDIR}/cuda"
ensure_writable_dir_var NUMBA_CACHE_DIR "${LOCAL_TMPDIR}/numba"
ensure_writable_dir_var TORCH_EXTENSIONS_DIR "${LOCAL_TMPDIR}/torch_extensions"

export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/vllm:${SPEED_PACKAGE_ROOT}:${OPEN_INSTRUCT_DIR}:${SCRIPT_DIR}:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if declare -F ensure_python_runtime_libs >/dev/null 2>&1; then
  ensure_python_runtime_libs "${PYTHON_BIN}"
fi

if [[ ! -d "${OPEN_INSTRUCT_DIR}" ]]; then
  echo "[train_TaskFT.sh] ERROR: open-instruct dir not found: ${OPEN_INSTRUCT_DIR}" >&2
  exit 2
fi
if [[ ! -f "${OPEN_INSTRUCT_DIR}/open_instruct/finetune.py" ]]; then
  echo "[train_TaskFT.sh] ERROR: finetune entrypoint not found: ${OPEN_INSTRUCT_DIR}/open_instruct/finetune.py" >&2
  exit 2
fi

COMMON_RUNTIME_DEPS="accelerate,datasets,ray,transformers"
COMMON_DEEPSPEED_DEPS="deepspeed"
COMMON_LORA_DEPS="peft"

resolve_checkpoint_metadata() {
  CKPT_METADATA_SOURCE="none"
  CKPT_SPEED_METADATA_PRESENT="0"
  CKPT_SPEED_ENABLED=""
  CKPT_SPEED_FUSION_MODE=""
  CKPT_SPEED_ATTENTION_GATE_MODE=""
  CKPT_SPEED_LOWER_LAYERS=""
  CKPT_SPEED_PREFILL_MODE=""
  CKPT_SPEED_PREFILL_ATTN=""
  CKPT_SPEED_UPPER_TARGETS=""
  CKPT_SPEED_NO_UPPER_ATTN=""
  CKPT_SPEED_REPLAY_MODULE=""
  CKPT_SPEED_REPLAY_PER_LAYERS=""
  CKPT_SPEED_NUM_SUFFIX_SPECIALS=""
  CKPT_HAS_CHAT_TEMPLATE_JINJA="0"

  local line key value
  local meta_lines=()
  mapfile -t meta_lines < <("${PYTHON_BIN}" - "${MODEL_PATH}" "${MODEL_REVISION}" <<'PY'
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
revision = sys.argv[2]

info = {}
cfg = {}
sources = []

def _read_text_file(filename: str) -> str | None:
    if base.is_dir():
        path = base / filename
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return None
    try:
        from transformers.utils.hub import cached_file
    except Exception:
        try:
            from transformers.utils import cached_file
        except Exception:
            return None
    try:
        resolved = cached_file(str(base), filename, revision=revision)
    except Exception:
        return None
    if not resolved:
        return None
    try:
        return Path(resolved).read_text(encoding="utf-8")
    except Exception:
        return None

info_text = _read_text_file("speed_info.txt")
if info_text:
    try:
        for raw_line in info_text.splitlines():
            if "=" not in raw_line:
                continue
            key, value = raw_line.split("=", 1)
            info[key.strip()] = value.strip()
        if info:
            sources.append("speed_info.txt")
    except Exception:
        pass

cfg_text = _read_text_file("config.json")
if cfg_text:
    try:
        cfg = json.loads(cfg_text)
        if isinstance(cfg, dict) and cfg:
            sources.append("config.json")
    except Exception:
        cfg = {}

tmpl_text = _read_text_file("chat_template.jinja")

def pick(*names):
    for source in (info, cfg):
        for name in names:
            value = source.get(name)
            if value is not None and str(value) != "":
                return value
    return None

def to_bool(value):
    text = str(value).strip().lower()
    return "1" if text in {"1", "true", "yes", "on", "y"} else "0"

values = {
    "speed_enabled": pick("speed_enabled", "speed_enabled"),
    "fusion_mode": pick("fusion_mode", "speed_fusion_mode"),
    "attention_gate_mode": pick("attention_gate_mode", "speed_attention_gate_mode"),
    "lower_layers": pick("lower_k", "speed_lower_layers"),
    "prefill_mode": pick("prefill_mode", "speed_prefill_mode"),
    "prefill_attn": pick("prefill_attn", "speed_prefill_attn"),
    "no_upper_attn": pick("no_upper_attn", "speed_no_upper_attn"),
    "replay_module": pick("replay_module", "speed_replay_module", "last_layer_module", "speed_last_layer_module"),
    "replay_per_layers": pick("replay_per_layers", "speed_replay_per_layers"),
    "num_suffix_specials": pick("num_suffix_specials", "speed_num_suffix_specials"),
}

present = any(value is not None for value in values.values())
print(f"metadata_present={1 if present else 0}")
print(f"metadata_sources={','.join(sources) if sources else 'none'}")
print(f"has_chat_template_jinja={1 if tmpl_text else 0}")
for key, value in values.items():
    if value is None:
        continue
    if key in {"speed_enabled", "no_upper_attn"}:
        print(f"{key}={to_bool(value)}")
    else:
        print(f"{key}={value}")
PY
  )

  for line in "${meta_lines[@]}"; do
    key="${line%%=*}"
    value="${line#*=}"
    case "${key}" in
      metadata_present) CKPT_SPEED_METADATA_PRESENT="${value}" ;;
      metadata_sources) CKPT_METADATA_SOURCE="${value}" ;;
      has_chat_template_jinja) CKPT_HAS_CHAT_TEMPLATE_JINJA="${value}" ;;
      speed_enabled) CKPT_SPEED_ENABLED="${value}" ;;
      fusion_mode) CKPT_SPEED_FUSION_MODE="${value}" ;;
      attention_gate_mode) CKPT_SPEED_ATTENTION_GATE_MODE="${value}" ;;
      lower_layers) CKPT_SPEED_LOWER_LAYERS="${value}" ;;
      prefill_mode) CKPT_SPEED_PREFILL_MODE="${value}" ;;
      prefill_attn) CKPT_SPEED_PREFILL_ATTN="${value}" ;;
      speed_upper_targets) CKPT_SPEED_UPPER_TARGETS="${value}" ;;
      no_upper_attn) CKPT_SPEED_NO_UPPER_ATTN="${value}" ;;
      replay_module) CKPT_SPEED_REPLAY_MODULE="${value}" ;;
      replay_per_layers) CKPT_SPEED_REPLAY_PER_LAYERS="${value}" ;;
      num_suffix_specials) CKPT_SPEED_NUM_SUFFIX_SPECIALS="${value}" ;;
    esac
  done
}

materialize_tokenizer_overlay_if_needed() {
  local source_path="${1:-}"
  local overlay_label="${2:-tokenizer}"
  if [[ -z "${source_path}" || ! -d "${source_path}" ]]; then
    printf '%s\n' "${source_path}"
    return 0
  fi

  local overlay_base="${LOCAL_TMPDIR}/tokenizer_overlays/$(sanitize_tag "${overlay_label}")"
  local meta_lines=()
  mapfile -t meta_lines < <("${PYTHON_BIN}" - "${source_path}" "${overlay_base}" <<'PY'
import json
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
tmpl = src / "chat_template.jinja"
cfg = src / "tokenizer_config.json"

if not tmpl.is_file():
    print(f"resolved_path={src}")
    print("overlay_created=0")
    raise SystemExit(0)

cfg_payload = {}
if cfg.is_file():
    try:
        cfg_payload = json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        cfg_payload = {}

if str(cfg_payload.get("chat_template") or "").strip():
    print(f"resolved_path={src}")
    print("overlay_created=0")
    raise SystemExit(0)

dst.mkdir(parents=True, exist_ok=True)
for child in list(dst.iterdir()):
    if child.is_symlink() or child.is_file():
        child.unlink()
    elif child.is_dir():
        shutil.rmtree(child)

allowed_suffixes = {".json", ".txt", ".model", ".jinja", ".tiktoken"}
for item in src.iterdir():
    if not item.is_file():
        continue
    if item.suffix not in allowed_suffixes and not item.name.startswith("tokenizer"):
        continue
    try:
        if item.stat().st_size > 64 * 1024 * 1024:
            continue
    except OSError:
        continue
    target = dst / item.name
    try:
        target.symlink_to(item)
    except Exception:
        shutil.copy2(item, target)

cfg_payload["chat_template"] = tmpl.read_text(encoding="utf-8")
(dst / "tokenizer_config.json").write_text(
    json.dumps(cfg_payload, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
(dst / "chat_template.jinja").write_text(tmpl.read_text(encoding="utf-8"), encoding="utf-8")

print(f"resolved_path={dst}")
print("overlay_created=1")
PY
  )

  local resolved_path="${source_path}"
  local overlay_created="0"
  local line key value
  for line in "${meta_lines[@]}"; do
    key="${line%%=*}"
    value="${line#*=}"
    case "${key}" in
      resolved_path) resolved_path="${value}" ;;
      overlay_created) overlay_created="${value}" ;;
    esac
  done

  if [[ "${overlay_created}" == "1" ]]; then
    echo "[train_TaskFT.sh] Materialized tokenizer chat-template overlay: ${resolved_path}" >&2
  fi
  printf '%s\n' "${resolved_path}"
}

validate_tokenizer_contract() {
  if [[ "$(normalize_bool "${VALIDATE_TOKENIZER:-1}")" != "1" ]]; then
    return 0
  fi

  local template_ref="${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH:-${RESOLVED_TOKENIZER_NAME_OR_PATH}}"
  "${PYTHON_BIN}" - "${template_ref}" "${TOKENIZER_REVISION}" "${CHAT_TEMPLATE_NAME}" "${ACTIVE_NUM_SUFFIX_SPECIALS}" <<'PY'
import sys
from transformers import AutoTokenizer

template_ref = sys.argv[1]
tokenizer_revision = sys.argv[2] or None
chat_template_name = sys.argv[3]
expected_suffix_count = int(sys.argv[4])

tokenizer = AutoTokenizer.from_pretrained(template_ref, revision=tokenizer_revision)
chat_template = getattr(tokenizer, "chat_template", None)
chat_template_present = bool(chat_template)
print(f"[train_TaskFT.sh] tokenizer_check_ref={template_ref}")
print(f"[train_TaskFT.sh] tokenizer_chat_template={'present' if chat_template_present else 'missing'}")

if not chat_template_name and not chat_template_present:
    raise SystemExit(
        "[train_TaskFT.sh] ERROR: tokenizer does not define a chat template. "
        "Point TOKENIZER_NAME_OR_PATH / CHAT_TEMPLATE_SOURCE_NAME_OR_PATH at a tokenizer with chat_template "
        "or set CHAT_TEMPLATE_NAME explicitly."
    )

if expected_suffix_count > 0:
    vocab = tokenizer.get_vocab()
    expected_tokens = [f'<|FUSION{i}|>' for i in range(1, expected_suffix_count + 1)]
    observed_tokens = [tok for tok in expected_tokens if tok in vocab]
    observed_ids = [tokenizer.convert_tokens_to_ids(tok) for tok in observed_tokens]
    print(f"[train_TaskFT.sh] tokenizer_fusion_tokens={observed_tokens}")
    print(f"[train_TaskFT.sh] tokenizer_fusion_token_ids={observed_ids}")
    if len(observed_tokens) != expected_suffix_count:
        raise SystemExit(
            "[train_TaskFT.sh] ERROR: tokenizer does not expose the expected fusion tokens. "
            f"Expected {expected_suffix_count}, found {len(observed_tokens)}."
        )
PY
}

wandb_enabled() {
  [[ "${WITH_TRACKING_ENABLED}" == "1" ]]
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
    echo "[train_TaskFT.sh] ERROR: wandb package is not installed in ${PYTHON_BIN}." >&2
    echo "[train_TaskFT.sh] Install it in the training env or set WITH_TRACKING=0." >&2
    exit 2
  fi

  export WANDB_MODE
  export WANDB_DISABLED=false
  export WANDB_PROJECT="${WANDB_PROJECT_NAME}"
  if [[ -n "${WANDB_ENTITY}" ]]; then
    export WANDB_ENTITY
  fi

  if ! wandb_online_mode; then
    echo "[train_TaskFT.sh] WANDB_MODE=${WANDB_MODE}; W&B online upload is disabled by config."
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

  if [[ -z "${WANDB_API_KEY:-}" && -n "${WANDB_API_KEY_FILE}" ]]; then
    if [[ ! -r "${WANDB_API_KEY_FILE}" ]]; then
      echo "[train_TaskFT.sh] ERROR: WANDB_API_KEY_FILE is not readable: ${WANDB_API_KEY_FILE}" >&2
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
    echo "[train_TaskFT.sh] ERROR: W&B authentication not found." >&2
    echo "[train_TaskFT.sh] Set WANDB_API_KEY or WANDB_API_KEY_FILE, or run 'wandb login' in ${DEFAULT_CONDA_ENV}." >&2
    exit 2
  fi
}

# -------------------------------
# Common Options
# -------------------------------
if [[ -n "${REPLAY_MODULE+x}" || -n "${LAST_LAYER_MODULE+x}" ]]; then
  REPLAY_MODULE_EXPLICIT=1
else
  REPLAY_MODULE_EXPLICIT=0
fi
if [[ -n "${REPLAY_PER_LAYERS+x}" ]]; then
  REPLAY_PER_LAYERS_EXPLICIT=1
else
  REPLAY_PER_LAYERS_EXPLICIT=0
fi

DEFAULT_MODEL_PATH="${DEFAULT_MODEL_PATH:-jeongseokoh/llama3.1_8b_sft-vanilla}"
MODEL_PATH="${MODEL_PATH:-${BASE_MODEL_PATH:-${MODEL_NAME:-${DEFAULT_MODEL_PATH}}}}"
MODEL_REVISION="${MODEL_REVISION:-main}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-${TOKENIZER_PATH:-${TOKENIZER_NAME:-${MODEL_PATH}}}}"
TOKENIZER_REVISION="${TOKENIZER_REVISION:-${MODEL_REVISION}}"
CHAT_TEMPLATE_NAME="${CHAT_TEMPLATE_NAME:-${CHAT_TEMPLATE:-}}"
CHAT_TEMPLATE_SOURCE_NAME_OR_PATH="${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH:-${CHAT_TEMPLATE_SOURCE_MODEL:-}}"
CHAT_TEMPLATE_SOURCE_REVISION="${CHAT_TEMPLATE_SOURCE_REVISION:-${TOKENIZER_REVISION}}"
USE_SLOW_TOKENIZER="${USE_SLOW_TOKENIZER:-0}"
VALIDATE_TOKENIZER="${VALIDATE_TOKENIZER:-1}"

INHERIT_SPEED_CONFIG="${INHERIT_SPEED_CONFIG:-1}"
MODE="${MODE:-speed}" # auto | vanilla | speed
LOWER_LAYERS_LIST="${LOWER_LAYERS_LIST:-}"
FREEZE_LOWER="${FREEZE_LOWER:-${TRAIN_UPPER_ONLY:-0}}"
FREEZE_UPPER="${FREEZE_UPPER:-${NO_UPPER_LAYERS:-0}}"

USE_LORA="${USE_LORA:-1}"
LORA_RANK="${LORA_RANK:-${LORA_R:-32}}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_MODULES_TO_SAVE="${LORA_MODULES_TO_SAVE:-}"

DATASET_KIND="${DATASET_KIND:-auto}"
DATASET_TASK="${DATASET_TASK:-docqa}"  # docqa | math | summary | code
DATASET_FILE="${DATASET_FILE:-${TEACHER_CACHE_FILE:-${REPO_DIR}/data/teacher_cache_overall.jsonl}}"
TARGET_POLICY="${TARGET_POLICY:-correct_only}"
MAX_RESPONSES_PER_QUESTION="${MAX_RESPONSES_PER_QUESTION:-1}"
DOCUMENT_POLICY="${DOCUMENT_POLICY:-all}"
MAX_QUESTIONS="${MAX_QUESTIONS:-60000}" # docqa 외는 60000 샘플로 돌려주세요!
PREPARED_DATA_FILE="${PREPARED_DATA_FILE:-}"
FORCE_REBUILD_DATA="${FORCE_REBUILD_DATA:-0}"

NEMOTRON_MATH_DATASET="${NEMOTRON_MATH_DATASET:-nvidia/Nemotron-Math-v2}"
NEMOTRON_MATH_CONFIG="${NEMOTRON_MATH_CONFIG:-default}"
NEMOTRON_MATH_SPLITS="${NEMOTRON_MATH_SPLITS:-high_part00 high_part01 high_part02}"
CNNDM_TRAIN_DATASET="${CNNDM_TRAIN_DATASET:-abisee/cnn_dailymail}"
CNNDM_TRAIN_CONFIG="${CNNDM_TRAIN_CONFIG:-3.0.0}"
CNNDM_TRAIN_SPLIT="${CNNDM_TRAIN_SPLIT:-train}"
OPENCODE_TRAIN_DATASET="${OPENCODE_TRAIN_DATASET:-nvidia/OpenCodeInstruct}"
OPENCODE_TRAIN_CONFIG="${OPENCODE_TRAIN_CONFIG:-}"
OPENCODE_TRAIN_SPLIT="${OPENCODE_TRAIN_SPLIT:-train}"
OPENCODE_MIN_TEST_SCORE="${OPENCODE_MIN_TEST_SCORE:-1.0}"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-4096}"
LEARNING_RATE="${LEARNING_RATE:-${LR:-5e-6}}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-linear}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-${EPOCHS:-1}}"
SEED="${SEED:-123}"

REQUESTED_GPUS_PER_NODE="${REQUESTED_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-1}}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-8}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-${REQUESTED_GPUS_PER_NODE}}}"
TARGET_EFFECTIVE_BATCH_SIZE="${TARGET_EFFECTIVE_BATCH_SIZE:-16}"
GROUP_RESPONSES_BY_QUESTION="${GROUP_RESPONSES_BY_QUESTION:-1}"
USE_DEEPSPEED="${USE_DEEPSPEED:-0}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
AVAILABLE_CPU_COUNT="$(detect_available_cpus)"
DEFAULT_PREPROCESSING_NUM_WORKERS="${AVAILABLE_CPU_COUNT}"
if (( DEFAULT_PREPROCESSING_NUM_WORKERS > 8 )); then
  DEFAULT_PREPROCESSING_NUM_WORKERS=8
fi
if (( DEFAULT_PREPROCESSING_NUM_WORKERS < 1 )); then
  DEFAULT_PREPROCESSING_NUM_WORKERS=1
fi
PREPROCESSING_NUM_WORKERS="${PREPROCESSING_NUM_WORKERS:-${DEFAULT_PREPROCESSING_NUM_WORKERS}}"

MIXED_PRECISION="${MIXED_PRECISION:-${DTYPE:-bf16}}"
USE_FLASH_ATTN="${USE_FLASH_ATTN:-1}"
if is_true "${USE_FLASH_ATTN}" && declare -F ensure_flash_attn_prebuilt >/dev/null 2>&1; then
  ensure_flash_attn_prebuilt "${PYTHON_BIN}"
fi
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"
SYNC_EACH_BATCH="${SYNC_EACH_BATCH:-1}"
MASTER_PORT="${MASTER_PORT:-0}"
if [[ ! "${MASTER_PORT}" =~ ^[0-9]+$ ]] || (( MASTER_PORT <= 0 )); then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))
  else
    MASTER_PORT=29500
  fi
fi

DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${SPEED_MODEL_STORAGE_ROOT}/TaskFT_models}"
DATASET_LOCAL_CACHE_DIR="${DATASET_LOCAL_CACHE_DIR:-${SPEED_DATASET_LOCAL_CACHE_ROOT}}"
RUN_PREFIX="${RUN_PREFIX:-}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
OBSERVATION_RUN="${OBSERVATION_RUN:-0}"
OBSERVATION_TAG="${OBSERVATION_TAG:-observation}"
OBSERVATION_ID="${OBSERVATION_ID:-}"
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
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_API_KEY_FILE="${WANDB_API_KEY_FILE:-}"
SYSTEM_PROMPT_OVERRIDE="${SYSTEM_PROMPT_OVERRIDE:-You are a helpful assistant.}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_FINETUNE_ARGS="${EXTRA_FINETUNE_ARGS:-}"

########## Vanilla-only Options ##########
VANILLA_PREFILL_ATTN="${VANILLA_PREFILL_ATTN:-${PREFILL_ATTN:-}}"  # causal | full
VANILLA_NUM_SUFFIX_SPECIALS="${VANILLA_NUM_SUFFIX_SPECIALS:-${NUM_SUFFIX_SPECIALS:-}}"  # 가능한 옵션: 0 | 양의 정수
VANILLA_USE_SINGLE_ONLY="${VANILLA_USE_SINGLE_ONLY:-${USE_SINGLE_ONLY:-1}}"  # 가능한 옵션: 0 | 1
VANILLA_NO_UPPER_ATTN="${VANILLA_NO_UPPER_ATTN:-${NO_UPPER_ATTN:-0}}"  # 가능한 옵션: 0 | 1

########## speed-only Options ##########
# 비워두면 backbone checkpoint metadata/config.json을 상속합니다.
LOWER_LAYERS="${LOWER_LAYERS:-${TRAIN_UPPER_ONLY_LAYERS:-${RUNTIME_PREFILL_LAYERS:-20}}}"  # 가능한 옵션: 0 이상의 정수
FUSION_MODE="${FUSION_MODE:-inband}"  # 가능한 옵션: upper_only | inband
ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-off}"  # 가능한 옵션: off | sdpa_sigmoid
SPEED_PREFILL_MODE="${SPEED_PREFILL_MODE:-${PREFILL_MODE:-lower}}"  # 가능한 옵션: lower (periodic은 현재 train_TaskFT 미지원)
SPEED_PREFILL_ATTN="${SPEED_PREFILL_ATTN:-${PREFILL_ATTN:-causal}}"  # 가능한 옵션: causal | full
SPEED_UPPER_TARGETS="${SPEED_UPPER_TARGETS:-bos,assistant}"
SPEED_UPPER_TARGETS="$(speed_normalize_upper_targets "${SPEED_UPPER_TARGETS}")"
USE_CONTEXT_MODE="${USE_CONTEXT_MODE:-0}"
SPEED_NUM_SUFFIX_SPECIALS="${SPEED_NUM_SUFFIX_SPECIALS:-${NUM_SUFFIX_SPECIALS:-0}}"  # 가능한 옵션: 0 | 양의 정수
SPEED_USE_SINGLE_ONLY="${SPEED_USE_SINGLE_ONLY:-${USE_SINGLE_ONLY:-1}}"  # 가능한 옵션: 0 | 1
SPEED_NO_UPPER_ATTN="${SPEED_NO_UPPER_ATTN:-${NO_UPPER_ATTN:-0}}"  # 가능한 옵션: 0 | 1
REPLAY_MODULE="${REPLAY_MODULE:-${LAST_LAYER_MODULE:-none}}"  # 가능한 옵션: none | cross | self
REPLAY_PER_LAYERS="${REPLAY_PER_LAYERS:--1}"  # 가능한 옵션: -1 | 1 | 2 | ...
SPEED_LOSS_SCOPE="${SPEED_LOSS_SCOPE:-last_turn}"  # 가능한 옵션: last_turn | all_assistant
MODELING_FAMILY="${MODELING_FAMILY:-$(speed_infer_modeling_family "${MODEL_PATH}")}"
SPEED_MODELING_PATH="${SPEED_MODELING_PATH:-$(speed_modeling_path_for_family "${MODELING_FAMILY}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}")}"

if [[ -d "${MODEL_PATH}" ]]; then
  MODEL_PATH="$(cd "${MODEL_PATH}" && pwd)"
fi
if [[ -d "${TOKENIZER_NAME_OR_PATH}" ]]; then
  TOKENIZER_NAME_OR_PATH="$(cd "${TOKENIZER_NAME_OR_PATH}" && pwd)"
fi
if [[ -n "${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" && -d "${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" ]]; then
  CHAT_TEMPLATE_SOURCE_NAME_OR_PATH="$(cd "${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" && pwd)"
fi
if [[ -f "${DATASET_FILE}" ]]; then
  DATASET_FILE="$(cd "$(dirname "${DATASET_FILE}")" && pwd)/$(basename "${DATASET_FILE}")"
fi

resolve_checkpoint_metadata

INHERIT_SPEED_CONFIG_ENABLED="$(normalize_bool "${INHERIT_SPEED_CONFIG}")"
if [[ "${INHERIT_SPEED_CONFIG_ENABLED}" == "1" && "${CKPT_SPEED_METADATA_PRESENT}" == "1" ]]; then
  set_if_empty LOWER_LAYERS "${CKPT_SPEED_LOWER_LAYERS:-}"
  if [[ -z "${FUSION_MODE}" ]]; then
    FUSION_MODE="${CKPT_SPEED_FUSION_MODE:-}"
  fi
  if [[ -z "${ATTENTION_GATE_MODE}" ]]; then
    ATTENTION_GATE_MODE="${CKPT_SPEED_ATTENTION_GATE_MODE:-}"
  fi
  if [[ -z "${VANILLA_PREFILL_ATTN}" ]]; then
    VANILLA_PREFILL_ATTN="${CKPT_SPEED_PREFILL_ATTN:-causal}"
  fi
  if [[ -z "${VANILLA_NUM_SUFFIX_SPECIALS}" ]]; then
    VANILLA_NUM_SUFFIX_SPECIALS="${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-0}"
  fi
  if [[ -z "${SPEED_PREFILL_MODE}" ]]; then
    SPEED_PREFILL_MODE="${CKPT_SPEED_PREFILL_MODE:-}"
  fi
  if [[ -z "${SPEED_PREFILL_ATTN}" ]]; then
    SPEED_PREFILL_ATTN="${CKPT_SPEED_PREFILL_ATTN:-}"
  fi
  if [[ -z "${SPEED_NO_UPPER_ATTN}" ]]; then
    SPEED_NO_UPPER_ATTN="${CKPT_SPEED_NO_UPPER_ATTN:-}"
  fi
  if [[ "${REPLAY_MODULE_EXPLICIT}" != "1" && -n "${CKPT_SPEED_REPLAY_MODULE:-}" ]]; then
    REPLAY_MODULE="${CKPT_SPEED_REPLAY_MODULE}"
  fi
  if [[ "${REPLAY_PER_LAYERS_EXPLICIT}" != "1" && -n "${CKPT_SPEED_REPLAY_PER_LAYERS:-}" ]]; then
    REPLAY_PER_LAYERS="${CKPT_SPEED_REPLAY_PER_LAYERS}"
  fi
  if [[ -z "${SPEED_NUM_SUFFIX_SPECIALS}" ]]; then
    SPEED_NUM_SUFFIX_SPECIALS="${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-}"
  fi
fi

# Post-metadata defaults for SPEED knobs come from the backbone config only.
if [[ "${INHERIT_SPEED_CONFIG_ENABLED}" == "1" ]]; then
  LOWER_LAYERS="${LOWER_LAYERS:-${CKPT_SPEED_LOWER_LAYERS:-}}"
  FUSION_MODE="${FUSION_MODE:-${CKPT_SPEED_FUSION_MODE:-}}"
  ATTENTION_GATE_MODE="${ATTENTION_GATE_MODE:-${CKPT_SPEED_ATTENTION_GATE_MODE:-}}"
  SPEED_PREFILL_MODE="${SPEED_PREFILL_MODE:-${CKPT_SPEED_PREFILL_MODE:-}}"
  SPEED_PREFILL_ATTN="${SPEED_PREFILL_ATTN:-${CKPT_SPEED_PREFILL_ATTN:-}}"
  SPEED_NO_UPPER_ATTN="${SPEED_NO_UPPER_ATTN:-${CKPT_SPEED_NO_UPPER_ATTN:-}}"
  SPEED_NUM_SUFFIX_SPECIALS="${SPEED_NUM_SUFFIX_SPECIALS:-${CKPT_SPEED_NUM_SUFFIX_SPECIALS:-}}"
  REPLAY_MODULE="${REPLAY_MODULE:-${CKPT_SPEED_REPLAY_MODULE:-}}"
  REPLAY_PER_LAYERS="${REPLAY_PER_LAYERS:-${CKPT_SPEED_REPLAY_PER_LAYERS:-}}"
fi

MODE_REQUESTED="$(normalize_mode "${MODE}")"
if [[ "${MODE_REQUESTED}" == "auto" ]]; then
  if [[ -n "${SPEED+x}" ]]; then
    if is_true "${SPEED}"; then
      MODE_RESOLVED="speed"
    else
      MODE_RESOLVED="vanilla"
    fi
  elif [[ "${CKPT_SPEED_ENABLED:-0}" == "1" ]]; then
    MODE_RESOLVED="speed"
  else
    MODE_RESOLVED="vanilla"
  fi
elif [[ "${MODE_REQUESTED}" == "speed" ]]; then
  MODE_RESOLVED="speed"
else
  MODE_RESOLVED="vanilla"
fi

if [[ "${MODE_RESOLVED}" == "speed" ]]; then
  missing_backbone_config=()
  [[ -n "${LOWER_LAYERS}" ]] || missing_backbone_config+=(LOWER_LAYERS)
  [[ -n "${FUSION_MODE}" ]] || missing_backbone_config+=(FUSION_MODE)
  [[ -n "${ATTENTION_GATE_MODE}" ]] || missing_backbone_config+=(ATTENTION_GATE_MODE)
  [[ -n "${SPEED_PREFILL_MODE}" ]] || missing_backbone_config+=(SPEED_PREFILL_MODE)
  [[ -n "${SPEED_PREFILL_ATTN}" ]] || missing_backbone_config+=(SPEED_PREFILL_ATTN)
  [[ -n "${SPEED_UPPER_TARGETS}" ]] || missing_backbone_config+=(SPEED_UPPER_TARGETS)
  [[ -n "${SPEED_NO_UPPER_ATTN}" ]] || missing_backbone_config+=(SPEED_NO_UPPER_ATTN)
  [[ -n "${SPEED_NUM_SUFFIX_SPECIALS}" ]] || missing_backbone_config+=(SPEED_NUM_SUFFIX_SPECIALS)
  [[ -n "${REPLAY_MODULE}" ]] || missing_backbone_config+=(REPLAY_MODULE)
  [[ -n "${REPLAY_PER_LAYERS}" ]] || missing_backbone_config+=(REPLAY_PER_LAYERS)
  if (( ${#missing_backbone_config[@]} > 0 )); then
    echo "[train_TaskFT.sh] ERROR: missing SPEED backbone config values: ${missing_backbone_config[*]}" >&2
    echo "[train_TaskFT.sh]        MODEL_PATH=${MODEL_PATH} | metadata_sources=${CKPT_METADATA_SOURCE:-none}" >&2
    echo "[train_TaskFT.sh]        Add these fields to the backbone config/speed_info.txt, or pass them explicitly via env vars." >&2
    exit 2
  fi
fi

LOWER_LAYERS="${LOWER_LAYERS:-0}"
LOWER_LAYERS_LIST="$(normalize_layer_list "${LOWER_LAYERS_LIST:-${LOWER_LAYERS}}")"
FREEZE_LOWER_ENABLED="$(normalize_bool "${FREEZE_LOWER}")"
FREEZE_UPPER_ENABLED="$(normalize_bool "${FREEZE_UPPER}")"
USE_LORA_ENABLED="$(normalize_bool "${USE_LORA}")"
WITH_TRACKING_ENABLED="$(normalize_bool "${WITH_TRACKING}")"
DRY_RUN_ENABLED="$(normalize_bool "${DRY_RUN}")"
OBSERVATION_RUN_ENABLED="$(normalize_bool "${OBSERVATION_RUN}")"
TARGET_POLICY_NORM="$(normalize_target_policy "${TARGET_POLICY}")"
DATASET_TASK_NORM="$(normalize_dataset_task "${DATASET_TASK}")"
DATASET_NAME_RESOLVED="$(dataset_name_from_task "${DATASET_TASK_NORM}")"

case "$(echo "${DATASET_KIND}" | tr '[:upper:]' '[:lower:]')" in
  ""|auto)
    if [[ "${DATASET_TASK_NORM}" == "qa_doc" ]]; then
      DATASET_KIND_RESOLVED="teacher_cache_docqa"
    else
      DATASET_KIND_RESOLVED="hf_downstream_task"
    fi
    ;;
  teacher_cache_docqa)
    if [[ "${DATASET_TASK_NORM}" == "qa_doc" ]]; then
      DATASET_KIND_RESOLVED="teacher_cache_docqa"
    else
      DATASET_KIND_RESOLVED="hf_downstream_task"
      echo "[train_TaskFT.sh] WARN: DATASET_TASK=${DATASET_TASK_NORM} overrides DATASET_KIND=teacher_cache_docqa -> hf_downstream_task."
    fi
    ;;
  hf_downstream_task|hf_task|hf)
    DATASET_KIND_RESOLVED="hf_downstream_task"
    ;;
  prepared_jsonl)
    DATASET_KIND_RESOLVED="prepared_jsonl"
    ;;
  *)
    echo "[train_TaskFT.sh] ERROR: unsupported DATASET_KIND='${DATASET_KIND}'." >&2
    echo "[train_TaskFT.sh] Supported: auto | teacher_cache_docqa | hf_downstream_task | prepared_jsonl" >&2
    exit 2
    ;;
esac

VANILLA_PREFILL_ATTN="${VANILLA_PREFILL_ATTN:-causal}"
VANILLA_NUM_SUFFIX_SPECIALS="${VANILLA_NUM_SUFFIX_SPECIALS:-0}"
VANILLA_NO_UPPER_ATTN="${VANILLA_NO_UPPER_ATTN:-0}"

SPEED_REPLAY_MODULE_NORM="$(normalize_replay_module "${REPLAY_MODULE}")"
SPEED_REPLAY_PER_LAYERS_NORM="$(normalize_replay_per_layers "${REPLAY_PER_LAYERS}")"

if [[ "${MODE_RESOLVED}" == "speed" ]]; then
  ACTIVE_PREFILL_MODE="${SPEED_PREFILL_MODE}"
  ACTIVE_PREFILL_ATTN="${SPEED_PREFILL_ATTN}"
  ACTIVE_NUM_SUFFIX_SPECIALS="${SPEED_NUM_SUFFIX_SPECIALS}"
  ACTIVE_NO_UPPER_ATTN_ENABLED="$(normalize_bool "${SPEED_NO_UPPER_ATTN}")"
  ACTIVE_USE_SINGLE_ONLY="$(normalize_bool "${SPEED_USE_SINGLE_ONLY}")"
else
  ACTIVE_PREFILL_MODE="prefill_lower"
  ACTIVE_PREFILL_ATTN="${VANILLA_PREFILL_ATTN}"
  ACTIVE_NUM_SUFFIX_SPECIALS="${VANILLA_NUM_SUFFIX_SPECIALS}"
  ACTIVE_NO_UPPER_ATTN_ENABLED="$(normalize_bool "${VANILLA_NO_UPPER_ATTN}")"
  ACTIVE_USE_SINGLE_ONLY="$(normalize_bool "${VANILLA_USE_SINGLE_ONLY}")"
fi
VANILLA_PLAIN_ENABLED="0"
VANILLA_FREEZE_LOWER_ENABLED="0"
if [[ "${MODE_RESOLVED}" != "speed" ]]; then
  if [[ "${FREEZE_LOWER_ENABLED}" == "1" ]]; then
    VANILLA_FREEZE_LOWER_ENABLED="1"
  else
    VANILLA_PLAIN_ENABLED="1"
  fi
fi
GROUP_RESPONSES_BY_QUESTION_ENABLED="$(normalize_bool "${GROUP_RESPONSES_BY_QUESTION}")"
use_deepspeed_norm="$(echo "${USE_DEEPSPEED:-auto}" | tr '[:upper:]' '[:lower:]')"
case "${use_deepspeed_norm}" in
  ""|auto)
    if (( NPROC_PER_NODE > 1 )); then
      USE_DEEPSPEED_ENABLED="1"
    else
      USE_DEEPSPEED_ENABLED="0"
    fi
    ;;
  1|true|yes|on|y)
    USE_DEEPSPEED_ENABLED="1"
    ;;
  0|false|no|off|n)
    USE_DEEPSPEED_ENABLED="0"
    ;;
  *)
    echo "[train_TaskFT.sh] ERROR: USE_DEEPSPEED must be one of auto|0|1; got '${USE_DEEPSPEED}'." >&2
    exit 2
    ;;
esac
if [[ "${USE_DEEPSPEED_ENABLED}" == "1" ]]; then
  if [[ -z "${DEEPSPEED_CONFIG}" ]]; then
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
  if [[ -z "${DEEPSPEED_CONFIG}" || ! -f "${DEEPSPEED_CONFIG}" ]]; then
    echo "[train_TaskFT.sh] ERROR: deepspeed config not found. Set DEEPSPEED_CONFIG explicitly." >&2
    exit 2
  fi
fi

for int_var in \
  MAX_RESPONSES_PER_QUESTION MAX_QUESTIONS REQUESTED_GPUS_PER_NODE PER_DEVICE_TRAIN_BATCH_SIZE \
  NPROC_PER_NODE TARGET_EFFECTIVE_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS PREPROCESSING_NUM_WORKERS \
  KEEP_LAST_N_CHECKPOINTS LOGGING_STEPS LOWER_LAYERS LORA_RANK LORA_ALPHA ACTIVE_NUM_SUFFIX_SPECIALS
do
  if [[ -n "${!int_var:-}" && ! "${!int_var}" =~ ^[0-9]+$ ]]; then
    echo "[train_TaskFT.sh] ERROR: ${int_var} must be a non-negative integer; got '${!int_var}'." >&2
    exit 2
  fi
done

if (( PREPROCESSING_NUM_WORKERS <= 0 )); then
  echo "[train_TaskFT.sh] ERROR: PREPROCESSING_NUM_WORKERS must be >= 1." >&2
  exit 2
fi
CHECKPOINTING_STEPS_NORM="$(normalize_checkpointing_steps "${CHECKPOINTING_STEPS}")"
if (( AVAILABLE_CPU_COUNT < 1 )); then
  AVAILABLE_CPU_COUNT=1
fi
if (( PREPROCESSING_NUM_WORKERS > AVAILABLE_CPU_COUNT )); then
  echo "[train_TaskFT.sh] WARN: PREPROCESSING_NUM_WORKERS=${PREPROCESSING_NUM_WORKERS} exceeds detected CPUs=${AVAILABLE_CPU_COUNT}; clamping."
  PREPROCESSING_NUM_WORKERS="${AVAILABLE_CPU_COUNT}"
fi
PREPROCESSING_CPU_COUNT="${PREPROCESSING_NUM_WORKERS}"
export PREPROCESSING_CPU_COUNT
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
  if (( PREPROCESSING_NUM_WORKERS > 1 )); then
    OMP_NUM_THREADS=1
  else
    OMP_NUM_THREADS=8
  fi
fi
if [[ -z "${MKL_NUM_THREADS:-}" ]]; then
  if (( PREPROCESSING_NUM_WORKERS > 1 )); then
    MKL_NUM_THREADS=1
  else
    MKL_NUM_THREADS="${OMP_NUM_THREADS}"
  fi
fi
export OMP_NUM_THREADS
export MKL_NUM_THREADS

if [[ "${FREEZE_LOWER_ENABLED}" == "1" && "${FREEZE_UPPER_ENABLED}" == "1" ]]; then
  echo "[train_TaskFT.sh] ERROR: FREEZE_LOWER and FREEZE_UPPER cannot both be enabled." >&2
  exit 2
fi
if (( LOWER_LAYERS < 0 )); then
  echo "[train_TaskFT.sh] ERROR: LOWER_LAYERS must be >= 0." >&2
  exit 2
fi
if (( MAX_RESPONSES_PER_QUESTION < 0 )); then
  echo "[train_TaskFT.sh] ERROR: MAX_RESPONSES_PER_QUESTION must be >= 0." >&2
  exit 2
fi
if [[ "${MODE_RESOLVED}" == "speed" ]]; then
  if (( LOWER_LAYERS <= 0 )); then
    echo "[train_TaskFT.sh] ERROR: MODE=speed requires LOWER_LAYERS > 0." >&2
    exit 2
  fi
  if [[ "${ACTIVE_PREFILL_MODE}" != "lower" ]]; then
    echo "[train_TaskFT.sh] ERROR: speed currently requires SPEED_PREFILL_MODE=lower." >&2
    exit 2
  fi
  if [[ "${ACTIVE_NO_UPPER_ATTN_ENABLED}" == "1" && "${SPEED_REPLAY_MODULE_NORM}" != "none" ]]; then
    echo "[train_TaskFT.sh] ERROR: REPLAY_MODULE=${SPEED_REPLAY_MODULE_NORM} cannot be combined with SPEED_NO_UPPER_ATTN=1." >&2
    exit 2
  fi
  if [[ "${FREEZE_UPPER_ENABLED}" == "1" ]]; then
    echo "[train_TaskFT.sh] ERROR: FREEZE_UPPER is not supported with MODE=speed in the current backend." >&2
    exit 2
  fi
  if [[ "${FREEZE_LOWER_ENABLED}" == "1" && "${USE_LORA_ENABLED}" != "1" ]]; then
    echo "[train_TaskFT.sh] ERROR: MODE=speed with FREEZE_LOWER=1 currently requires USE_LORA=1." >&2
    exit 2
  fi
else
  if [[ "${FREEZE_UPPER_ENABLED}" == "1" || "${ACTIVE_NO_UPPER_ATTN_ENABLED}" == "1" ]]; then
    echo "[train_TaskFT.sh] ERROR: MODE=vanilla supports only FREEZE_LOWER for layer-freeze ablations." >&2
    echo "[train_TaskFT.sh]        Use MODE=speed for FREEZE_UPPER/NO_UPPER_ATTN style experiments." >&2
    exit 2
  fi
fi
if [[ "${USE_LORA_ENABLED}" == "1" && "${ACTIVE_NUM_SUFFIX_SPECIALS}" != "0" ]]; then
  echo "[train_TaskFT.sh] ERROR: fusion specials require full-model training. Set USE_LORA=0." >&2
  exit 2
fi

RUNTIME_DEPS="${COMMON_RUNTIME_DEPS}"
if [[ "${USE_DEEPSPEED_ENABLED}" == "1" ]]; then
  RUNTIME_DEPS="${RUNTIME_DEPS},${COMMON_DEEPSPEED_DEPS}"
fi
if [[ "${USE_LORA_ENABLED}" == "1" ]]; then
  RUNTIME_DEPS="${RUNTIME_DEPS},${COMMON_LORA_DEPS}"
fi
if ! "${PYTHON_BIN}" - "${USE_LORA_ENABLED}" "${USE_DEEPSPEED_ENABLED}" <<'PY' >/dev/null 2>&1
import sys

imports = ["accelerate", "datasets", "ray", "transformers"]
if sys.argv[2] == "1":
    imports.append("deepspeed")
if sys.argv[1] == "1":
    imports.append("peft")
for name in imports:
    __import__(name)
PY
then
  echo "[train_TaskFT.sh] ERROR: missing runtime deps in ${PYTHON_BIN}." >&2
  echo "[train_TaskFT.sh] Required: ${RUNTIME_DEPS}" >&2
  exit 2
fi
if [[ "${DRY_RUN_ENABLED}" != "1" ]]; then
  speed_torch_cuda_arch_preflight "[train_TaskFT.sh]" "${PYTHON_BIN}" "1"
fi

mkdir -p "${OUTPUT_ROOT}" "${DATASET_LOCAL_CACHE_DIR}" "${DATASET_MIX_DIR}"

if [[ "${LAUNCH_BACKEND}" == "local" && "${DRY_RUN_ENABLED}" != "1" ]]; then
  ensure_wandb_auth
fi

RESOLVED_TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH}"
RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH="${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH:-}"
if [[ "${DRY_RUN_ENABLED}" != "1" ]]; then
  RESOLVED_TOKENIZER_NAME_OR_PATH="$(materialize_tokenizer_overlay_if_needed "${TOKENIZER_NAME_OR_PATH}" "tokenizer-${TOKENIZER_NAME_OR_PATH##*/}")"
  if [[ -n "${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" ]]; then
    RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH="$(materialize_tokenizer_overlay_if_needed "${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" "chat-template-${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH##*/}")"
  fi
  validate_tokenizer_contract
fi

teacher_cache_stem="$(sanitize_tag "$(basename "${DATASET_FILE%.*}")")"
response_tag=""
if (( MAX_RESPONSES_PER_QUESTION > 0 )); then
  response_tag=".r${MAX_RESPONSES_PER_QUESTION}"
fi
question_tag=""
if (( MAX_QUESTIONS > 0 )); then
  question_tag=".q${MAX_QUESTIONS}"
fi
context_tag=""
if is_true "${USE_CONTEXT_MODE}"; then
  context_tag=".context"
fi

prepare_downstream_dataset() {
  case "${DATASET_KIND_RESOLVED}" in
    teacher_cache_docqa)
      if [[ -z "${PREPARED_DATA_FILE}" ]]; then
        PREPARED_DATA_FILE="${REPO_DIR}/data/${teacher_cache_stem}.${TARGET_POLICY_NORM}.${DOCUMENT_POLICY}${question_tag}${response_tag}${context_tag}.jsonl"
      fi
      mkdir -p "$(dirname "${PREPARED_DATA_FILE}")"
      local prepare_cmd=(
        "${PYTHON_BIN}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}/prepare_downstream_sft.py"
        --teacher_cache_file "${DATASET_FILE}"
        --output_file "${PREPARED_DATA_FILE}"
        --dataset_name "${DATASET_NAME_RESOLVED}"
        --task "${DATASET_TASK_NORM}"
        --target_policy "${TARGET_POLICY_NORM}"
        --document_policy "${DOCUMENT_POLICY}"
        --max_responses_per_question "${MAX_RESPONSES_PER_QUESTION}"
      )
      if (( MAX_QUESTIONS > 0 )); then
        prepare_cmd+=(--max_questions "${MAX_QUESTIONS}")
      fi
      if is_true "${USE_CONTEXT_MODE}"; then
        prepare_cmd+=(--use_context_mode)
      fi
      if is_true "${FORCE_REBUILD_DATA}"; then
        prepare_cmd+=(--force_rebuild)
      fi
      echo "[train_TaskFT.sh] Preparing downstream SFT data"
      echo "[train_TaskFT.sh] ${prepare_cmd[*]}"
      if [[ "${DRY_RUN_ENABLED}" != "1" ]]; then
        "${prepare_cmd[@]}"
      fi
      ;;
    hf_downstream_task)
      if [[ -z "${PREPARED_DATA_FILE}" ]]; then
        local hf_source_tag=""
        case "${DATASET_TASK_NORM}" in
          math)
            hf_source_tag="nemotron-math-high"
            ;;
          summary)
            hf_source_tag="cnndm-train"
            ;;
          code)
            hf_source_tag="opencode-train"
            ;;
          *)
            hf_source_tag="${DATASET_NAME_RESOLVED}"
            ;;
        esac
        PREPARED_DATA_FILE="${REPO_DIR}/data/${hf_source_tag}.${DATASET_TASK_NORM}${question_tag}${context_tag}.jsonl"
      fi
      mkdir -p "$(dirname "${PREPARED_DATA_FILE}")"
      local prepare_cmd=(
        "${PYTHON_BIN}" "${SPEED_PACKAGE_ROOT:-${REPO_DIR}/src/speed}/prepare_task_downstream_sft.py"
        --task "${DATASET_TASK_NORM}"
        --dataset_name "${DATASET_NAME_RESOLVED}"
        --output_file "${PREPARED_DATA_FILE}"
        --cache_dir "${DATASET_LOCAL_CACHE_DIR}"
        --nemotron_dataset "${NEMOTRON_MATH_DATASET}"
        --nemotron_config "${NEMOTRON_MATH_CONFIG}"
        --cnndm_dataset "${CNNDM_TRAIN_DATASET}"
        --cnndm_config "${CNNDM_TRAIN_CONFIG}"
        --cnndm_split "${CNNDM_TRAIN_SPLIT}"
        --opencode_dataset "${OPENCODE_TRAIN_DATASET}"
        --opencode_config "${OPENCODE_TRAIN_CONFIG}"
        --opencode_split "${OPENCODE_TRAIN_SPLIT}"
        --opencode_min_test_score "${OPENCODE_MIN_TEST_SCORE}"
      )
      read -r -a nemotron_splits_arr <<< "${NEMOTRON_MATH_SPLITS}"
      if (( ${#nemotron_splits_arr[@]} == 0 )); then
        echo "[train_TaskFT.sh] ERROR: NEMOTRON_MATH_SPLITS must contain at least one split." >&2
        exit 2
      fi
      prepare_cmd+=(--nemotron_splits "${nemotron_splits_arr[@]}")
      if (( MAX_QUESTIONS > 0 )); then
        prepare_cmd+=(--max_samples "${MAX_QUESTIONS}")
      fi
      if is_true "${USE_CONTEXT_MODE}"; then
        prepare_cmd+=(--use_context_mode)
      fi
      if is_true "${FORCE_REBUILD_DATA}"; then
        prepare_cmd+=(--force_rebuild)
      fi
      echo "[train_TaskFT.sh] Preparing HF downstream SFT data"
      echo "[train_TaskFT.sh] ${prepare_cmd[*]}"
      if [[ "${DRY_RUN_ENABLED}" != "1" ]]; then
        "${prepare_cmd[@]}"
      fi
      ;;
    prepared_jsonl)
      if [[ -z "${PREPARED_DATA_FILE}" ]]; then
        PREPARED_DATA_FILE="${DATASET_FILE}"
      fi
      if [[ "${DRY_RUN_ENABLED}" != "1" && ! -f "${PREPARED_DATA_FILE}" ]]; then
        echo "[train_TaskFT.sh] ERROR: prepared dataset not found: ${PREPARED_DATA_FILE}" >&2
        exit 2
      fi
      ;;
    *)
      echo "[train_TaskFT.sh] ERROR: unsupported DATASET_KIND_RESOLVED='${DATASET_KIND_RESOLVED}'." >&2
      echo "[train_TaskFT.sh] Supported: teacher_cache_docqa | hf_downstream_task | prepared_jsonl" >&2
      exit 2
      ;;
  esac
}

prepare_downstream_dataset

DATASET_MIXER_LIST="${PREPARED_DATA_FILE} 1.0"
read -r -a DATASET_MIX_ARR <<< "${DATASET_MIXER_LIST}"
if (( ${#DATASET_MIX_ARR[@]} == 0 )) || (( ${#DATASET_MIX_ARR[@]} % 2 != 0 )); then
  echo "[train_TaskFT.sh] ERROR: DATASET_MIXER_LIST must be pairs: '<dataset> <weight> ...'" >&2
  echo "[train_TaskFT.sh] got: ${DATASET_MIXER_LIST}" >&2
  exit 2
fi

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
if (( NPROC_PER_NODE < 1 )); then
  NPROC_PER_NODE=1
fi
if (( NPROC_PER_NODE != REQUESTED_GPUS_PER_NODE )); then
  echo "[train_TaskFT.sh] WARN: REQUESTED_GPUS_PER_NODE=${REQUESTED_GPUS_PER_NODE}, detected NPROC_PER_NODE=${NPROC_PER_NODE}."
  echo "[train_TaskFT.sh]       Check SLURM allocation or override NPROC_PER_NODE explicitly."
fi
base_effective=$(( NPROC_PER_NODE * PER_DEVICE_TRAIN_BATCH_SIZE ))
if (( base_effective < 1 )); then
  echo "[train_TaskFT.sh] ERROR: invalid base_effective=${base_effective}" >&2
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
  echo "[train_TaskFT.sh] WARN: exact target EBS=${TARGET_EFFECTIVE_BATCH_SIZE} not reached; using ${EFFECTIVE_BATCH_SIZE}."
fi

model_tag="$(sanitize_tag "$(basename "${MODEL_PATH%/}")")"
prepared_data_stem="$(sanitize_tag "$(basename "${PREPARED_DATA_FILE%.*}")")"
if [[ -z "${RUN_PREFIX}" ]]; then
  run_target_tag="${prepared_data_stem}"
  RUN_PREFIX="${model_tag}-${run_target_tag}"
fi
RUN_SUFFIX_NORM=""
if [[ -n "${RUN_SUFFIX}" ]]; then
  RUN_SUFFIX_NORM="$(sanitize_tag "${RUN_SUFFIX}")"
fi
if [[ "${OBSERVATION_RUN_ENABLED}" == "1" ]]; then
  observation_id="${OBSERVATION_ID:-${SLURM_JOB_ID:-}}"
  if [[ -z "${observation_id}" ]]; then
    observation_id="$(date +%Y%m%d_%H%M%S)"
  fi
  observation_suffix="$(sanitize_tag "${OBSERVATION_TAG}")-$(sanitize_tag "${observation_id}")"
  if [[ -n "${RUN_SUFFIX_NORM}" ]]; then
    RUN_SUFFIX_NORM="${RUN_SUFFIX_NORM}-${observation_suffix}"
  else
    RUN_SUFFIX_NORM="${observation_suffix}"
  fi
fi
if [[ -n "${RUN_SUFFIX_NORM}" ]]; then
  RUN_PREFIX="${RUN_PREFIX}-${RUN_SUFFIX_NORM}"
fi
if [[ -z "${HF_REPO_ID}" ]]; then
  HF_REPO_ID="${RUN_PREFIX}"
fi

echo "[train_TaskFT.sh] Downstream SFT launch"
echo "[train_TaskFT.sh] Common"
echo "  MODEL_PATH=${MODEL_PATH} | MODEL_REVISION=${MODEL_REVISION}"
echo "  TOKENIZER_NAME_OR_PATH=${TOKENIZER_NAME_OR_PATH} | RESOLVED_TOKENIZER_NAME_OR_PATH=${RESOLVED_TOKENIZER_NAME_OR_PATH}"
if [[ -n "${CHAT_TEMPLATE_NAME}" ]]; then
  echo "  CHAT_TEMPLATE_NAME=${CHAT_TEMPLATE_NAME}"
else
  echo "  CHAT_TEMPLATE_NAME=<tokenizer/source chat_template>"
fi
echo "  CHAT_TEMPLATE_SOURCE_NAME_OR_PATH=${CHAT_TEMPLATE_SOURCE_NAME_OR_PATH:-<none>} | RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH=${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH:-<none>}"
echo "  MODE=${MODE_REQUESTED} | MODE_RESOLVED=${MODE_RESOLVED} | INHERIT_SPEED_CONFIG=${INHERIT_SPEED_CONFIG_ENABLED}"
echo "  LOWER_LAYERS=${LOWER_LAYERS} | LOWER_LAYERS_LIST=${LOWER_LAYERS_LIST} | FREEZE_LOWER=${FREEZE_LOWER_ENABLED} | FREEZE_UPPER=${FREEZE_UPPER_ENABLED}"
if [[ "${VANILLA_PLAIN_ENABLED}" == "1" ]]; then
  echo "  VANILLA_NOTE=MODE=vanilla ignores LOWER_LAYERS/LOWER_LAYERS_LIST and trains the standard full model."
elif [[ "${VANILLA_FREEZE_LOWER_ENABLED}" == "1" ]]; then
  if [[ "${USE_LORA_ENABLED}" == "1" ]]; then
    echo "  VANILLA_NOTE=MODE=vanilla FREEZE_LOWER=1 trains LoRA adapters only on upper layers [k, num_hidden_layers) for each LOWER_LAYERS_LIST value."
  else
    echo "  VANILLA_NOTE=MODE=vanilla FREEZE_LOWER=1 trains full weights only on upper layers [k, num_hidden_layers) for each LOWER_LAYERS_LIST value."
  fi
fi
echo "  USE_LORA=${USE_LORA_ENABLED} | LORA_RANK=${LORA_RANK} | LORA_ALPHA=${LORA_ALPHA} | LORA_DROPOUT=${LORA_DROPOUT} | LORA_MODULES_TO_SAVE=${LORA_MODULES_TO_SAVE:-embed_tokens}"
echo "  CKPT_SPEED_METADATA_PRESENT=${CKPT_SPEED_METADATA_PRESENT} | CKPT_METADATA_SOURCE=${CKPT_METADATA_SOURCE} | CKPT_SPEED_ENABLED=${CKPT_SPEED_ENABLED:-0} | CKPT_HAS_CHAT_TEMPLATE_JINJA=${CKPT_HAS_CHAT_TEMPLATE_JINJA:-0}"
echo "  CKPT_SPEED_FUSION_MODE=${CKPT_SPEED_FUSION_MODE:-<none>} | CKPT_SPEED_ATTENTION_GATE_MODE=${CKPT_SPEED_ATTENTION_GATE_MODE:-<none>}"
echo "  CKPT_SPEED_REPLAY_MODULE=${CKPT_SPEED_REPLAY_MODULE:-<none>} | CKPT_SPEED_REPLAY_PER_LAYERS=${CKPT_SPEED_REPLAY_PER_LAYERS:-<none>}"
echo "[train_TaskFT.sh] Dataset"
echo "  DATASET_KIND=${DATASET_KIND} | DATASET_KIND_RESOLVED=${DATASET_KIND_RESOLVED} | DATASET_TASK=${DATASET_TASK} | DATASET_TASK_NORM=${DATASET_TASK_NORM} | DATASET_NAME_RESOLVED=${DATASET_NAME_RESOLVED}"
echo "  DATASET_FILE=${DATASET_FILE}"
echo "  TARGET_POLICY=${TARGET_POLICY_NORM} | MAX_RESPONSES_PER_QUESTION=${MAX_RESPONSES_PER_QUESTION} | DOCUMENT_POLICY=${DOCUMENT_POLICY} | MAX_QUESTIONS=${MAX_QUESTIONS}"
echo "  PREPARED_DATA_FILE=${PREPARED_DATA_FILE}"
echo "  NEMOTRON_MATH=${NEMOTRON_MATH_DATASET}/${NEMOTRON_MATH_CONFIG:-<none>} | NEMOTRON_SPLITS=${NEMOTRON_MATH_SPLITS}"
echo "  CNNDM_TRAIN=${CNNDM_TRAIN_DATASET}/${CNNDM_TRAIN_CONFIG:-<none>}/${CNNDM_TRAIN_SPLIT}"
echo "  OPENCODE_TRAIN=${OPENCODE_TRAIN_DATASET}/${OPENCODE_TRAIN_CONFIG:-<none>}/${OPENCODE_TRAIN_SPLIT} | OPENCODE_MIN_TEST_SCORE=${OPENCODE_MIN_TEST_SCORE}"
echo "[train_TaskFT.sh] Training"
echo "  MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH} | LR=${LEARNING_RATE} | LR_SCHEDULER=${LR_SCHEDULER_TYPE} | WARMUP_RATIO=${WARMUP_RATIO} | EPOCHS=${NUM_TRAIN_EPOCHS}"
if [[ "${GROUP_RESPONSES_BY_QUESTION_ENABLED}" == "1" ]]; then
  echo "  REQUESTED_GPUS_PER_NODE=${REQUESTED_GPUS_PER_NODE} | NPROC_PER_NODE=${NPROC_PER_NODE} | GROUP_RESPONSES_BY_QUESTION=1 | PER_DEVICE_TRAIN_BATCH_SIZE(response_budget)=${PER_DEVICE_TRAIN_BATCH_SIZE} | GRAD_ACC=${GRADIENT_ACCUMULATION_STEPS} | MAX_EFFECTIVE_RESPONSE_BUDGET=${EFFECTIVE_BATCH_SIZE}"
  echo "  GROUPED_BATCHING_NOTE=responses from the same question stay together; realized rows per microbatch can be <= response_budget."
else
  echo "  REQUESTED_GPUS_PER_NODE=${REQUESTED_GPUS_PER_NODE} | NPROC_PER_NODE=${NPROC_PER_NODE} | PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE} | GRAD_ACC=${GRADIENT_ACCUMULATION_STEPS} | EFFECTIVE_BATCH=${EFFECTIVE_BATCH_SIZE}"
fi
echo "  USE_DEEPSPEED=${USE_DEEPSPEED_ENABLED} | DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-<disabled>}"
echo "  AVAILABLE_CPU_COUNT=${AVAILABLE_CPU_COUNT} | PREPROCESSING_NUM_WORKERS=${PREPROCESSING_NUM_WORKERS} | OMP_NUM_THREADS=${OMP_NUM_THREADS} | MKL_NUM_THREADS=${MKL_NUM_THREADS}"
if [[ -n "${CHECKPOINTING_STEPS_NORM}" ]]; then
  echo "  CHECKPOINTING_STEPS=${CHECKPOINTING_STEPS_NORM} | KEEP_LAST_N_CHECKPOINTS=${KEEP_LAST_N_CHECKPOINTS}"
else
  echo "  CHECKPOINTING_STEPS=<disabled>"
fi
echo "  MIXED_PRECISION=${MIXED_PRECISION} | USE_FLASH_ATTN=${USE_FLASH_ATTN} | GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING} | SYNC_EACH_BATCH=${SYNC_EACH_BATCH}"
echo "  OUTPUT_ROOT=${OUTPUT_ROOT} | DATASET_MIX_DIR=${DATASET_MIX_DIR} | DATASET_LOCAL_CACHE_DIR=${DATASET_LOCAL_CACHE_DIR}"
echo "  RUN_PREFIX=${RUN_PREFIX} | RUN_SUFFIX=${RUN_SUFFIX_NORM:-<none>} | OBSERVATION_RUN=${OBSERVATION_RUN_ENABLED}"
echo "  SYSTEM_PROMPT_OVERRIDE=${SYSTEM_PROMPT_OVERRIDE}"
echo "[train_TaskFT.sh] Vanilla-only"
echo "  VANILLA_PREFILL_ATTN=${VANILLA_PREFILL_ATTN} | VANILLA_NUM_SUFFIX_SPECIALS=${VANILLA_NUM_SUFFIX_SPECIALS} | VANILLA_USE_SINGLE_ONLY=${VANILLA_USE_SINGLE_ONLY} | VANILLA_NO_UPPER_ATTN=${VANILLA_NO_UPPER_ATTN}"
echo "[train_TaskFT.sh] speed-only"
  echo "  SPEED_PREFILL_MODE=${SPEED_PREFILL_MODE} | SPEED_PREFILL_ATTN=${SPEED_PREFILL_ATTN} | SPEED_UPPER_TARGETS=${SPEED_UPPER_TARGETS} | USE_CONTEXT_MODE=${USE_CONTEXT_MODE}"
echo "  SPEED_NO_UPPER_ATTN=${SPEED_NO_UPPER_ATTN} | REPLAY_MODULE=${SPEED_REPLAY_MODULE_NORM} | REPLAY_PER_LAYERS=${SPEED_REPLAY_PER_LAYERS_NORM}"
echo "  SPEED_NUM_SUFFIX_SPECIALS=${SPEED_NUM_SUFFIX_SPECIALS} | SPEED_LOSS_SCOPE=${SPEED_LOSS_SCOPE} | SPEED_USE_SINGLE_ONLY=${SPEED_USE_SINGLE_ONLY}"
echo "  FUSION_MODE=${FUSION_MODE} | ATTENTION_GATE_MODE=${ATTENTION_GATE_MODE}"
echo "  MODELING_FAMILY=${MODELING_FAMILY} | SPEED_MODELING_PATH=${SPEED_MODELING_PATH}"
echo "  ACTIVE_PREFILL_MODE=${ACTIVE_PREFILL_MODE} | ACTIVE_PREFILL_ATTN=${ACTIVE_PREFILL_ATTN} | ACTIVE_NUM_SUFFIX_SPECIALS=${ACTIVE_NUM_SUFFIX_SPECIALS}"
echo "  HF: push_to_hub=${PUSH_TO_HUB} | hf_entity=${HF_ENTITY:-<none>} | hf_repo_id=${HF_REPO_ID} | hf_repo_revision=${HF_REPO_REVISION:-<exp_name>}"
if wandb_active; then
  echo "  W&B: enabled (mode=${WANDB_MODE}, project=${WANDB_PROJECT_NAME}, entity=${WANDB_ENTITY:-<default>})"
else
  echo "  W&B: disabled (WITH_TRACKING=${WITH_TRACKING}, WANDB_MODE=${WANDB_MODE})"
fi

run_one() {
  local run_name="$1"
  local lower_layers_for_run="$2"
  local final_run_name="${run_name}"

  if (( ACTIVE_NUM_SUFFIX_SPECIALS > 0 )); then
    final_run_name="${final_run_name}-fusion${ACTIVE_NUM_SUFFIX_SPECIALS}"
  fi
  if [[ "${MODE_RESOLVED}" == "speed" ]]; then
    local replay_run_suffix
    replay_run_suffix="$(replay_module_run_suffix)"
    if [[ -n "${replay_run_suffix}" && "${final_run_name}" != *"${replay_run_suffix}" ]]; then
      final_run_name="${final_run_name}${replay_run_suffix}"
    fi
  fi

  local cmd=(
    "${ACCELERATE_CMD}" launch
    --dynamo_backend no
    --mixed_precision "${MIXED_PRECISION}"
    --num_machines "${NUM_MACHINES}"
    --num_processes "${NPROC_PER_NODE}"
    --main_process_port "${MASTER_PORT}"
    open_instruct/finetune.py
    --model_name_or_path "${MODEL_PATH}"
    --model_revision "${MODEL_REVISION}"
    --tokenizer_name_or_path "${RESOLVED_TOKENIZER_NAME_OR_PATH}"
    --tokenizer_revision "${TOKENIZER_REVISION}"
    --dataset_mixer_list "${DATASET_MIX_ARR[@]}"
    --dataset_mixer_list_splits train
    --dataset_mix_dir "${DATASET_MIX_DIR}"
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
    --num_suffix_specials "${ACTIVE_NUM_SUFFIX_SPECIALS}"
    --system_prompt_override "${SYSTEM_PROMPT_OVERRIDE}"
  )

  if [[ "${USE_DEEPSPEED_ENABLED}" == "1" ]]; then
    cmd+=(
      --use_deepspeed
      --deepspeed_config_file "${DEEPSPEED_CONFIG}"
      --deepspeed_multinode_launcher standard
    )
  fi

  if [[ "${GROUP_RESPONSES_BY_QUESTION_ENABLED}" == "1" ]]; then
    cmd+=(--group_responses_by_question)
  fi

  if [[ -n "${CHECKPOINTING_STEPS_NORM}" ]]; then
    cmd+=(--checkpointing_steps "${CHECKPOINTING_STEPS_NORM}")
    cmd+=(--keep_last_n_checkpoints "${KEEP_LAST_N_CHECKPOINTS}")
  fi

  if [[ -n "${CHAT_TEMPLATE_NAME}" ]]; then
    cmd+=(--chat_template_name "${CHAT_TEMPLATE_NAME}")
  elif [[ -n "${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}" ]]; then
    cmd+=(--chat_template_source_name_or_path "${RESOLVED_CHAT_TEMPLATE_SOURCE_NAME_OR_PATH}")
    if [[ -n "${CHAT_TEMPLATE_SOURCE_REVISION}" ]]; then
      cmd+=(--chat_template_source_revision "${CHAT_TEMPLATE_SOURCE_REVISION}")
    fi
  fi

  if is_true "${PUSH_TO_HUB}"; then
    cmd+=(--push_to_hub True)
    if [[ -n "${HF_ENTITY}" ]]; then
      cmd+=(--hf_entity "${HF_ENTITY}")
    fi
    if [[ -n "${HF_REPO_ID}" ]]; then
      cmd+=(--hf_repo_id "${HF_REPO_ID}")
    fi
    if [[ -n "${HF_REPO_REVISION}" ]]; then
      cmd+=(--hf_repo_revision "${HF_REPO_REVISION}")
    fi
  else
    cmd+=(--push_to_hub False)
  fi

  if is_true "${USE_FLASH_ATTN}"; then
    cmd+=(--use_flash_attn)
  fi
  if is_true "${USE_SLOW_TOKENIZER}"; then
    cmd+=(--use_slow_tokenizer)
  fi
  if is_true "${GRADIENT_CHECKPOINTING}"; then
    cmd+=(--gradient_checkpointing)
  fi
  if wandb_active; then
    cmd+=(--with_tracking --report_to wandb --wandb_project_name "${WANDB_PROJECT_NAME}")
    if [[ -n "${WANDB_ENTITY}" ]]; then
      cmd+=(--wandb_entity "${WANDB_ENTITY}")
    fi
  fi

  if [[ "${USE_LORA_ENABLED}" == "1" ]]; then
    local lora_modules_to_save="${LORA_MODULES_TO_SAVE}"
    if [[ -z "${lora_modules_to_save}" ]]; then
      lora_modules_to_save="embed_tokens"
    elif [[ "${lora_modules_to_save}" == "none" || "${lora_modules_to_save}" == "None" || "${lora_modules_to_save}" == "NONE" ]]; then
      lora_modules_to_save=""
    fi
    cmd+=(--use_lora --lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}" --lora_dropout "${LORA_DROPOUT}")
    if [[ -n "${lora_modules_to_save}" ]]; then
      cmd+=(--lora_modules_to_save "${lora_modules_to_save}")
    fi
  fi
  if [[ "${FREEZE_LOWER_ENABLED}" == "1" ]]; then
    cmd+=(--train_upper_only "${lower_layers_for_run}")
  fi

  if [[ "${MODE_RESOLVED}" == "speed" ]]; then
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
        echo "[train_TaskFT.sh] ERROR: Unsupported SPEED_LOSS_SCOPE='${SPEED_LOSS_SCOPE}'." >&2
        exit 2
        ;;
    esac
    if [[ "${ACTIVE_USE_SINGLE_ONLY}" == "1" && "${speed_loss_scope_norm}" == "last_turn" ]]; then
      cmd+=(--use_single_only)
    fi
    cmd+=(
      --speed
      --lower_layers "${lower_layers_for_run}"
      --prefill_mode "${ACTIVE_PREFILL_MODE}"
      --prefill_attn "${ACTIVE_PREFILL_ATTN}"
      --speed_upper_targets "${SPEED_UPPER_TARGETS}"
      --use_context_mode "${USE_CONTEXT_MODE}"
      --fusion_mode "${FUSION_MODE}"
      --attention_gate_mode "${ATTENTION_GATE_MODE}"
      --replay_module "${SPEED_REPLAY_MODULE_NORM}"
      --replay_per_layers "${SPEED_REPLAY_PER_LAYERS_NORM}"
      --speed_loss_scope "${speed_loss_scope_norm}"
      --modeling_family "${MODELING_FAMILY}"
      --speed_modeling_path "${SPEED_MODELING_PATH}"
    )
    if [[ "${ACTIVE_NO_UPPER_ATTN_ENABLED}" == "1" ]]; then
      cmd+=(--no_upper_attn)
    fi
  else
    if [[ "${ACTIVE_USE_SINGLE_ONLY}" == "1" ]]; then
      cmd+=(--use_single_only)
    fi
  fi

  if [[ -n "${EXTRA_FINETUNE_ARGS}" ]]; then
    read -r -a EXTRA_ARR <<< "${EXTRA_FINETUNE_ARGS}"
    cmd+=("${EXTRA_ARR[@]}")
  fi

  echo "[train_TaskFT.sh] run=${final_run_name}"
  echo "[train_TaskFT.sh] ${cmd[*]}"
  if [[ "${DRY_RUN_ENABLED}" == "1" ]]; then
    echo "[train_TaskFT.sh] DRY_RUN=1; command not executed."
    return 0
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

run_strategy_suffix=""
if [[ "${FREEZE_LOWER_ENABLED}" == "1" ]]; then
  run_strategy_suffix="-freeze-lower"
elif [[ "${FREEZE_UPPER_ENABLED}" == "1" ]]; then
  run_strategy_suffix="-freeze-upper"
fi
run_system_suffix=""

run_layer_values="${LOWER_LAYERS_LIST}"
if [[ "${MODE_RESOLVED}" != "speed" && "${FREEZE_LOWER_ENABLED}" != "1" ]]; then
  run_layer_values="0"
fi

if [[ "${run_layer_values// }" == "" ]]; then
  echo "[train_TaskFT.sh] ERROR: LOWER_LAYERS_LIST resolved to empty." >&2
  exit 2
fi

for k in ${run_layer_values}; do
  if [[ ! "${k}" =~ ^[0-9]+$ ]] || (( k < 0 )); then
    echo "[train_TaskFT.sh] ERROR: invalid LOWER_LAYERS_LIST entry '${k}'." >&2
    exit 2
  fi
  if [[ "${MODE_RESOLVED}" == "speed" ]] && (( k <= 0 )); then
    echo "[train_TaskFT.sh] ERROR: MODE=speed requires positive lower-layer values; got '${k}'." >&2
    exit 2
  fi
  if [[ "${FREEZE_LOWER_ENABLED}" == "1" ]] && (( k <= 0 )); then
    echo "[train_TaskFT.sh] ERROR: FREEZE_LOWER=1 requires positive lower-layer values; got '${k}'." >&2
    exit 2
  fi

  run_mode_name="${MODE_RESOLVED}"
  if [[ "${run_mode_name}" == "speed" ]]; then
    run_mode_name="speed"
  fi
  run_name="${RUN_PREFIX}-${run_mode_name}${run_strategy_suffix}"
  if [[ "${MODE_RESOLVED}" == "speed" || "${FREEZE_LOWER_ENABLED}" == "1" ]]; then
    if (( k > 0 )); then
      run_name="${run_name}-k${k}"
    fi
  fi
  if [[ "${MODE_RESOLVED}" == "speed" ]]; then
    if [[ -n "${run_system_suffix}" ]]; then
      run_name="${run_name}${run_system_suffix}"
    fi
  fi
  run_one "${run_name}" "${k}"
done
