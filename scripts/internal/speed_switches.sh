#!/usr/bin/env bash

speed_bool_enabled() {
  case "${1:-0}" in
    1|true|True|TRUE|yes|Yes|YES|on|On|ON|y|Y) return 0 ;;
    *) return 1 ;;
  esac
}

speed_normalize_upper_targets() {
  local raw="${1:-bos,assistant}"
  local item key
  local has_bos=0
  local has_system=0
  local has_user=0
  local has_assistant=0

  raw="$(printf '%s' "${raw}" | tr '[:upper:]' '[:lower:]')"
  raw="${raw//;/,}"
  raw="${raw// /,}"
  raw="${raw//+/,}"
  raw="${raw//|/,}"

  IFS=',' read -r -a _speed_targets_arr <<< "${raw}"
  for item in "${_speed_targets_arr[@]}"; do
    key="$(printf '%s' "${item}" | xargs)"
    case "${key}" in
      ""|none|off) ;;
      all)
        has_bos=1
        has_system=1
        has_user=1
        has_assistant=1
        ;;
      bos|beginning)
        has_bos=1
        ;;
      system|sys)
        has_system=1
        ;;
      user|usr|prompt)
        has_user=1
        ;;
      assistant|assisatnt|ast|answer)
        has_assistant=1
        ;;
      *)
        echo "[speed_switches] ERROR: unknown SPEED_UPPER_TARGETS item '${item}'. Use bos,system,user,assistant." >&2
        return 2
        ;;
    esac
  done

  local out=()
  (( has_bos == 1 )) && out+=("bos")
  (( has_system == 1 )) && out+=("system")
  (( has_user == 1 )) && out+=("user")
  (( has_assistant == 1 )) && out+=("assistant")
  if (( ${#out[@]} == 0 )); then
    out=("bos" "assistant")
  fi
  local IFS=,
  printf '%s\n' "${out[*]}"
}

speed_normalize_lower_upper_position() {
  local raw="${1:-compact}"
  raw="$(printf '%s' "${raw}" | tr '[:upper:]' '[:lower:]')"
  raw="${raw//-/_}"
  raw="${raw// /}"

  case "${raw}" in
    ""|speed|compact|compressed)
      printf '%s\n' "compact"
      ;;
    share|shared|original|llopa|llopa_v2)
      printf '%s\n' "share"
      ;;
    *)
      echo "[speed_switches] ERROR: LOWER_UPPER_POSITION must be compact or share; got '${1}'." >&2
      return 2
      ;;
  esac
}

speed_infer_modeling_family() {
  local raw
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  case "${raw}" in
    *qwen3*|*qwen-3*)
      printf '%s\n' "qwen3"
      ;;
    *ministral-3*|*ministral3*|*mistral-3*|*mistral3*)
      printf '%s\n' "mistral3"
      ;;
    *mistral*|*ministral*)
      printf '%s\n' "mistral"
      ;;
    *)
      printf '%s\n' "llama"
      ;;
  esac
}

speed_modeling_path_for_family() {
  local family="${1:-llama}"
  local root="${2:-${SPEED_PACKAGE_ROOT:-${REPO_DIR:-}/src/speed}}"
  case "${family}" in
    qwen3)
      printf '%s\n' "${root}/modeling/modeling_speed_qwen3.py"
      ;;
    mistral)
      printf '%s\n' "${root}/modeling/modeling_speed_mistral.py"
      ;;
    ministral3)
      printf '%s\n' "${root}/modeling/modeling_speed_ministral3.py"
      ;;
    mistral3)
      printf '%s\n' "${root}/modeling/modeling_speed_mistral3.py"
      ;;
    llama|auto|"")
      printf '%s\n' "${root}/modeling/modeling_speed_llama.py"
      ;;
    *)
      echo "[speed_switches] ERROR: unsupported MODELING_FAMILY='${family}'." >&2
      return 2
      ;;
  esac
}

speed_model_slug() {
  local raw base slug
  raw="${1:-model}"
  base="${raw%/}"
  base="${base##*/}"
  slug="$(printf '%s' "${base}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//')"
  printf '%s\n' "${slug:-model}"
}

speed_backbone_run_prefix() {
  local raw
  raw="${1:-model}"
  raw="${raw%/}"
  if [[ -z "${raw}" ]]; then
    raw="model"
  elif [[ "${raw}" == /* || "${raw}" == ./* || "${raw}" == ../* ]]; then
    raw="${raw##*/}"
  fi
  printf '%s\n' "${raw}"
}

speed_upper_target_run_label() {
  case "${1}" in
    bos) printf '%s\n' "BoS" ;;
    system) printf '%s\n' "System" ;;
    user) printf '%s\n' "User" ;;
    assistant) printf '%s\n' "Assistant" ;;
    *) printf '%s\n' "${1}" ;;
  esac
}

speed_upper_targets_run_suffix() {
  local targets item label
  local labels=()
  targets="$(speed_normalize_upper_targets "${1:-bos,assistant}")" || return $?

  IFS=',' read -r -a _speed_run_targets_arr <<< "${targets}"
  for item in "${_speed_run_targets_arr[@]}"; do
    if [[ "${item}" == "assistant" ]]; then
      continue
    fi
    label="$(speed_upper_target_run_label "${item}")"
    labels+=("${label}")
  done
  if (( ${#labels[@]} == 0 )); then
    labels=("Assistant")
  fi
  local IFS=-
  printf '%s\n' "${labels[*]}"
}

speed_default_sft_run_prefix() {
  speed_backbone_run_prefix "${1:-model}"
}
