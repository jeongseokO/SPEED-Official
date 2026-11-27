#!/usr/bin/env bash

# Shared long-option parser for the public SPEED bash entrypoints.
# Examples:
#   bash scripts/eval_IT.sh --model-location /path/ckpt --inference-mode speed --inference-engine hf
#   sbatch scripts/train_IT.sh --speed 1 --lower-layers 20
#
# Rules:
#   --foo-bar value  -> export FOO_BAR=value
#   --foo-bar=value  -> export FOO_BAR=value
#   --foo-bar        -> export FOO_BAR=1
#   --no-foo-bar     -> export FOO_BAR=0
#   FOO_BAR=value    -> export FOO_BAR=value

speed_cli_to_env_name() {
  local key="${1:-}"
  key="${key#--}"
  key="${key//-/_}"
  key="$(printf '%s' "${key}" | tr '[:lower:]' '[:upper:]')"
  if [[ -z "${key}" || ! "${key}" =~ ^[A-Z_][A-Z0-9_]*$ ]]; then
    return 1
  fi
  printf '%s\n' "${key}"
}

speed_cli_parse_args() {
  SPEED_CLI_HELP=0
  SPEED_CLI_PASSTHROUGH_ARGS=()

  local arg key value env_name
  while (($#)); do
    arg="$1"
    shift
    case "${arg}" in
      --help|-h)
        SPEED_CLI_HELP=1
        ;;
      --)
        while (($#)); do
          SPEED_CLI_PASSTHROUGH_ARGS+=("$1")
          shift
        done
        ;;
      --no-*=*)
        key="${arg%%=*}"
        value="${arg#*=}"
        env_name="$(speed_cli_to_env_name "${key#--no-}")" || {
          echo "[speed-cli] ERROR: invalid option name '${arg}'." >&2
          return 2
        }
        export "${env_name}=${value}"
        ;;
      --no-*)
        env_name="$(speed_cli_to_env_name "${arg#--no-}")" || {
          echo "[speed-cli] ERROR: invalid option name '${arg}'." >&2
          return 2
        }
        export "${env_name}=0"
        ;;
      --*=*)
        key="${arg%%=*}"
        value="${arg#*=}"
        env_name="$(speed_cli_to_env_name "${key}")" || {
          echo "[speed-cli] ERROR: invalid option name '${arg}'." >&2
          return 2
        }
        export "${env_name}=${value}"
        ;;
      --*)
        env_name="$(speed_cli_to_env_name "${arg}")" || {
          echo "[speed-cli] ERROR: invalid option name '${arg}'." >&2
          return 2
        }
        if (($#)) && [[ "$1" != --* ]]; then
          value="$1"
          shift
        else
          value="1"
        fi
        export "${env_name}=${value}"
        ;;
      [A-Za-z_]*=*)
        env_name="${arg%%=*}"
        value="${arg#*=}"
        if [[ ! "${env_name}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
          echo "[speed-cli] ERROR: invalid environment assignment '${arg}'." >&2
          return 2
        fi
        export "${env_name}=${value}"
        ;;
      *)
        SPEED_CLI_PASSTHROUGH_ARGS+=("${arg}")
        ;;
    esac
  done
}

speed_cli_help_requested() {
  [[ "${SPEED_CLI_HELP:-0}" == "1" ]]
}

speed_cli_print_help() {
  local script_name="${1:-SPEED script}"
  local local_run_options=""
  case "${script_name}" in
    *noSlurm*)
      local_run_options="  --gpus 2                    -> GPUS=2
  --gpu-ids 0,2               -> GPU_IDS=0,2
  --background                -> BACKGROUND=1
"
      ;;
  esac
  cat <<EOF
Usage:
  bash ${script_name} [--option value ...]
  sbatch ${script_name} [--option value ...]

Options are converted to environment variables:
  --model-location PATH       -> MODEL_LOCATION=PATH
  --inference-mode speed      -> INFERENCE_MODE=speed
  --inference-engine vllm     -> INFERENCE_ENGINE=vllm
${local_run_options}\
  --lower-layers 20           -> LOWER_LAYERS=20
  --downstream-datasets nq    -> DOWNSTREAM_DATASETS=nq
  --no-use-lora               -> USE_LORA=0
  FOO=bar                     -> FOO=bar

Existing environment-variable style still works:
  MODEL_LOCATION=/path/ckpt INFERENCE_MODE=speed INFERENCE_ENGINE=hf bash ${script_name}
EOF
}
