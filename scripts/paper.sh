#!/usr/bin/env bash
# Run from a checkout of the official release. See docs/reproduction.md for prerequisites.
set -euo pipefail
usage() {
  cat <<'HELP'
Usage: bash scripts/paper.sh ACTION [PRESET] [arguments for the example]
Actions: inspect, demo, olmes, downstream, bench, train, adapt
Presets: full, k16, k16-bos, k20, k20-bos, k24, k24-bos (default), k28, k28-bos
inspect downloads only the tokenizer. demo accepts --prompt and --max-new-tokens.
MODEL_DIR selects a local checkpoint with the same architecture and training lineage.
OE_EVAL_TASKS and MAX_SAMPLES select a quality smoke test. DRY_RUN=1 previews training.
HELP
}
if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then usage; exit 0; fi
action=$1
preset=${2:-k24-bos}
shift
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in inspect|demo|olmes|downstream|bench|train|adapt) ;; *) usage >&2; exit 2;; esac
case "$preset" in
  full) k=32; mode=vanilla; targets=assistant; example_args=(--full);;
  k16|k20|k24|k28|k16-bos|k20-bos|k24-bos|k28-bos)
    digits=${preset#k}; k=${digits%-bos}; mode=speed
    if [[ $preset == *-bos ]]; then targets=bos,assistant; anchor=bos; else targets=assistant; anchor=none; fi
    example_args=(--lower-k "$k" --anchor "$anchor");;
  *) usage >&2; exit 2;;
esac
if [[ $action != inspect && $action != demo && $# -ne 0 ]]; then usage >&2; exit 2; fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
source scripts/internal/release_env.sh
export LOWER_UPPER_POSITION=share LOWER_LAYERS="$k" SPEED_UPPER_TARGETS="$targets" PREFILL_ATTN=causal
export INFERENCE_MODE="$mode" INFERENCE_ENGINE=vllm VLLM_BATCH_SIZE=1 VLLM_DTYPE=bfloat16
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_INSTALLED=0 VLLM_ENABLE_CHUNKED_PREFILL=0 VLLM_ENFORCE_EAGER=1
export MODELING_FAMILY=llama BACKBONE_MODEL_NAME=meta-llama/Llama-3.1-8B
if [[ $action == train || $action == adapt ]]; then
  export MODE="$mode" SPEED=1
  if [[ $mode == vanilla ]]; then export SPEED=0; fi
  export WITH_TRACKING=1 WANDB_PROJECT_NAME=speed WANDB_MODE="${WANDB_MODE:-offline}" WANDB_RESUME=allow
  export PUSH_TO_HUB=0 SEED=123 MAX_SEQ_LENGTH=4096 LEARNING_RATE=5e-6 WARMUP_RATIO=0.03 WEIGHT_DECAY=0.0
  export PREPROCESSING_NUM_WORKERS="${PREPROCESSING_NUM_WORKERS:-2}" PREPROCESSING_CPU_COUNT="${PREPROCESSING_CPU_COUNT:-2}"
fi
if [[ $action == train ]]; then
  export MODEL_NAME=meta-llama/Llama-3.1-8B MODEL_REVISION=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b
  export TOKENIZER_NAME=meta-llama/Llama-3.1-8B-Instruct CHAT_TEMPLATE_SOURCE_MODEL=meta-llama/Llama-3.1-8B-Instruct
  export TOKENIZER_REVISION=0e9e39f249a16976918f6564b8830bc894c89659 CHAT_TEMPLATE_SOURCE_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
  export TULU_SFT_REVISION=b14afda60f1bbebe55d5d2fa1e4df5042f97f8be DATASET_MIXER_LIST="allenai/tulu-3-sft-mixture 0.2"
  export REQUESTED_GPUS_PER_NODE=4 NPROC_PER_NODE=4 PER_DEVICE_TRAIN_BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=32
  export USE_LORA=0 NUM_TRAIN_EPOCHS=2
  exec bash scripts/internal/train_IT_impl.sh
fi
model=${MODEL_DIR:-}
if [[ $action == adapt ]]; then
  model=${MODEL_DIR:-meta-llama/Llama-3.1-8B-Instruct}
  export MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
fi
if [[ -z $model ]]; then
  download_args=("$preset")
  if [[ $action == inspect ]]; then download_args+=(--tokenizer-only); fi
  model=$(python scripts/checkpoint.py "${download_args[@]}")
fi
export MODEL_LOCATION="$model" MODEL_SOURCE=local
case "$action" in
  inspect) exec python examples/generate.py "$model" "${example_args[@]}" --inspect "$@";;
  demo) exec python examples/generate.py "$model" "${example_args[@]}" "$@";;
  olmes) export TASK=TULU_3_DEV OE_EVAL_MAX_LENGTH=4096 OE_EVAL_BATCH_SIZE=1 OLMES_VLLM_SPEED_HF_FALLBACK=0
    export LOCAL_EVAL_KIND=oe_eval
    exec bash scripts/internal/eval_IT_driver.sh;;
  downstream) export DOWNSTREAM_DATASETS="${DOWNSTREAM_DATASETS:-hotpotqa}"
    exec bash scripts/internal/eval_TaskFT_driver.sh;;
  adapt) export MODEL_PATH="$model" DATASET_KIND=prepared_jsonl DATASET_TASK=docqa
    export DATASET_FILE="${DATASET_FILE:-$root/data/teacher_cache_overall.correct_only.all.q60000.r1.jsonl}"
    export REQUESTED_GPUS_PER_NODE=1 NPROC_PER_NODE=1 PER_DEVICE_TRAIN_BATCH_SIZE=8 GRADIENT_ACCUMULATION_STEPS=1 TARGET_EFFECTIVE_BATCH_SIZE=8
    export USE_LORA=1 LORA_RANK=32 LORA_ALPHA=64 LORA_DROPOUT=0.05 NUM_TRAIN_EPOCHS=1 LR=5e-6
    exec bash scripts/internal/train_TaskFT_impl.sh;;
  bench) export SPEED_MODEL_LOCATION="$model" BENCH_BACKEND=vllm BENCH_VLLM_POSITION_MODE=share
    export BENCH_METHODS=vanilla
    if [[ $mode == speed ]]; then export BENCH_METHODS="speed_$k"; fi
    export BENCH_PREFILL_TOKEN_COUNTS="${BENCH_PREFILL_TOKEN_COUNTS:-1024,2048,4096,8192,16384,32768,65536,131072}"
    export BENCH_MEASURE_REPEATS="${BENCH_MEASURE_REPEATS:-5}" BENCH_GENERATE_TOKENS="${BENCH_GENERATE_TOKENS:-128}"
    export BENCH_VLLM_DTYPE=bfloat16 BENCH_DTYPE=bfloat16 BENCH_VLLM_BATCH_SIZE=1 BENCH_VLLM_MAX_NUM_SEQS=1
    export BENCH_OUTPUT_DIR="${BENCH_OUTPUT_DIR:-$root/benchmark_outputs/$preset/$(date +%Y%m%d-%H%M%S)-$$}"
    exec python scripts/bench_speed_methods_1x3.py;;
esac
