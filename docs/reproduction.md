# Reproducing SPEED

The commands in this guide correspond to [release v1.0.0](https://github.com/jeongseokO/SPEED-Official/releases/tag/v1.0.0). Use [the paper](https://arxiv.org/html/2605.06105v1) for the definitions and the [machine-readable reference results](../results) for the published numbers. The primary comparison is **Full-IT versus IT-SPEED-24+BoS**. Both start from Llama-3.1-8B Base and receive the same instruction-tuning budget. Table 3 starts a separate experiment from Llama-3.1-8B-Instruct.

## 1. Inspect a request on CPU

Follow the [tokenizer-only installation](../README.md#try-the-released-model). From the checkout, run both presets on the same input.

~~~bash
bash scripts/paper.sh inspect k24-bos
bash scripts/paper.sh inspect full
~~~

The JSON gives the number of input tokens, the first position of the assistant generation header, and the positions that the upper layers process. For the default 51-token input, the K=24 preset prints `[0, 47, 48, 49, 50]` for the full-depth positions. Position 0 is BoS and positions 47–50 are the assistant seed. The Full preset lists every position. The assistant header starts the answer side of the template and supplies the state used for the first prediction. Subsequent generated tokens always traverse all layers.

The selected positions have two uses. For example, if the retained input positions were 0 and 50, their upper-layer cache slots would be 0 and 1. RoPE would still use 0 and 50, and the next token would enter slot 2 with position 51. The paper presets request this behavior through `LOWER_UPPER_POSITION=share`.

## 2. Build the runtime and load a checkpoint

Use a Linux host, Conda, Git, a CUDA 12.9-capable NVIDIA driver, a compatible C++ compiler, and network access to the package and model registries. The installer creates the `speed` Conda environment with Python 3.12, PyTorch 2.11.0+cu129, Transformers 4.57.6 and the vendored vLLM CUDA sources. Allow disk space for native compilation, caches and approximately 16 GB per 8B checkpoint. Device memory requirements grow with the requested context. The paper used 95 GiB-class hardware for its 128K evaluation. If you already have an environment named `speed`, give this installation its own name with `SPEED_CONDA_ENV=speed-paper bash scripts/setup_env.sh` and activate `speed-paper`.

~~~bash
bash scripts/setup_env.sh
conda activate speed
bash harness/commands/validate_static.sh
bash harness/commands/run_cpu_tests.sh
~~~

When compiling on a login node, set the compute capability of the GPU that will run the job. For example, use `SPEED_TORCH_CUDA_ARCH_LIST=9.0 bash scripts/setup_env.sh` for H100, `8.6` for RTX A6000 or `12.0` for RTX PRO 6000 Blackwell. When GPUs are visible, the installer detects their compute capabilities. The CPU-only build-host fallback is 12.0. Set `SPEED_CACHE_ROOT` before setup to select a writable cache on shared storage. The default is under the user's cache directory.

The model resolver downloads the immutable revision for the selected preset on first use. List the [nine revisions](../configs/checkpoints.json) or run `python scripts/checkpoint.py k24-bos` to print the cached path. Use `MODEL_DIR` to evaluate a local directory, including a freshly trained model. Match its training cutoff and anchor policy to the preset.

~~~bash
# On a GPU node, from the active environment
bash scripts/paper.sh demo k24-bos
bash scripts/paper.sh demo full

# Alternatively, from a Slurm login node
sbatch harness/commands/gpu_smoke.sbatch k24-bos
sbatch harness/commands/gpu_smoke.sbatch full
~~~

The last JSON record includes the generated text and token IDs. With the default observatory question, a single-GPU smoke run produced “The answer is Tuesday.” for SPEED-24+BoS and “The observatory opens on Tuesday.” for Full-IT. The smoke demo checks one deterministic request. The release smoke used one RTX 4090, Ubuntu 22.04, PyTorch 2.11.0+cu129, the vendored vLLM Python runtime and [vLLM 0.20.2+cu129 native CUDA binaries](https://wheels.vllm.ai/0.20.2/cu129/vllm/). A clean checkout was also checked for editable-package metadata. A full CUDA compilation from an empty environment was not part of that smoke run. Record the revision, GPU model, driver and software versions when comparing runs.

## 3. Evaluate general capability · Tables 2 and 14

OLMES constructs the benchmark prompts, applies task-specific stopping rules, and scores the outputs or continuation log-likelihoods. The paper used Hugging Face with bf16, SDPA, maximum length 4,096, batch size one and greedy decoding (Appendix B, Table 10). The released GPU evaluation path runs the patched vLLM engine with the same checkpoint, task definitions, maximum length and batch size. Kernel and generation differences can change individual predictions. Store reruns alongside the paper-reference CSVs with the engine identified.

Start with one example on an allocated GPU. This only exercises the evaluation pipeline.

~~~bash
OE_EVAL_TASKS='gsm8k::tulu' MAX_SAMPLES=1 bash scripts/paper.sh olmes k24-bos
~~~

In a release smoke run this command selected GSM8K test item 1309. The reference answer was 2280 and SPEED-24+BoS produced 1880. The scorer recorded one instance with exact match 0. This checks that generation, answer extraction and scoring run end to end.

Run the entire suite for each checkpoint with no sample limit. Set `SKIML_BASE_URL` and `SKIML_API_KEY_FILE` (or `SKIML_API_KEY`) for the SKI-ML Gateway before running the judge-backed task. It uses the `weighted_alpaca_eval_gpt4.1` annotator selected by `alpaca_eval_v3::tulu`. Without that access, `LOCAL_INCLUDE_ALPACA_EVAL=0` runs the local tasks. That yields a partial suite.

~~~bash
OUTPUT_ROOT="$PWD/eval_outputs/full" bash scripts/paper.sh olmes full
OUTPUT_ROOT="$PWD/eval_outputs/k24-bos" bash scripts/paper.sh olmes k24-bos
# Matched anchor ablation
OUTPUT_ROOT="$PWD/eval_outputs/k24" bash scripts/paper.sh olmes k24
~~~

Look under each output root for `metrics-all.jsonl` and task predictions. The suite includes the two MMLU and two DROP task variants listed in Table 12. Table 14 reports eleven columns, with a single MMLU and a single DROP column. Use the [published per-task results](../results/table14-benchmarks.csv) when checking individual regressions. Averaging every emitted task or subtask would change the metric. The paper groups knowledge (MMLU, TruthfulQA, PopQA), reasoning (BBH, DROP), code (HumanEval, HumanEval+), math (GSM8K, MATH), and instruction following (IFEval, AlpacaEval).

## 4. Measure long-context cost · Tables 15–17

Run both presets on the same idle GPU with the same engine options. The default sweep uses batch size one, bf16, greedy fixed-length generation, prompt lengths 1K–128K, and 128 generated tokens per request. Each setting is measured five times. The runner allows the 128-token continuation beyond the longest prompt. Warm-ups precede the measurements. Use a single length and one repeat to check the runner.

~~~bash
BENCH_PREFILL_TOKEN_COUNTS=1024 BENCH_MEASURE_REPEATS=1 bash scripts/paper.sh bench k24-bos
~~~

For the full comparison:

~~~bash
bash scripts/paper.sh bench full
bash scripts/paper.sh bench k24-bos
~~~

The runner writes a JSONL record for each length and method (including `ttft_ms_runs` and `tpot_ms_runs`), CSV and mean/standard-deviation summaries beneath `benchmark_outputs/<preset>/`. The paper's TTFT is the time to the first token. TPOT measures time per subsequent token. Divide the Full latency by the SPEED latency for a speedup. For example, 22,898.60 / 17,199.90 = 1.33× at 128K. The paper's active KV includes the 128-token continuation. In vLLM output, `logical_active_kv_gib_estimate` counts the actual visible prompt positions and the fixed continuation at bf16 precision. This is a logical byte estimate. The engine reserves a larger block pool and its physical active-memory measurement is left empty. The [reference CSV](../results/tables15-17-efficiency.csv) includes the units and the latency standard deviations.

## 5. Repeat instruction tuning · Table 8

Training needs access to the gated Meta base and instruction tokenizer repositories. Authenticate with a Hugging Face account with access to both. The public inference checkpoints can be fetched directly. Preview the resolved training command on CPU before allocating resources.

~~~bash
DRY_RUN=1 bash scripts/paper.sh train k24-bos
DRY_RUN=1 bash scripts/paper.sh train full
~~~

Each base SFT job uses four H100-class GPUs, bf16, DeepSpeed ZeRO-3 and gradient checkpointing. The Open-Instruct mixer takes 20% of `allenai/tulu-3-sft-mixture` with seed 123. The paper reports 178,502 examples. Both presets use two epochs, a 4,096-token maximum, one example per GPU per microbatch, 32 accumulation steps (effective batch 128), a linear learning-rate schedule peaking at 5e-6, warm-up ratio 0.03, and zero weight decay. The [launcher](../scripts/paper.sh) pins the model, tokenizer and dataset revisions explicitly. Check the saved preprocessing counts and optimizer steps against the reference configuration when retraining.

~~~bash
# Submit each command in its own four-GPU allocation.
WANDB_MODE=online WANDB_RUN_ID=speed-paper-full bash scripts/paper.sh train full
WANDB_MODE=online WANDB_RUN_ID=speed-paper-k24-bos bash scripts/paper.sh train k24-bos
~~~

Training logs the output path and writes the checkpoint under `IT_models/` by default. W&B tracking is enabled in project `speed` and defaults to offline. Reuse the same W&B run ID when resuming the same training job. Feed the resulting checkpoint directory to `MODEL_DIR` for evaluation.

## 6. Reproduce the off-the-shelf LoRA study · Table 3

Use the [Zenodo download and checksum commands](../data/README.md). This experiment starts from Meta's instruction-tuned model and trains one epoch on 47,462 filtered DocQA examples. The initial pool contained 60,000 HotpotQA training candidates. The task adapter uses one GPU, batch size eight, rank 32, alpha 64, dropout 0.05 and learning rate 5e-6.

~~~bash
DRY_RUN=1 bash scripts/paper.sh adapt k24-bos
bash scripts/paper.sh adapt k24-bos
bash scripts/paper.sh adapt full
~~~

The training log prints the saved adapter under `TaskFT_models/`. Set `MODEL_DIR` to that actual saved directory when running each downstream evaluation. The default `downstream` action on an instruction-tuned checkpoint measures a different training lineage from Table 3.

~~~bash
# Set MODEL_DIR to the trained K=24 + BoS adapter directory first.
test -d "$MODEL_DIR" && DOWNSTREAM_DATASETS='hotpotqa triviaqa nq sniah' bash scripts/paper.sh downstream k24-bos
~~~

Use the full-depth adapter with the `full` preset for its comparison row. The downstream runner records EM and F1 for the QA datasets and exact match for synthetic needle retrieval. Appendix B specifies the sampled splits, prompt budgets and seeds. The [Table 3 reference CSV](../results/table3-docqa.csv) includes the unadapted instruction model and all five adapter rows.

## Reading the implementation

- The [Llama SPEED decoder](../vllm/vllm/model_executor/models/speed_llama.py) runs lower layers for all scheduled positions, gathers the selected positions at the cutoff, and runs upper layers only on those states.
- The [request metadata](../vllm/vllm/v1/speed.py) maps a token's original position to an upper-layer slot. The [GPU runner](../vllm/vllm/v1/worker/gpu_model_runner.py) supplies the original position to RoPE and the packed slot to the KV cache.
- The [OLMES task definitions](../olmes/oe_eval/configs/tasks.py), [data manifest](../data/public_dataset_manifest.json) and [paper](https://arxiv.org/html/2605.06105v1#A2) give the evaluation details and sources.

## Other paper analyses

The paper also reports the upper-layer attention ablation, a comparison with POP and SwiftKV at K=24, and layer-wise diagnostics from Full-IT. The paper-facing vLLM launcher covers the Full/SPEED cutoff sweep. The [benchmark source](../scripts/bench_speed_methods_1x3.py) retains the historical stage-aware baseline implementations, and the [diagnostic source](../scripts/tulu3dev_decode_layer_metrics.py) contains the original layer measurements. These secondary experiments have no end-to-end vLLM recipe in this release. See [Sections 5.1 and 5.3 and Appendices D–E](https://arxiv.org/html/2605.06105v1) for their reported conditions.
