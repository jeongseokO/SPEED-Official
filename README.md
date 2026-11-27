# SPEED · Shallow Prefill, Deep Decoding

Official implementation of **Shallow Prefill, Deep Decoding: Efficient Long-Context Inference via Layer-Asymmetric KV Visibility**, by Jungsuk Oh, Hyeseo Jeon, Hyunjune Ji, Kyongmin Kong and Jay-Yoon Lee.

[Paper](https://arxiv.org/abs/2605.06105) · [Project page](https://jeongseoko.github.io/research/speed/) · [한국어](https://jeongseoko.github.io/ko/research/speed/) · [Model weights](https://huggingface.co/collections/jeongseokoh/speed-697db36e3a7ac256b25a7edd) · [Reproduction guide](docs/reproduction.md) · [Training data](https://zenodo.org/records/20057920)

SPEED controls which layers can see a long prompt while a decoder writes its answer. In the main Llama-3.1-8B configuration, layers 1–24 process and cache the full prompt. Layers 25–32 receive only the beginning-of-sequence (BoS) anchor from the prompt side. Every answer token runs through all 32 layers. Its lower-layer queries read the full preceding context, and its upper-layer queries read BoS and the answer so far. Every token retains its original sequence position for rotary position encoding (RoPE).

## Try the released model

Start with this CPU example. It downloads the tokenizer and prints exactly which input positions reach the upper layers. Python 3.12 and Git are sufficient for this route.

~~~bash
git clone --branch v1.0.0 --depth 1 https://github.com/jeongseokO/SPEED-Official.git
cd SPEED-Official
python3.12 -m venv .venv-inspect
source .venv-inspect/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install transformers==4.57.6 huggingface-hub==0.36.2
bash scripts/paper.sh inspect k24-bos
deactivate
~~~

For generation, build the bundled vLLM runtime on Linux with Conda, a CUDA-compatible C++ compiler and a CUDA 12.9-capable NVIDIA driver. The first setup compiles native extensions. Run the demo on an allocated GPU. The example uses greedy decoding, batch size one and the pinned public weights.

~~~bash
bash scripts/setup_env.sh
conda activate speed
bash scripts/paper.sh demo k24-bos --prompt "The observatory opens on Tuesday. When does it open?"
~~~

On Slurm, submit from the repository root after activating the environment.

~~~bash
sbatch harness/commands/gpu_smoke.sbatch k24-bos
~~~

Use the `full` preset for the matching Full-IT baseline. The release also includes `k16`, `k20`, `k24` and `k28`, each with an optional `-bos` suffix. The [checkpoint manifest](configs/checkpoints.json) pins a separate set of instruction-tuned weights for each preset.

## Paper results

The quality column is the paper’s macro-average over eleven general-capability benchmarks. The timing study used one RTX PRO 6000 Blackwell GPU, a 131,072-token prompt, a fixed 128-token continuation and five repeats. The values below are transcribed from Tables 2 and 15–17.

| Configuration | Quality | First token (ms) | Per output token (ms) | Active KV (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Full-IT | 51.4 | 22,898.60 | 46.96 | 16.016 |
| SPEED-24 + BoS | 51.2 | 17,199.90 | 38.64 | 12.016 |

At K=24, the first token arrived 5.70 seconds earlier (1.33× speedup). Each subsequent token took 8.32 ms less (1.22×), and active KV fell by 4.00 GiB (25%). Prompt length affects the result. At 1K, time per output token was 24.05 ms for Full and 24.15 ms for SPEED-24. Keeping BoS at K=24 raised the quality average from 49.1 to 51.2.

[All nine quality rows](results/table2-quality.csv) · [Per-benchmark scores](results/table14-benchmarks.csv) · [Every measured length and cutoff](results/tables15-17-efficiency.csv)

## Reproduce a specific experiment

- **Instruction tuning and quality, Tables 2 and 14.** Start from the released checkpoints for evaluation, or train Llama-3.1-8B Base on the pinned Tülu mixture. The guide covers the dataset revision, seed, matched baseline and task identifiers.
- **Long-context efficiency, Tables 15–17.** Run the full-depth and SPEED sweeps on the same GPU using the supplied fixed-length protocol. The runner writes per-repeat measurements and a mean/standard-deviation summary.
- **Off-the-shelf adaptation, Table 3.** Start from Llama-3.1-8B-Instruct and train a LoRA adapter on the released filtered HotpotQA data. Evaluate the resulting adapter at its training cutoff.

[Commands, expected outputs and measurement conditions](docs/reproduction.md)

## Implementation

- [Training](open-instruct/open_instruct/finetune.py) and [Llama model](src/speed/modeling/modeling_speed_llama.py) apply the layer cutoff during supervised fine-tuning.
- [Prompt encoding](src/speed/speed_inference.py) maps chat-template roles to the upper-layer visibility mask.
- [vLLM request metadata](vllm/vllm/v1/speed.py), [GPU model runner](vllm/vllm/v1/worker/gpu_model_runner.py) and [Llama attention](vllm/vllm/model_executor/models/speed_llama.py) implement lower-only prefill and packed upper-layer KV.
- [OLMES integration](olmes/oe_eval/models/vllm_speed.py) handles generation and continuation likelihoods for the benchmark tasks.

## Citation and licensing

~~~bibtex
@article{oh2026shallow,
  title   = {Shallow Prefill, Deep Decoding: Efficient Long-Context Inference via Layer-Asymmetric KV Visibility},
  author  = {Oh, Jungsuk and Jeon, Hyeseo and Ji, Hyunjune and Kong, Kyongmin and Lee, Jay-Yoon},
  journal = {arXiv preprint arXiv:2605.06105},
  year    = {2026}
}
~~~

The SPEED code is distributed under [Apache-2.0](LICENSE). The bundled [vLLM](vllm/LICENSE), [OLMES](olmes/LICENSE), [Open-Instruct](open-instruct/LICENSE) and [LongBench](LongBench/LICENSE) components retain their licenses. The Llama weights and datasets are distributed under the terms of their respective releases.
