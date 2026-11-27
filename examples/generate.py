"""Inspect a paper checkpoint's prompt mask on CPU, or generate one answer using vLLM."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--lower-k", type=int, default=24)
    parser.add_argument("--anchor", choices=("bos", "none"), default="bos")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--full", action="store_true", help="Run the ordinary full-depth model")
    parser.add_argument("--prompt", default="The observatory opens on Tuesday. On which day does the observatory open?")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from speed.speed_inference import encode_speed_chat

    model = str(args.model.resolve())
    tokenizer = AutoTokenizer.from_pretrained(model)
    messages = [{"role": "user", "content": args.prompt}]
    targets = ("bos", "assistant") if args.anchor == "bos" else ("assistant",)
    enc = encode_speed_chat(tokenizer, messages, speed_upper_targets=targets)
    ids = enc.input_ids.tolist()
    kept = list(range(len(ids))) if args.full else enc.upper_target_mask.nonzero().flatten().tolist()
    print(json.dumps({"input_tokens": len(ids), "assistant_seed_start": enc.assistant_start,
                      "full_depth_input_positions": kept, "upper_position_ids": kept}))
    if args.inspect:
        return

    from vllm import LLM, SamplingParams
    from speed.vllm_speed.inference import (
        make_speed_sampling_params, prepare_vllm_tokenizer_and_hf_overrides, register_vllm_speed_models,
    )

    architecture = "LlamaForCausalLM" if args.full else "SpeedLlamaForCausalLM"
    if not args.full:
        register_vllm_speed_models()
    _, tokenizer_path, overrides = prepare_vllm_tokenizer_and_hf_overrides(
        tokenizer, model, architecture=architecture, lower_k=None if args.full else args.lower_k,
        allow_download=False,
    )
    engine = LLM(
        model=model, tokenizer=tokenizer_path, hf_overrides=overrides,
        dtype="bfloat16", max_model_len=len(ids) + args.max_new_tokens,
        max_num_seqs=1, enable_prefix_caching=False, enforce_eager=True,
        enable_chunked_prefill=False, gpu_memory_utilization=0.8,
    )
    # The Full-IT tokenizer and its generation config can use different EOS
    # IDs. Honor Llama's chat end-of-turn marker on both sides of the comparison.
    end_of_turn = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    options = dict(temperature=0.0, max_tokens=args.max_new_tokens, seed=1234,
                   stop_token_ids=[end_of_turn])
    if args.full:
        sampling = SamplingParams(**options)
    else:
        sampling = make_speed_sampling_params(
            enc, lower_k=args.lower_k, position_mode="share", **options,
        )
    result = engine.generate([{"prompt_token_ids": ids}], [sampling], use_tqdm=False)[0].outputs[0]
    print(json.dumps({"answer": result.text, "output_ids": list(result.token_ids)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
