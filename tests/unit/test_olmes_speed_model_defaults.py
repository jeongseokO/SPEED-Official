import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
OLMES = ROOT / "olmes"
if str(OLMES) not in sys.path:
    sys.path.insert(0, str(OLMES))
LOCAL_VLLM = ROOT / "vllm"
if str(LOCAL_VLLM) not in sys.path:
    sys.path.insert(0, str(LOCAL_VLLM))

from oe_eval.default_configs import MODEL_DEFAULTS
from oe_eval.utils import hash_dict


def test_olmes_model_hash_accepts_speed_vllm_args() -> None:
    model_config = {
        "model": "/tmp/model",
        "model_type": "vllm",
        "max_length": 4096,
        "trust_remote_code": True,
        "process_output": "r1_style",
        "attn_impl": "sdpa",
        "attn_implementation": "sdpa",
        "_attn_implementation": "sdpa",
        "default_system_prompt_if_missing": "You are a helpful assistant.",
        "chat_template": None,
        "add_bos_token": True,
        "modeling_family": "qwen3",
        "speed_modeling_path": "/tmp/modeling_speed_qwen3.py",
        "force_custom_modeling": True,
        "speed_generate": True,
        "speed_seed_mode": "prefill_header",
        "speed_layers": 24,
        "speed_attn": "causal",
        "speed_upper_targets": ["bos", "assistant"],
        "lower_upper_position": "compact",
        "speed_replay_module": "none",
        "speed_last_layer_module": "none",
        "speed_replay_per_layers": -1,
        "inference_engine": "vllm",
        "vllm_batch_size": 0,
        "vllm_tensor_parallel_size": 1,
        "vllm_gpu_memory_utilization": 0.95,
        "vllm_max_num_batched_tokens": 0,
        "vllm_max_model_len": 0,
        "vllm_dtype": "auto",
        "vllm_optimization_profile": "safe",
        "vllm_enforce_eager": True,
        "vllm_enable_chunked_prefill": True,
        "vllm_use_installed": False,
    }

    hashed = hash_dict(model_config, MODEL_DEFAULTS)

    assert hashed["hash"]
    assert hashed["non_default"]["speed_upper_targets"] == ["bos", "assistant"]
    assert hashed["non_default"]["inference_engine"] == "vllm"


def test_olmes_hf_speed_loader_maps_modeling_family_alias(monkeypatch) -> None:
    from oe_eval.utilities.model_utils import _load_speed_runtime_model

    calls = {}

    def fake_load_speed_model(pretrained, **kwargs):
        calls["pretrained"] = pretrained
        calls["kwargs"] = dict(kwargs)
        return object(), "tokenizer"

    monkeypatch.setitem(
        sys.modules,
        "speed.speed_inference_runtime",
        SimpleNamespace(load_speed_model=fake_load_speed_model),
    )

    _load_speed_runtime_model(
        "/tmp/model",
        {
            "device_map_option": "auto",
            "modeling_family": "qwen3",
            "speed_modeling_path": "/tmp/modeling_speed_qwen3.py",
            "speed_generate": True,
        },
    )

    assert calls["pretrained"] == "/tmp/model"
    assert calls["kwargs"]["device_map"] == "auto"
    assert calls["kwargs"]["model_family"] == "qwen3"
    assert "modeling_family" not in calls["kwargs"]


def test_olmes_hf_speed_loader_defaults_to_cuda_device_map(monkeypatch) -> None:
    from oe_eval.utilities import model_utils

    calls = {}

    def fake_load_speed_model(pretrained, **kwargs):
        calls["pretrained"] = pretrained
        calls["kwargs"] = dict(kwargs)
        return object(), "tokenizer"

    monkeypatch.setattr(model_utils.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "speed.speed_inference_runtime",
        SimpleNamespace(load_speed_model=fake_load_speed_model),
    )

    model_utils._load_speed_runtime_model("/tmp/model", {"speed_generate": True})

    assert calls["pretrained"] == "/tmp/model"
    assert calls["kwargs"]["device_map"] == {"": "cuda"}


def test_olmes_vllm_model_satisfies_lm_interface() -> None:
    from oe_eval.models.vllm_speed import VLLM_Verbose

    assert VLLM_Verbose.__abstractmethods__ == frozenset()


def test_olmes_vllm_model_uses_lm_rank_storage() -> None:
    from oe_eval.models.vllm_speed import VLLM_Verbose

    source = inspect.getsource(VLLM_Verbose.__init__)

    assert "self.rank =" not in source
    assert "self.world_size =" not in source


def test_olmes_vllm_batch_size_zero_means_auto() -> None:
    from oe_eval.models.vllm_speed import VLLM_Verbose, _resolve_request_batch_size

    model = object.__new__(VLLM_Verbose)
    model.batch_size = _resolve_request_batch_size(batch_size=1, vllm_batch_size=0)

    batches = list(model._request_batches([1, 2, 3]))

    assert model.batch_size == sys.maxsize
    assert batches == [(0, [1, 2, 3])]


def test_olmes_vllm_adds_atomic_special_stop_token_ids() -> None:
    from oe_eval.models.vllm_speed import VLLM_Verbose

    class FakeTokenizer:
        all_special_ids = [1, 3, 107]
        unk_token_id = 3

        @staticmethod
        def encode(text, add_special_tokens=False):
            assert add_special_tokens is False
            return {
                "<end_of_turn>": [107],
                "Question:": [9413, 235292],
            }[text]

    model = object.__new__(VLLM_Verbose)
    model.eot_token_id = 1
    model.tokenizer = FakeTokenizer()

    sampling_kwargs = model._sampling_kwargs(
        {"max_gen_toks": 32},
        ["Question:", "<end_of_turn>"],
    )

    assert sampling_kwargs["stop"] == ["Question:", "<end_of_turn>"]
    assert sampling_kwargs["stop_token_ids"] == [1, 107]


def test_olmes_vllm_generate_queues_batches(monkeypatch) -> None:
    from oe_eval.components.requests import GenerateUntilRequest
    from oe_eval.models.vllm_speed import VLLM_Verbose

    calls = []

    class FakeModel:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            calls.append((list(prompts), list(sampling_params), use_tqdm))
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text=prompt["prompt"],
                            token_ids=[idx],
                            logprobs=None,
                        )
                    ]
                )
                for idx, prompt in enumerate(prompts)
            ]

    def fake_sampling_kwargs(self, raw_kwargs, stop_sequences):
        return {"max_tokens": 1}

    def fake_context_prompt(self, context, kwargs, sampling_kwargs):
        return {"prompt": context}, SimpleNamespace(**sampling_kwargs)

    monkeypatch.setattr(VLLM_Verbose, "_sampling_kwargs", fake_sampling_kwargs)
    monkeypatch.setattr(VLLM_Verbose, "_context_prompt", fake_context_prompt)

    model = object.__new__(VLLM_Verbose)
    model.batch_size = 3
    model.model = FakeModel()

    requests = [
        GenerateUntilRequest(context=f"prompt-{idx}", stop_sequences=[], generation_kwargs={})
        for idx in range(5)
    ]
    results = model.generate_until_verbose(requests, disable_tqdm=True)

    assert [len(call[0]) for call in calls] == [3, 2]
    assert [result["continuation"] for result in results] == [
        "prompt-0",
        "prompt-1",
        "prompt-2",
        "prompt-3",
        "prompt-4",
    ]


def test_olmes_vllm_speed_raw_prompt_preserves_vanilla_tokenization(monkeypatch) -> None:
    from oe_eval.models.vllm_speed import VLLM_Verbose
    from speed.vllm_speed import inference

    class FakeTokenizer:
        bos_token = "<bos>"
        bos_token_id = 10

        def __init__(self):
            self.encoded_texts = []

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            self.encoded_texts.append(text)
            return list(range(10, 10 + len(text)))

    captured = {}

    def fake_make_speed_sampling_params(
        encoding,
        *,
        lower_k,
        position_mode,
        **sampling_kwargs,
    ):
        captured["encoding"] = encoding
        captured["lower_k"] = lower_k
        captured["position_mode"] = position_mode
        captured["sampling_kwargs"] = sampling_kwargs
        return SimpleNamespace()

    monkeypatch.setattr(
        inference,
        "make_speed_sampling_params",
        fake_make_speed_sampling_params,
    )

    model = object.__new__(VLLM_Verbose)
    model.tokenizer = FakeTokenizer()
    model.add_bos_token = True
    model._max_length = 64
    model._speed_mode = True
    model._speed_layers = 24
    model._speed_upper_targets = ("bos", "assistant")
    model._position_mode = "compact"

    expected_ids = model.tok_encode("raw ruler prompt", left_truncate_len=14)
    model.tokenizer.encoded_texts.clear()
    prompt, _sampling_params = model._context_prompt(
        "raw ruler prompt",
        {},
        {"max_tokens": 50, "temperature": 0.0},
    )

    assert model.tokenizer.encoded_texts == ["<bos>raw ruler prompt"]
    assert prompt == {"prompt_token_ids": expected_ids}
    assert captured["encoding"].input_ids.tolist() == expected_ids
    expected_mask = [False] * len(expected_ids)
    # Left truncation removed BoS. Only the final generation seed survives.
    expected_mask[-1] = True
    assert captured["encoding"].upper_target_mask.tolist() == expected_mask
    assert captured["encoding"].assistant_start == len(expected_ids) - 1
    assert captured["lower_k"] == 24
    assert captured["position_mode"] == "compact"
    assert captured["sampling_kwargs"] == {
        "max_tokens": 50,
        "temperature": 0.0,
    }


def test_olmes_vllm_speed_loglikelihood_scores_single_token_with_prompt_logprobs(
    monkeypatch,
) -> None:
    from oe_eval.components.requests import LoglikelihoodRequest
    from oe_eval.models.vllm_speed import VLLM_Verbose

    calls = []

    class FakeModel:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            calls.append((list(prompts), list(sampling_params), use_tqdm))
            return [
                SimpleNamespace(
                    prompt_logprobs=[
                        None,
                        {102: SimpleNamespace(logprob=-0.2)},
                        {
                            201: SimpleNamespace(logprob=-3.5),
                            999: SimpleNamespace(logprob=-0.1),
                        },
                    ],
                    outputs=[
                        SimpleNamespace(
                            token_ids=[999],
                            logprobs=None,
                        )
                    ],
                )
            ]

    def fake_encode(self, context, continuation, prompt_messages=None, assistant_prefix=None):
        return [101, 102, 201], [201], [True, False, True]

    monkeypatch.setattr(VLLM_Verbose, "_encode_context_continuation", fake_encode)

    model = object.__new__(VLLM_Verbose)
    model.batch_size = sys.maxsize
    model.model = FakeModel()
    model._max_length = 16
    model._speed_mode = True
    model._speed_layers = 21
    model._position_mode = "compact"

    results = model.loglikelihood_verbose(
        [LoglikelihoodRequest(context="question", continuation=" A")],
        disable_tqdm=True,
    )

    prompts, params, use_tqdm = calls[0]
    assert prompts == [{"prompt_token_ids": [101, 102, 201]}]
    assert use_tqdm is False
    assert params[0].prompt_logprobs == 1
    assert params[0].logprob_token_ids == [201]
    assert params[0].extra_args["speed"]["upper_target_mask"] == [True, True, True]
    assert results == [
        {
            "sum_logits": -3.5,
            "num_tokens": 1,
            "num_tokens_all": 3,
            "is_greedy": False,
        }
    ]


def test_olmes_vllm_speed_loglikelihood_scores_multi_token_with_prompt_logprobs(
    monkeypatch,
) -> None:
    from oe_eval.components.requests import LoglikelihoodRequest
    from oe_eval.models.vllm_speed import VLLM_Verbose

    calls = []

    class FakeModel:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            calls.append((list(prompts), list(sampling_params), use_tqdm))
            return [
                SimpleNamespace(
                    prompt_logprobs=[
                        None,
                        {102: SimpleNamespace(logprob=-0.2)},
                        {
                            201: SimpleNamespace(logprob=-0.3),
                            999: SimpleNamespace(logprob=-2.0),
                        },
                        {
                            202: SimpleNamespace(logprob=-0.4),
                            999: SimpleNamespace(logprob=-3.0),
                        },
                    ],
                    outputs=[SimpleNamespace(token_ids=[999], logprobs=None)],
                )
            ]

    def fake_encode(self, context, continuation, prompt_messages=None, assistant_prefix=None):
        return [101, 102, 201, 202], [201, 202], [False, False, True, True]

    monkeypatch.setattr(VLLM_Verbose, "_encode_context_continuation", fake_encode)

    model = object.__new__(VLLM_Verbose)
    model.batch_size = sys.maxsize
    model.model = FakeModel()
    model._max_length = 16
    model._speed_mode = True
    model._speed_layers = 21
    model._position_mode = "compact"

    results = model.loglikelihood_verbose(
        [LoglikelihoodRequest(context="question", continuation=" answer")],
        disable_tqdm=True,
    )

    prompts, params, use_tqdm = calls[0]
    assert prompts == [{"prompt_token_ids": [101, 102, 201, 202]}]
    assert use_tqdm is False
    assert params[0].prompt_logprobs == 1
    assert params[0].logprob_token_ids == [201, 202]
    assert params[0].extra_args["speed"]["upper_target_mask"] == [
        False,
        True,
        True,
        True,
    ]
    assert results == [
        {
            "sum_logits": -0.7,
            "num_tokens": 2,
            "num_tokens_all": 4,
            "is_greedy": True,
        }
    ]


def test_olmes_untruncated_prompt_shares_remaining_context_with_generation():
    from oe_eval.models.vllm_speed import VLLM_Verbose

    model = object.__new__(VLLM_Verbose)
    model._max_length = 12
    model._speed_mode = False
    model.tok_encode = lambda text: [1, 2, 3, 4, 5]
    prompt, params = model._context_prompt("test", {"truncate_context": False}, {"max_tokens": 8192})
    assert prompt["prompt_token_ids"] == [1, 2, 3, 4, 5]
    assert params.max_tokens == 7
