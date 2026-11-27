import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
LOCAL_VLLM = ROOT / "vllm"
if str(LOCAL_VLLM) not in sys.path:
    sys.path.insert(0, str(LOCAL_VLLM))

from vllm.v1.kv_cache_interface import FullAttentionSpec, SpeedUpperFullAttentionSpec
from vllm.v1.speed import (
    SpeedBatchMetadata,
    SpeedRequestMetadata,
    speed_num_tokens_for_kv_group,
    speed_runtime_warmup_tokens,
)
from speed.vllm_speed.inference import (
    build_vllm_speed_batch,
    make_speed_hf_overrides,
    speed_vllm_architecture_from_config,
)
from speed.vllm_speed.downstream_eval import (
    _long_context_hf_overrides_from_config,
    _prepare_vllm_model_source,
    _resolve_vllm_model_source,
    _vllm_kwargs,
)


def _sampling_params(mask: list[bool], lower_k: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        extra_args={
            "speed": {
                "lower_k": lower_k,
                "position_mode": "compact",
                "upper_target_mask": mask,
            }
        }
    )


QWEN3_ASSISTANT_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class FakeQwen3Tokenizer:
    name_or_path = "Qwen/Qwen3-8B"
    chat_template = "qwen3 chat template with enable_thinking"
    unk_token_id = -1

    def apply_chat_template(self, messages, **kwargs):
        rendered = ""
        for idx, msg in enumerate(messages):
            rendered += f"<|im_start|>{msg['role']}\n"
            if msg["role"] == "assistant" and kwargs.get("enable_thinking") is False:
                rendered += "<think>\n\n</think>\n\n"
            rendered += str(msg.get("content", ""))
            if not (kwargs.get("continue_final_message") and idx == len(messages) - 1):
                rendered += "<|im_end|>\n"
        if kwargs.get("add_generation_prompt"):
            rendered += "<|im_start|>assistant\n"
            if kwargs.get("enable_thinking") is False:
                rendered += "<think>\n\n</think>\n\n"
            else:
                rendered += "<think>\n"
        return rendered

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        del add_special_tokens
        ids = [ord(ch) for ch in str(text)]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)


def _batch_metadata(
    upper_indices: list[int],
    *,
    num_model_tokens: int,
    all_model_tokens_selected: bool | None = None,
) -> SpeedBatchMetadata:
    num_upper_tokens = len(upper_indices)
    query_start = torch.tensor([0, num_upper_tokens], dtype=torch.int32)
    seq_lens = torch.tensor([num_upper_tokens], dtype=torch.int32)
    return SpeedBatchMetadata(
        upper_token_indices=torch.tensor(upper_indices, dtype=torch.long),
        upper_req_indices=torch.tensor([0], dtype=torch.long),
        upper_query_start_loc=query_start,
        upper_query_start_loc_cpu=query_start,
        upper_seq_lens=seq_lens,
        upper_seq_lens_cpu=seq_lens,
        upper_num_computed_tokens_cpu=torch.tensor([0], dtype=torch.int32),
        upper_num_prompt_tokens_cpu=seq_lens,
        upper_positions=torch.tensor(upper_indices, dtype=torch.long),
        upper_max_query_len=num_upper_tokens,
        upper_max_seq_len=num_upper_tokens,
        num_model_tokens=num_model_tokens,
        all_model_tokens_selected=all_model_tokens_selected,
    )


def test_speed_vllm_architecture_selects_qwen3() -> None:
    config = SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
    )

    assert speed_vllm_architecture_from_config(config) == "SpeedQwen3ForCausalLM"
    assert make_speed_hf_overrides(
        24,
        architecture=speed_vllm_architecture_from_config(config),
    ) == {
        "architectures": ["SpeedQwen3ForCausalLM"],
        "speed_lower_layers": 24,
    }


def test_speed_request_metadata_tracks_compact_positions() -> None:
    meta = SpeedRequestMetadata.from_sampling_params(
        _sampling_params([True, False, True, False, True]),
        prompt_len=5,
    )

    assert meta is not None
    assert meta.upper_target_indices == (0, 2, 4)
    assert meta.upper_prefix_counts == (0, 1, 1, 2, 2, 3)
    assert meta.compact_len_for_num_tokens(0) == 0
    assert meta.compact_len_for_num_tokens(2) == 1
    assert meta.compact_len_for_num_tokens(5) == 3
    assert meta.compact_len_for_num_tokens(7) == 5
    assert meta.compact_position_for_full_position(1) is None
    assert meta.compact_position_for_full_position(4) == 2
    assert meta.compact_position_for_full_position(6) == 4


def test_build_vllm_speed_batch_treats_forced_prefix_as_assistant_prefill() -> None:
    tokenizer = FakeQwen3Tokenizer()
    assistant_prefix = "The correct answer is "

    prompts, sampling_params, encodings = build_vllm_speed_batch(
        tokenizer,
        [[{"role": "user", "content": "Pick A or B."}]],
        lower_k=21,
        assistant_prefix=assistant_prefix,
    )

    enc = encodings[0]
    expected_suffix = f"{QWEN3_ASSISTANT_HEADER}{assistant_prefix}"
    assert prompts[0]["prompt"] == enc.text
    assert prompts[0]["prompt_token_ids"] == enc.input_ids.tolist()
    assert enc.text.endswith(expected_suffix)
    assert enc.input_ids[enc.assistant_start :].tolist() == [
        ord(ch) for ch in expected_suffix
    ]
    assert bool(enc.upper_target_mask[enc.assistant_start :].all().item())

    speed_args = sampling_params[0].extra_args["speed"]
    mask = speed_args["upper_target_mask"]
    assert speed_args["lower_k"] == 21
    assert mask == [bool(x) for x in enc.upper_target_mask.tolist()]
    assert mask[-1] is True

    meta = SpeedRequestMetadata.from_sampling_params(
        sampling_params[0],
        prompt_len=int(enc.input_ids.numel()),
    )
    assert meta is not None
    assert meta.upper_target_indices[-1] == int(enc.input_ids.numel()) - 1


def test_speed_selected_range_skips_lower_only_prompt_tokens() -> None:
    meta = SpeedRequestMetadata.from_sampling_params(
        _sampling_params([True, False, True, False, True]),
        prompt_len=5,
    )

    assert meta is not None
    assert meta.selected_range(start_pos=1, num_tokens=3) == ((1,), (1,))
    assert meta.selected_range(start_pos=3, num_tokens=5) == (
        (1, 2, 3, 4),
        (2, 3, 4, 5),
    )
    assert meta.selected_range(start_pos=5, num_tokens=2) == ((0, 1), (3, 4))


def test_speed_metadata_requires_final_prompt_token_for_logits() -> None:
    with pytest.raises(ValueError, match="final prompt token"):
        SpeedRequestMetadata.from_sampling_params(
            _sampling_params([True, False, True, False]),
            prompt_len=4,
        )


def test_speed_upper_kv_group_uses_compact_token_count() -> None:
    meta = SpeedRequestMetadata.from_sampling_params(
        _sampling_params([True, False, True, False, True]),
        prompt_len=5,
    )
    request = SimpleNamespace(speed_metadata=meta)
    full_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )
    speed_upper_spec = SpeedUpperFullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )

    assert speed_num_tokens_for_kv_group(request, full_spec, 7) == 7
    assert speed_num_tokens_for_kv_group(request, speed_upper_spec, 7) == 5


def test_speed_batch_metadata_fast_path_requires_matching_model_tokens() -> None:
    meta = _batch_metadata([0, 1, 2], num_model_tokens=3)
    assert meta.selects_all_model_tokens(3)
    assert not meta.selects_all_model_tokens(4)

    sparse_meta = _batch_metadata(
        [0, 2, 4],
        num_model_tokens=5,
        all_model_tokens_selected=False,
    )
    assert not sparse_meta.selects_all_model_tokens(5)


def test_speed_qwen3_fast_path_uses_compact_upper_positions(monkeypatch) -> None:
    import vllm.model_executor.models.speed_qwen3 as speed_qwen3

    class FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.positions = None

        def forward(self, positions, hidden_states, residual=None):
            self.positions = positions.detach().cpu().tolist()
            return hidden_states + 1, residual

    class FakeNorm(torch.nn.Module):
        def forward(self, hidden_states, residual=None):
            return hidden_states, residual

    fake_pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(speed_qwen3, "get_pp_group", lambda: fake_pp)

    model = object.__new__(speed_qwen3.SpeedQwen3Model)
    torch.nn.Module.__init__(model)
    lower_layer = FakeLayer()
    upper_layer = FakeLayer()
    model.layers = torch.nn.ModuleList([lower_layer, upper_layer])
    model.norm = FakeNorm()
    model.speed_lower_k = 1
    model.embed_input_ids = lambda input_ids: torch.zeros(
        (2, 4), dtype=torch.float32
    )

    meta = _batch_metadata([0, 1], num_model_tokens=2, all_model_tokens_selected=True)
    meta.upper_positions = torch.tensor([3, 4], dtype=torch.long)

    model.forward(
        torch.tensor([10, 11], dtype=torch.long),
        torch.tensor([100, 101], dtype=torch.long),
        speed_metadata=meta,
    )

    assert lower_layer.positions == [100, 101]
    assert upper_layer.positions == [3, 4]


def test_gpu_runner_builds_compact_upper_positions_for_sparse_prefill() -> None:
    source = (ROOT / "vllm/vllm/v1/worker/gpu_model_runner.py").read_text(
        encoding="utf-8"
    )

    assert "upper_positions = upper_cache_positions_tensor" in source
    assert "upper_positions=self._speed_decode_positions[:num_reqs]" in source


def test_speed_runtime_warmup_tokens_respects_env_and_bounds(monkeypatch) -> None:
    monkeypatch.delenv("SPEED_VLLM_WARMUP_TOKENS", raising=False)
    assert speed_runtime_warmup_tokens(4096) == 1024
    assert speed_runtime_warmup_tokens(16) == 16
    assert speed_runtime_warmup_tokens(0) == 0

    monkeypatch.setenv("SPEED_VLLM_WARMUP_TOKENS", "2048")
    assert speed_runtime_warmup_tokens(4096) == 2048
    assert speed_runtime_warmup_tokens(32) == 32

    monkeypatch.setenv("SPEED_VLLM_WARMUP_TOKENS", "1")
    assert speed_runtime_warmup_tokens(4096) == 2

    monkeypatch.setenv("SPEED_VLLM_WARMUP_TOKENS", "invalid")
    assert speed_runtime_warmup_tokens(4096) == 1024


def test_vllm_downstream_merges_peft_adapter_before_vllm(tmp_path, monkeypatch) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"")
    (adapter_dir / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "Qwen/Qwen3-8B", "r": 32}',
        encoding="utf-8",
    )

    def fake_merge(args, base_ref, found_adapter_dir):
        assert base_ref == "Qwen/Qwen3-8B"
        assert found_adapter_dir == adapter_dir
        return str(tmp_path / "merged")

    monkeypatch.setattr(
        "speed.vllm_speed.downstream_eval._ensure_vllm_merged_peft_model",
        fake_merge,
    )

    model_src, lora_dir, lora_rank, merged_from = _prepare_vllm_model_source(
        SimpleNamespace(model_name="fallback-base", backbone_dir=None),
        adapter_dir,
    )

    assert model_src == str(tmp_path / "merged")
    assert lora_dir is None
    assert lora_rank is None
    assert merged_from == adapter_dir

    kwargs = _vllm_kwargs(
        SimpleNamespace(),
        model_src,
        str(adapter_dir),
        {"architectures": ["SpeedQwen3ForCausalLM"], "speed_lower_layers": 24},
        lora_rank=32,
    )

    assert kwargs["model"] == str(tmp_path / "merged")
    assert "enable_lora" not in kwargs
    assert "max_loras" not in kwargs
    assert "max_lora_rank" not in kwargs


def test_vllm_downstream_prefers_backbone_json_for_adapter(tmp_path) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.bin").write_bytes(b"")
    (adapter_dir / "backbone.json").write_text(
        '{"backbone": "local-base"}',
        encoding="utf-8",
    )
    (adapter_dir / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "Qwen/Qwen3-8B", "r": 8}',
        encoding="utf-8",
    )

    model_src, lora_dir, lora_rank = _resolve_vllm_model_source(
        SimpleNamespace(model_name="fallback-base", backbone_dir=None),
        adapter_dir,
    )

    assert model_src == "local-base"
    assert lora_dir == adapter_dir
    assert lora_rank == 8


def test_vllm_long_context_overrides_qwen3_rope() -> None:
    config = SimpleNamespace(
        model_type="qwen3",
        max_position_embeddings=40960,
        rope_theta=1000000,
        rope_parameters=None,
        rope_scaling=None,
    )

    overrides = _long_context_hf_overrides_from_config(config, 131072)

    assert overrides["max_position_embeddings"] == 131072
    assert overrides["model_max_length"] == 131072
    assert overrides["rope_parameters"] == {
        "rope_type": "yarn",
        "factor": 3.2,
        "original_max_position_embeddings": 40960,
        "rope_theta": 1000000,
    }


@pytest.mark.parametrize("mode,expected_rope", [("share", [0, 5, 6, 7]), ("compact", [0, 1, 2, 3])])
def test_chunked_prefill_and_decode_positions(mode, expected_rope):
    params = _sampling_params([True, False, False, False, False, True])
    params.extra_args["speed"]["position_mode"] = mode
    metadata = SpeedRequestMetadata.from_sampling_params(params, 6)
    slots, positions = [], []
    for start, length in [(0, 2), (2, 2), (4, 2), (6, 1), (7, 1)]:
        offsets, compact = metadata.selected_range(start, length)
        for offset, slot in zip(offsets, compact):
            slots.append(slot)
            positions.append(metadata.rope_position(start + offset, slot))
    assert slots == [0, 1, 2, 3]
    assert positions == expected_rope


def test_unknown_position_mode_fails():
    params = _sampling_params([True, True])
    params.extra_args["speed"]["position_mode"] = "missing"
    with pytest.raises(ValueError, match="position_mode"):
        SpeedRequestMetadata.from_sampling_params(params, 2)
