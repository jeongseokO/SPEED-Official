import importlib.util
import json
import logging
import os
import sys
import traceback
from pathlib import Path

import torch
from lm_eval.api.model import TemplateLM

from oe_eval.models.eleuther_huggingface import HFLM_Verbose
from oe_eval.models.judge_models import APIJudgeModel, HFCausalJudgeModel
from oe_eval.models.litellm import LiteLLM
from oe_eval.models.vllm_speed import VLLM_Verbose
from oe_eval.utilities.remote_utils import cache_gs_folder, cache_s3_folder

logger = logging.getLogger()

SPEED_RUNTIME_TRIGGER_KEYS = (
    "speed_generate",
    "speed_layers",
    "speed_attn",
    "speed_system_prefill",
    "speed_user_prefill",
    "speed_replay_module",
    "speed_last_layer_module",
    "speed_replay_per_layers",
    "speed_no_upper_attn",
    "speed_see_past_assistant",
    "speed_seed_mode",
    "speed_upper_targets",
    "speed_context_anchor_stride",
    "speed_interleaved_anchor_stride",
    "speed_interleaved_anchor_token",
    "speed_interleaved_anchor_token_id",
    "speed_modeling_path",
    "force_custom_modeling",
)

SPEED_LOADER_KEYS = (
    "model_name",
    "tokenizer_name",
    "num_specials",
    "backbone_dir",
    "speed_modeling_path",
    "modeling_family",
    "dtype",
    "torch_dtype",
    "device",
    "device_map",
    "attn_impl",
    "attn_implementation",
    "_attn_implementation",
    "trust_remote_code",
    "cache_dir",
    "revision",
    "token",
    "local_files_only",
    "force_custom_modeling",
    "number_of_lora",
    "use_lora",
    "merge_on_cpu",
    "enable_thinking",
    "no_upper_attn",
    "speed_generate",
    "speed_layers",
    "speed_attn",
    "speed_system_prefill",
    "speed_user_prefill",
    "speed_replay_module",
    "speed_last_layer_module",
    "speed_replay_per_layers",
    "speed_no_upper_attn",
    "speed_see_past_assistant",
    "speed_seed_mode",
    "speed_upper_targets",
    "speed_context_anchor_stride",
    "speed_interleaved_anchor_stride",
    "speed_interleaved_anchor_token",
    "speed_interleaved_anchor_token_id",
)

SEGMENTGRAPH_LOADER_KEYS = (
    "segmentgraph_config",
    "segmentgraph_base_model_name_or_path",
    "tokenizer",
    "revision",
    "trust_remote_code",
    "dtype",
    "torch_dtype",
    "attn_impl",
    "attn_implementation",
    "_attn_implementation",
    "device",
    "device_map",
    "device_map_option",
    "cache_dir",
    "token",
    "local_files_only",
)


def _value_enabled(value) -> bool:
    if isinstance(value, bool):
        return value
    return value not in (None, "", 0)


def _should_use_speed_loader(model_type: str, model_load_config: dict) -> bool:
    if model_type != "hf":
        return False
    return any(_value_enabled(model_load_config.get(key)) for key in SPEED_RUNTIME_TRIGGER_KEYS)


def _load_speed_runtime_model(pretrained: str, model_load_config: dict):
    repo_root = Path(__file__).resolve().parents[3]
    infer_path = repo_root / "src" / "speed" / "speed_inference.py"
    if not infer_path.is_file():
        raise FileNotFoundError(f"SPEED runtime loader not found: {infer_path}")

    src_dir = repo_root / "src"
    src_dir_str = str(src_dir)
    if src_dir_str not in sys.path:
        sys.path.insert(0, src_dir_str)

    package_name = "speed"
    if package_name not in sys.modules:
        package_spec = importlib.util.spec_from_file_location(package_name, infer_path.parent / "__init__.py")
        if package_spec is None:
            raise RuntimeError(f"Failed to create SPEED package context for: {infer_path.parent}")
        package = importlib.util.module_from_spec(package_spec)
        package.__path__ = [str(infer_path.parent)]
        sys.modules[package_name] = package

    module_name = "speed.speed_inference_runtime"
    if module_name in sys.modules:
        module = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, infer_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load SPEED runtime loader: {infer_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    loader_kwargs = {}
    for key in SPEED_LOADER_KEYS:
        value = model_load_config.get(key)
        if value is not None:
            if key == "modeling_family":
                loader_kwargs["model_family"] = value
            else:
                loader_kwargs[key] = value
    if loader_kwargs.get("device_map") is None:
        device_map_option = model_load_config.get("device_map_option")
        if device_map_option is not None:
            loader_kwargs["device_map"] = device_map_option
        elif loader_kwargs.get("device") is None and torch.cuda.is_available():
            loader_kwargs["device_map"] = {"": "cuda"}

    return module.load_speed_model(pretrained, **loader_kwargs)


def _segmentgraph_torch_dtype(raw_dtype):
    value = str(raw_dtype or "auto").strip().lower()
    if value in {"", "auto"}:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if torch.cuda.is_available():
            return torch.float16
        return torch.float32
    if value in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16", "half", "torch.float16"}:
        return torch.float16
    if value in {"fp32", "float32", "full", "torch.float32"}:
        return torch.float32
    return raw_dtype


def _read_json_file(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_segmentgraph_model(adapter_dir: str, model_load_config: dict):
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = repo_root / "src"
    src_dir_str = str(src_dir)
    if src_dir_str not in sys.path:
        sys.path.insert(0, src_dir_str)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from speed_segmentgraph.modeling.configuration import SegmentGraphConfig
    from speed_segmentgraph.modeling.modeling_llama import SegmentGraphForCausalLM

    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"SegmentGraph adapter directory not found: {adapter_path}")

    config_arg = str(model_load_config.get("segmentgraph_config") or "").strip()
    config_path = Path(config_arg) if config_arg else adapter_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            "SegmentGraph config not found. Put config.json in the adapter directory or pass "
            "SEGMENTGRAPH_CONFIG=/path/to/config.yaml via eval_IT.sh."
        )
    cfg = SegmentGraphConfig.from_file(config_path)
    base_model = str(model_load_config.get("segmentgraph_base_model_name_or_path") or "").strip()
    if not base_model:
        base_model = str(getattr(cfg, "base_model_name_or_path", "") or "").strip()
    if not base_model:
        adapter_config = _read_json_file(adapter_path / "adapter_config.json")
        base_model = str(adapter_config.get("base_model_name_or_path") or "").strip()
    if not base_model:
        raise ValueError(
            "SegmentGraph base model is unknown. Set segmentgraph_base_model_name_or_path "
            "or include base_model_name_or_path in the SegmentGraph config."
        )
    cfg.base_model_name_or_path = base_model

    dtype = _segmentgraph_torch_dtype(model_load_config.get("torch_dtype") or model_load_config.get("dtype"))
    model_kwargs = {
        "revision": model_load_config.get("revision") or "main",
        "torch_dtype": dtype,
        "trust_remote_code": bool(model_load_config.get("trust_remote_code", False)),
    }
    cache_dir = model_load_config.get("cache_dir")
    if cache_dir:
        model_kwargs["cache_dir"] = cache_dir
    token = model_load_config.get("token")
    if token:
        model_kwargs["token"] = token
    if model_load_config.get("local_files_only") is not None:
        model_kwargs["local_files_only"] = bool(model_load_config.get("local_files_only"))
    attn_impl = (
        model_load_config.get("attn_implementation")
        or model_load_config.get("_attn_implementation")
        or model_load_config.get("attn_impl")
    )
    if attn_impl and str(attn_impl) != "auto":
        model_kwargs["attn_implementation"] = str(attn_impl)

    device = str(model_load_config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    device_map = model_load_config.get("device_map")
    if device_map is None:
        device_map = model_load_config.get("device_map_option")
    if device.startswith("cuda") and device_map not in (None, "", "none", "None"):
        model_kwargs["device_map"] = {"": device} if device_map == "auto" else device_map

    base = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if "device_map" not in model_kwargs:
        base.to(torch.device(device))
    segmentgraph = SegmentGraphForCausalLM(base, cfg)
    model = PeftModel.from_pretrained(segmentgraph, str(adapter_path), is_trainable=False)
    model.device = segmentgraph.device
    model.tie_weights = segmentgraph.tie_weights
    model.eval()

    tokenizer_ref = str(model_load_config.get("tokenizer") or "").strip()
    if not tokenizer_ref:
        tokenizer_ref = str(adapter_path) if (adapter_path / "tokenizer_config.json").is_file() else base_model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_ref,
        revision=model_load_config.get("revision") or "main",
        trust_remote_code=bool(model_load_config.get("trust_remote_code", False)),
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _resolve_model_path(model_path):
    if model_path is not None and isinstance(model_path, str):
        model_path = [model_path]
    if model_path is None or isinstance(model_path, str):
        return model_path

    chosen = None
    for path in model_path:
        if path.startswith("hf://"):
            chosen = path.replace("hf://", "")
            break
        if path.startswith("s3://"):
            cached = None
            try:
                cached = cache_s3_folder(path)
            except Exception as exc:
                logger.warning(f"Something went wrong downloading from S3 {path}: {exc}")
            if cached is not None:
                chosen = cached["local_dir"]
                break
        if path.startswith("gs://"):
            cached = None
            try:
                cached = cache_gs_folder(path)
            except Exception as exc:
                logger.warning(f"Something went wrong downloading from GS {path}: {exc}")
                print(traceback.format_exc())
            if cached is not None:
                chosen = cached["local_dir"]
                break
        if path.startswith("weka://"):
            candidate = path.replace("weka://", "/weka-mount/")
            if os.path.exists(candidate):
                chosen = candidate
                break
        if os.path.exists(path):
            chosen = path
            break

    return chosen or model_path[0]


def load_model(model_load_config: dict) -> TemplateLM:
    """Load the model."""
    model_path = _resolve_model_path(model_load_config.get("model_path"))
    pretrained = model_path or model_load_config["model"]
    model_type = model_load_config["model_type"]
    model_load_config_other = model_load_config.copy()
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    for key in [
        "chat_model",
        "chat_template",
        "custom_kwargs",
        "default_system_prompt_if_missing",
        "model",
        "model_path",
        "model_type",
        "metadata",
        "process_output",
    ]:
        model_load_config_other.pop(key, None)

    if model_type == "hf":
        model_class: TemplateLM = HFLM_Verbose
    elif model_type == "segmentgraph":
        model_class = HFLM_Verbose
    elif model_type == "litellm":
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "False"
        model_class = LiteLLM
    elif model_type == "vllm":
        model_class = VLLM_Verbose
    elif model_type == "vllm_loop":
        from speed.vllm_speed.loop_olmes import LoopVLLM
        model_class = LoopVLLM
    else:
        raise ValueError(
            f"Model type {model_type} not recognized. Release builds support hf, segmentgraph, litellm, vllm, and vllm_loop."
        )

    speed_tokenizer = None
    if model_type == "segmentgraph":
        model, tokenizer = _load_segmentgraph_model(pretrained, model_load_config_other)
        for key in SEGMENTGRAPH_LOADER_KEYS:
            model_load_config_other.pop(key, None)
        model_load_config_other["batch_size"] = 1
        return model_class(pretrained=model, tokenizer=tokenizer, **model_load_config_other)

    if _should_use_speed_loader(model_type, model_load_config_other):
        logger.info("Loading model with SPEED runtime loader")
        pretrained, speed_tokenizer = _load_speed_runtime_model(pretrained, model_load_config_other)
        for key in SPEED_LOADER_KEYS:
            model_load_config_other.pop(key, None)

    if speed_tokenizer is not None:
        return model_class(pretrained=pretrained, tokenizer=speed_tokenizer, **model_load_config_other)
    return model_class(pretrained=pretrained, **model_load_config_other)


def load_judge_model(model_load_config: dict):
    """Load the judge model."""
    model_name = _resolve_model_path(model_load_config.get("model_path")) or model_load_config["model"]
    if model_name is None:
        return None  # type: ignore
    model_type = model_load_config["model_type"]
    model_load_config_other = model_load_config.copy()
    for key in [
        "chat_model",
        "chat_template",
        "custom_kwargs",
        "default_system_prompt_if_missing",
        "model",
        "model_path",
        "model_type",
        "metadata",
        "process_output",
    ]:
        model_load_config_other.pop(key, None)
    if model_type == "hf":
        model_class = HFCausalJudgeModel
    elif model_type == "litellm":
        model_class = APIJudgeModel  # type: ignore
    else:
        raise ValueError(f"Judge model type {model_type} not recognized. Release builds support hf and litellm.")
    return model_class(model_name=model_name, **model_load_config_other)


def delete_model(model):
    if model is not None:
        del model
    torch.cuda.empty_cache()
    return None


def get_gpu_memory():
    output = []
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(device)
            output.append(f"GPU-{device}: {free / 1024**3:.2f} GB free of {total / 1024**3:.2f} GB")
    return "\n".join(output)
