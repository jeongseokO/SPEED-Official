#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from transformers import AutoConfig, GenerationConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

# This module is kept as the packaging helper used by open-instruct/finetune.py.
# Public training entrypoints are the shell scripts in scripts/.
PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent

DEFAULT_MODELING_PATHS = {
    "llama": [PACKAGE_ROOT / "modeling" / "modeling_speed_llama.py"],
    "qwen3": [PACKAGE_ROOT / "modeling" / "modeling_speed_qwen3.py"],
    "mistral": [PACKAGE_ROOT / "modeling" / "modeling_speed_mistral.py"],
    "ministral3": [PACKAGE_ROOT / "modeling" / "modeling_speed_ministral3.py"],
    "mistral3": [PACKAGE_ROOT / "modeling" / "modeling_speed_mistral3.py"],
}

MODEL_CLASS_BY_FAMILY = {
    "llama": "LlamaForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "mistral": "MistralForCausalLM",
    "ministral3": "Ministral3ForCausalLM",
    "mistral3": MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["mistral3"],
}

FAMILY_DISPLAY_NAME = {
    "llama": "Llama",
    "qwen3": "Qwen3",
    "mistral": "Mistral",
    "ministral3": "Ministral3",
    "mistral3": "Mistral3",
}


def _infer_model_family(model_name: str, model_family_arg: str) -> str:
    explicit = str(model_family_arg or "auto").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    name = str(model_name or "").lower()
    if "qwen3" in name or "qwen-3" in name:
        return "qwen3"
    if "ministral-3" in name or "ministral3" in name or "mistral-3" in name or "mistral3" in name:
        return "mistral3"
    if "mistral" in name or "ministral" in name:
        return "mistral"
    return "llama"


def _extract_arg(extra: list[str], key: str) -> Optional[str]:
    prefix = f"{key}="
    for i, tok in enumerate(extra):
        if tok == key and i + 1 < len(extra):
            return extra[i + 1]
        if tok.startswith(prefix):
            return tok[len(prefix):]
    return None


def _infer_gpus_per_node(env: dict[str, str]) -> int:
    val = env.get("SLURM_GPUS_ON_NODE", "")
    if val:
        try:
            return int(str(val).split(",")[0])
        except Exception:
            pass
    val = env.get("SLURM_GPUS_PER_NODE", "")
    if val:
        try:
            digits = ""
            for ch in str(val):
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                return int(digits)
        except Exception:
            pass
    val = env.get("CUDA_VISIBLE_DEVICES", "")
    if val:
        return len([x for x in val.split(",") if x.strip() != ""])
    return 1


def _infer_master_addr(env: dict[str, str]) -> str:
    if env.get("MASTER_ADDR"):
        return env["MASTER_ADDR"]
    nodelist = env.get("SLURM_JOB_NODELIST", "")
    if nodelist:
        try:
            out = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True)
            host = out.strip().splitlines()[0]
            if host:
                return host
        except Exception:
            pass
    return "127.0.0.1"

def _run(cmd: list[str], cwd: Optional[Path] = None, extra_env: Optional[dict[str, str]] = None) -> None:
    print("[speed_train]", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PACKAGE_ROOT}{os.pathsep}{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    if extra_env:
        for k, v in extra_env.items():
            if v is not None:
                env[k] = v
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None, env=env)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _resolve_modeling_path(user_path: Optional[str], model_family: str) -> Optional[Path]:
    if user_path:
        cand = Path(user_path)
        if not cand.is_file():
            cand = PACKAGE_ROOT / user_path
        if not cand.is_file():
            cand = REPO_ROOT / user_path
        return cand if cand.is_file() else None
    family = str(model_family or "llama").strip().lower()
    for cand in DEFAULT_MODELING_PATHS.get(family, []):
        if cand.is_file():
            return cand
    return None


def _required_modeling_sources(model_family: str, modeling_src: Optional[Path]) -> list[Path]:
    sources: list[Path] = []
    if modeling_src is not None:
        sources.append(modeling_src)
    if str(model_family or "").strip().lower() == "mistral3":
        nested_src = _resolve_modeling_path(None, "ministral3")
        if nested_src is not None:
            sources.append(nested_src)

    unique: list[Path] = []
    seen: set[Path] = set()
    for src in sources:
        resolved = src.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(src)
    return unique


def _remove_unneeded_modeling_files(output_dir: Path, keep_filenames: set[str]) -> None:
    known = {path.name for paths in DEFAULT_MODELING_PATHS.values() for path in paths}
    for filename in sorted(known - keep_filenames):
        stale = output_dir / filename
        if stale.exists():
            stale.unlink()


def _infer_backbone_ref_from_repo(repo_dir: Path) -> Optional[str]:
    backbone_path = repo_dir / "backbone.json"
    if backbone_path.is_file():
        try:
            data = json.loads(backbone_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        val = data.get("backbone")
        if isinstance(val, str) and val.strip():
            return val.strip()

    adapter_cfg_path = repo_dir / "adapter_config.json"
    if adapter_cfg_path.is_file():
        try:
            data = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        val = data.get("base_model_name_or_path")
        if isinstance(val, str) and val.strip():
            return val.strip()

    return None


def _write_backbone_ref(repo_dir: Path, backbone_ref: str) -> None:
    if not backbone_ref:
        return
    payload = {"backbone": str(backbone_ref)}
    (repo_dir / "backbone.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _update_config_auto_map(repo_dir: Path, backbone_ref: str, cache_dir: Optional[str],
                            revision: Optional[str], token: Optional[str], local_files_only: bool,
                            speed_num_specials: Optional[int] = None,
                            model_family: str = "llama",
                            modeling_filename: str = "modeling_speed_llama.py") -> None:
    def apply_speed_metadata(data: dict) -> dict:
        auto_map = data.get("auto_map") or {}
        auto_map["AutoModelForCausalLM"] = "modeling_speed.SpeedForCausalLM"
        data["auto_map"] = auto_map
        data["speed_modeling_family"] = str(model_family or "llama")
        data["speed_modeling_file"] = str(modeling_filename or "modeling_speed_llama.py")
        if speed_num_specials is not None:
            data["speed_num_specials"] = int(speed_num_specials)
        return data

    cfg = None
    cfg_path = repo_dir / "config.json"
    existing_data = None
    if cfg_path.is_file():
        try:
            existing_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            existing_data = None
    try:
        cfg = AutoConfig.from_pretrained(
            backbone_ref,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
    except Exception:
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            data = apply_speed_metadata(data)
            cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return
        data = {
            "model_type": "llama",
        }
        data = apply_speed_metadata(data)
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    if existing_data is not None:
        data = apply_speed_metadata(dict(existing_data))
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    auto_map = getattr(cfg, "auto_map", None) or {}
    auto_map["AutoModelForCausalLM"] = "modeling_speed.SpeedForCausalLM"
    cfg.auto_map = auto_map
    cfg.speed_modeling_family = str(model_family or "llama")
    cfg.speed_modeling_file = str(modeling_filename or "modeling_speed_llama.py")
    if speed_num_specials is not None:
        try:
            cfg.speed_num_specials = int(speed_num_specials)
        except Exception:
            pass
    cfg.save_pretrained(repo_dir)


def _maybe_save_generation_config(repo_dir: Path, backbone_ref: str,
                                  cache_dir: Optional[str], revision: Optional[str],
                                  token: Optional[str], local_files_only: bool) -> None:
    try:
        gen_cfg = GenerationConfig.from_pretrained(
            backbone_ref,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
        gen_cfg.save_pretrained(repo_dir)
    except Exception:
        return


def _write_modeling_speed(repo_dir: Path, model_family: str, modeling_filename: str) -> None:
    family = str(model_family or "llama").strip().lower()
    if family not in MODEL_CLASS_BY_FAMILY:
        family = "llama"
    modeling_filename = str(modeling_filename or DEFAULT_MODELING_PATHS[family][0].name)
    modeling_module = Path(modeling_filename).stem
    model_class = MODEL_CLASS_BY_FAMILY[family]

    remote_imports = [
        f"try:\n"
        f"    from .{modeling_module} import {model_class} as _speed_family_file\n"
        f"except Exception:\n"
        f"    _speed_family_file = None\n"
    ]
    if family == "mistral3":
        remote_imports.append(
            "try:\n"
            "    from .modeling_speed_ministral3 import Ministral3ForCausalLM as _speed_ministral3_dependency_file\n"
            "except Exception:\n"
            "    _speed_ministral3_dependency_file = None\n"
        )
    remote_imports_text = "".join(remote_imports)

    content = f"""# coding: utf-8
import inspect
import importlib
import importlib.util
import json
import sys
from pathlib import Path
import torch


_SUPPORTED_MODEL_FAMILY = {family!r}
_DEFAULT_MODELING_FILE = {modeling_filename!r}


try:
    from .speed_inference import load_speed_model as _BUNDLED_LOAD_SPEED_MODEL
except Exception:
    _BUNDLED_LOAD_SPEED_MODEL = None
try:
    from .prompt_templates import build_prompt_parts as _prompt_templates_file
except Exception:
    _prompt_templates_file = None
try:
    from .structured_prompt import lcp_len as _structured_prompt_file
except Exception:
    _structured_prompt_file = None
try:
    from .speed_modeling_common import normalize_lower_upper_position as _speed_common_file
except Exception:
    _speed_common_file = None
try:
    from .speed_decoder_modeling import SpeedCausalLMMixin as _speed_decoder_file
except Exception:
    _speed_decoder_file = None
{remote_imports_text}

_ALIASES = {{
    "attn_implementation": "attn_impl",
    "_attn_implementation": "attn_impl",
}}


def _normalize_dtype(value):
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
    elif value is torch.bfloat16:
        s = "bfloat16"
    elif value is torch.float16:
        s = "float16"
    elif value is torch.float32:
        s = "float32"
    else:
        return None
    mapping = {{
        "auto": "auto",
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "fp32": "fp32",
        "float32": "fp32",
    }}
    return mapping.get(s)


def _read_config_data(pretrained_model_name_or_path):
    try:
        src = Path(pretrained_model_name_or_path).expanduser()
        if src.is_dir() and (src / 'config.json').is_file():
            return json.loads((src / 'config.json').read_text(encoding='utf-8'))
    except Exception:
        pass
    try:
        from transformers.utils import cached_file
        path = cached_file(str(pretrained_model_name_or_path), 'config.json')
        if path:
            return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return {{}}
    return {{}}


def _infer_family_from_config(data, pretrained_model_name_or_path):
    for key in ('speed_modeling_family', 'modeling_family'):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            found = value.strip().lower()
            if found != _SUPPORTED_MODEL_FAMILY:
                raise ValueError(
                    f"This checkpoint bundles {{_SUPPORTED_MODEL_FAMILY}} SPEED modeling only, got {{found!r}}"
                )
            return found
    return _SUPPORTED_MODEL_FAMILY


def _default_modeling_file(family):
    family = str(family or _SUPPORTED_MODEL_FAMILY).strip().lower()
    if family in {{"auto", _SUPPORTED_MODEL_FAMILY}}:
        return _DEFAULT_MODELING_FILE
    raise ValueError(f"This checkpoint bundles {{_SUPPORTED_MODEL_FAMILY}} SPEED modeling only, got {{family!r}}")


def _inject_repo_defaults(pretrained_model_name_or_path, kwargs):
    data = _read_config_data(pretrained_model_name_or_path)
    family = kwargs.get('model_family')
    if not family or str(family).strip().lower() == 'auto':
        kwargs['model_family'] = _infer_family_from_config(data, pretrained_model_name_or_path)
    if not kwargs.get('speed_modeling_path'):
        kwargs['speed_modeling_path'] = data.get('speed_modeling_file') or _default_modeling_file(kwargs.get('model_family'))
    return kwargs


def _resolve_load_speed_model(pretrained_model_name_or_path):
    if _BUNDLED_LOAD_SPEED_MODEL is not None:
        return _BUNDLED_LOAD_SPEED_MODEL
    candidates = []
    try:
        src = Path(pretrained_model_name_or_path).expanduser().resolve()
        if src.is_dir():
            candidates.append(src / 'speed_inference.py')
    except Exception:
        pass
    candidates.append(Path(__file__).resolve().parent / 'speed_inference.py')
    for infer_path in candidates:
        if not infer_path.is_file():
            continue
        repo_dir = infer_path.parent
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        spec = importlib.util.spec_from_file_location('speed_inference_runtime', str(infer_path))
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules['speed_inference_runtime'] = mod
        spec.loader.exec_module(mod)
        return mod.load_speed_model
    try:
        return importlib.import_module('speed_inference').load_speed_model
    except Exception as exc:
        raise RuntimeError('Unable to resolve load_speed_model for local SPEED package') from exc


class SpeedForCausalLM:
    @classmethod
    def register_for_auto_class(cls, auto_class=None):
        cls._auto_class = auto_class

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        load_speed_model = _resolve_load_speed_model(pretrained_model_name_or_path)
        allowed = set(inspect.signature(load_speed_model).parameters.keys())
        norm = {{}}
        dtype_val = kwargs.get("dtype", kwargs.get("torch_dtype"))
        legacy = {{"speed_system_prefill", "speed_user_prefill", "system_prefill", "user_prefill"}} & set(kwargs)
        if legacy:
            names = ", ".join(sorted(legacy))
            raise TypeError(f"Legacy SPEED prefill argument(s) are not supported: {{names}}. Use speed_upper_targets instead.")
        for k, v in kwargs.items():
            kk = _ALIASES.get(k, k)
            if kk in allowed and kk not in norm:
                norm[kk] = v
        if "dtype" in allowed and dtype_val is not None:
            nd = _normalize_dtype(dtype_val)
            if nd is not None:
                norm["dtype"] = nd
        kwargs = norm
        dm = kwargs.get("device_map")
        if isinstance(dm, str):
            s = dm.strip()
            if s in ("", "none", "None", "null", "NULL"):
                kwargs["device_map"] = None
            elif s in ("cuda", "cpu", "mps") or s.startswith(("cuda:", "xpu:", "npu:")):
                kwargs.setdefault("device", s)
                kwargs["device_map"] = None
        kwargs = _inject_repo_defaults(pretrained_model_name_or_path, kwargs)
        if "load_tokenizer" in allowed and not kwargs.get("speed_generate") and not kwargs.get("force_custom_modeling"):
            kwargs.setdefault("load_tokenizer", False)
        model, _ = load_speed_model(pretrained_model_name_or_path, **kwargs)
        return model


__all__ = ["SpeedForCausalLM"]
"""
    (repo_dir / "modeling_speed.py").write_text(content, encoding="utf-8")


def _read_speed_metadata(repo_dir: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    speed_info = repo_dir / "speed_info.txt"
    if speed_info.is_file():
        for line in speed_info.read_text(encoding="utf-8").splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key:
                info[key] = value.strip()

    cfg_path = repo_dir / "speed_training_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        for section_name in ("speed", "arguments"):
            section = cfg.get(section_name)
            if not isinstance(section, dict):
                continue
            for key, value in section.items():
                if value is not None:
                    info.setdefault(str(key), str(value))
    return info


def _metadata_value(info: dict[str, str], *keys: str, default: str = "") -> str:
    for key in keys:
        value = info.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default


def _targets_tuple_literal(raw: str) -> str:
    values = [
        item.strip()
        for item in str(raw or "bos,assistant").replace(";", ",").replace("|", ",").split(",")
        if item.strip()
    ]
    if not values:
        values = ["bos", "assistant"]
    inner = ", ".join(repr(item) for item in values)
    if len(values) == 1:
        inner += ","
    return f"({inner})"


def _int_literal(raw: str, default: str = "0") -> str:
    try:
        return str(int(str(raw).strip()))
    except Exception:
        return default


def _write_model_card(repo_dir: Path, backbone_ref: str, model_family: str, modeling_filenames: list[str]) -> None:
    info = _read_speed_metadata(repo_dir)
    lower_k = _metadata_value(info, "lower_k", "lower_layers", default="0")
    prefill_mode = _metadata_value(info, "prefill_mode", default="lower")
    prefill_attn = _metadata_value(info, "prefill_attn", default="causal")
    upper_targets = _metadata_value(info, "speed_upper_targets", default="bos,assistant")
    use_context_mode = _metadata_value(info, "use_context_mode", default="0")
    system_prompt = _metadata_value(info, "system_prompt", default="You are a helpful assistant.")
    family_name = FAMILY_DISPLAY_NAME.get(str(model_family or "").lower(), str(model_family or "model"))
    is_adapter = (repo_dir / "adapter_config.json").is_file() or (repo_dir / "adapter_model.safetensors").is_file()
    library_name = "peft" if is_adapter else "transformers"
    adapter_note = (
        f"This repository contains a SPEED LoRA adapter for `{backbone_ref}`.\n\n"
        f"It is not a standalone full-weight checkpoint. At load time, Transformers/PEFT needs access "
        f"to the base model `{backbone_ref}`, then applies the adapter in this repository."
        if is_adapter
        else "This repository contains a SPEED checkpoint with bundled remote-code runtime files."
    )
    modeling_file_list = "\n".join(f"- `{name}`" for name in modeling_filenames)
    lower_k_literal = _int_literal(lower_k)
    targets_literal = _targets_tuple_literal(upper_targets)
    system_prompt_literal = json.dumps(system_prompt, ensure_ascii=False)
    example_repo_id_literal = json.dumps(f"jeongseokoh/{repo_dir.name}")
    readme = f"""---
base_model: {backbone_ref}
library_name: {library_name}
pipeline_tag: text-generation
tags:
- speed
- {str(model_family or "model").lower()}
- transformers
- text-generation
---

# SPEED {family_name} Checkpoint

{adapter_note}

The original SPEED source repository is not required on the inference server,
but `trust_remote_code=True` is required because the checkpoint bundles custom
SPEED modeling code.

## SPEED Configuration

| Setting | Value |
| --- | --- |
| Base model | `{backbone_ref}` |
| Model family | `{model_family}` |
| Adapter checkpoint | `{str(is_adapter).lower()}` |
| Lower SPEED layers | `{lower_k}` |
| Prompt prefill mode | `{prefill_mode}` |
| Upper prompt targets | `{upper_targets}` |
| Context mode | `{use_context_mode}` |
| Prefill attention | `{prefill_attn}` |
| Decode tokens | full-depth |

## Installation

Use a CUDA/PyTorch environment suitable for the base model.

```bash
pip install "transformers>=4.57,<5" "peft>=0.19,<1" huggingface_hub accelerate safetensors
```

Install PyTorch separately if your server needs a specific CUDA wheel.

## Basic SPEED Inference

```python
import sys
import torch
from huggingface_hub import snapshot_download

model_id = {example_repo_id_literal}
LOWER_K = {lower_k_literal}
SPEED_UPPER_TARGETS = {targets_literal}

repo_dir = snapshot_download(model_id)
sys.path.insert(0, repo_dir)

from speed_inference import load_speed_model

model, tokenizer = load_speed_model(
    repo_dir,
    dtype=torch.bfloat16,
    device_map="auto",
    speed_generate=True,
    speed_layers=LOWER_K,
    speed_attn={prefill_attn!r},
    speed_upper_targets=SPEED_UPPER_TARGETS,
)
model.eval()

messages = [
    {{"role": "system", "content": {system_prompt_literal}}},
    {{"role": "user", "content": "What is the capital of France?"}},
]

with torch.inference_mode():
    outputs = model.generate(
        speed_generate=True,
        messages=messages,
        lower_k=LOWER_K,
        speed_upper_targets=SPEED_UPPER_TARGETS,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        return_dict_in_generate=True,
    )

prompt_len = outputs["prompt_lengths"][0]
generated_ids = outputs["sequences"][0, prompt_len:]
print(tokenizer.decode(generated_ids, skip_special_tokens=True))
```

## Document or Long-Context Inference

```python
question = "What are the key claims in the document?"
document = "..."  # long document text

messages = [
    {{"role": "system", "content": {system_prompt_literal}}},
    {{"role": "user", "content": question}},
]

with torch.inference_mode():
    outputs = model.generate(
        speed_generate=True,
        messages=messages,
        context=document,
        lower_k=LOWER_K,
        speed_upper_targets=SPEED_UPPER_TARGETS,
        max_new_tokens=512,
        do_sample=False,
        return_dict_in_generate=True,
    )

prompt_len = outputs["prompt_lengths"][0]
print(tokenizer.decode(outputs["sequences"][0, prompt_len:], skip_special_tokens=True))
```

## Important Notes

- Use `snapshot_download()` and the bundled `speed_inference.load_speed_model()`
  entrypoint as shown above. The original SPEED source repository is not needed
  on the inference server.
- For adapter checkpoints, do not pass SPEED-only arguments such as
  `speed_generate` directly to `AutoModelForCausalLM.from_pretrained(model_id,
  ...)`; Transformers/PEFT may route that call through the base model class,
  which does not accept those arguments.
- Always pass `speed_generate=True` for SPEED inference. Ordinary `generate()`
  uses the normal generation path.
- For adapter checkpoints, the base model `{backbone_ref}` must be downloadable
  from the inference server.
- `pipeline("text-generation", ...)` is not recommended because SPEED needs
  structured arguments such as `messages`, `context`, and `lower_k`.
- vLLM serving is not covered by this upload artifact.

## Bundled Modeling Files

Only the modeling files needed for `{model_family}` are bundled:

{modeling_file_list}
"""
    (repo_dir / "README.md").write_text(readme, encoding="utf-8")


def _resolve_packaging_dir(output_dir: Path) -> Path:
    gc_dir = output_dir.with_name(f"{output_dir.name}_GC")
    if gc_dir.is_dir():
        try:
            if any(gc_dir.iterdir()):
                return gc_dir
        except Exception:
            pass
    return output_dir


def _prepare_hf_repo(output_dir: Path,
                     model_name: str,
                     model_family: str,
                     speed_modeling_path: Optional[str],
                     cache_dir: Optional[str],
                     revision: Optional[str],
                     token: Optional[str],
                     local_files_only: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    backbone_ref = ""
    inferred_backbone_ref = _infer_backbone_ref_from_repo(output_dir)
    if inferred_backbone_ref:
        backbone_ref = inferred_backbone_ref
    if not backbone_ref:
        backbone_ref = model_name
    _write_backbone_ref(output_dir, backbone_ref)

    model_family = _infer_model_family(backbone_ref, model_family)
    modeling_src = _resolve_modeling_path(speed_modeling_path, model_family)
    modeling_filename = modeling_src.name if modeling_src is not None else DEFAULT_MODELING_PATHS["llama"][0].name
    modeling_sources = _required_modeling_sources(model_family, modeling_src)
    keep_modeling_filenames = {src.name for src in modeling_sources}
    _remove_unneeded_modeling_files(output_dir, keep_modeling_filenames)
    if modeling_sources:
        for src in modeling_sources:
            _copy_file(src, output_dir / src.name)
        helper_candidates: list[Path] = []
        for src in modeling_sources:
            helper_candidates.extend([
                src.parent / "speed_decoder_modeling.py",
                src.parent / "speed_modeling_common.py",
            ])
        helper_candidates.extend([
            PACKAGE_ROOT / "modeling" / "speed_decoder_modeling.py",
            PACKAGE_ROOT / "modeling" / "speed_modeling_common.py",
        ])
        copied_helpers: set[str] = set()
        for helper_src in helper_candidates:
            if helper_src.is_file():
                if helper_src.name in copied_helpers:
                    continue
                copied_helpers.add(helper_src.name)
                _copy_file(helper_src, output_dir / helper_src.name)

    speed_infer = PACKAGE_ROOT / "speed_inference.py"
    if speed_infer.is_file():
        _copy_file(speed_infer, output_dir / "speed_inference.py")

    speed_prompt = PACKAGE_ROOT / "prompt_templates.py"
    if speed_prompt.is_file():
        _copy_file(speed_prompt, output_dir / "prompt_templates.py")

    structured_prompt = PACKAGE_ROOT / "speed_utils" / "structured_prompt.py"
    if structured_prompt.is_file():
        _copy_file(structured_prompt, output_dir / "structured_prompt.py")

    utils_src = PACKAGE_ROOT / "speed_utils"
    if utils_src.is_dir():
        shutil.copytree(
            utils_src,
            output_dir / "speed_utils",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )

    _write_modeling_speed(output_dir, model_family=model_family, modeling_filename=modeling_filename)
    _update_config_auto_map(
        output_dir,
        backbone_ref,
        cache_dir,
        revision,
        token,
        local_files_only,
        model_family=model_family,
        modeling_filename=modeling_filename,
    )
    _maybe_save_generation_config(output_dir, backbone_ref, cache_dir, revision, token, local_files_only)

    _write_model_card(
        output_dir,
        backbone_ref=backbone_ref,
        model_family=model_family,
        modeling_filenames=sorted(keep_modeling_filenames),
    )



def main():
    ap = argparse.ArgumentParser("SPEED packaging helper")
    ap.add_argument("--data_file", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--model_name", type=str, default="")
    ap.add_argument("--tokenizer_name", type=str, default="")
    ap.add_argument("--prefill_layers", type=int, default=None)
    ap.add_argument("--prefill_mode", type=str, choices=["lower", "periodic"], default=None)
    ap.add_argument("--prefill_attn", type=str, choices=["causal", "full"], default=None)
    ap.add_argument("--speed_upper_targets", type=str, default=None)
    ap.add_argument("--use_context_mode", type=str, default=None)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--speed_modeling_path", type=str, default="")
    ap.add_argument(
        "--modeling_family",
        type=str,
        choices=["auto", "llama", "qwen3", "mistral", "ministral3", "mistral3"],
        default="auto",
    )
    ap.add_argument("--cache_dir", type=str, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--token", type=str, default=None)
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--no_prepare_hf", action="store_true")
    ap.add_argument("--push_to_hub", action="store_true")
    ap.add_argument("--hf_repo_id", type=str, default=None)
    ap.add_argument("--hf_repo_org", type=str, default=None)
    ap.add_argument("--private_repo", action="store_true")

    args, extra = ap.parse_known_args()
    if not args.model_name:
        ap.error("--model_name must be set to a local path or HF model id")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_args: list[str] = []
    train_args += ["--data_file", args.data_file]
    train_args += ["--model_name", args.model_name]
    if args.tokenizer_name:
        train_args += ["--tokenizer_name", args.tokenizer_name]
    train_args += ["--save_best_dir", str(output_dir)]

    if args.prefill_layers is not None:
        train_args += ["--prefill_layers", str(args.prefill_layers)]
    if args.prefill_mode:
        train_args += ["--prefill_mode", str(args.prefill_mode)]
    if args.prefill_attn:
        train_args += ["--prefill_attn", str(args.prefill_attn)]
    if args.speed_upper_targets:
        train_args += ["--speed_upper_targets", str(args.speed_upper_targets)]
    if args.use_context_mode is not None:
        train_args += ["--use_context_mode", str(args.use_context_mode)]
    if args.speed:
        train_args += ["--speed"]
    if args.speed_modeling_path:
        train_args += ["--speed_modeling_path", str(args.speed_modeling_path)]
    if args.modeling_family:
        train_args += ["--modeling_family", str(args.modeling_family)]

    train_args += extra

    dist_mode = _extract_arg(extra, "--dist_mode") or os.environ.get("DIST_MODE", "")
    env = os.environ.copy()
    num_nodes = int(env.get("SLURM_NNODES", "1"))
    node_rank = int(env.get("SLURM_NODEID", "0"))
    gpus_per_node = _infer_gpus_per_node(env)
    nproc_per_node = int(env.get("NPROC_PER_NODE", str(gpus_per_node)))
    master_addr = _infer_master_addr(env)
    master_port = env.get("MASTER_PORT", "29500")

    use_torchrun = False
    if dist_mode and dist_mode != "ddp":
        use_torchrun = True
    if nproc_per_node > 1 or num_nodes > 1:
        use_torchrun = True

    extra_env: dict[str, str] = {}
    if dist_mode == "deepspeed":
        if "RANK" not in env:
            extra_env["RANK"] = str(node_rank)
        if "WORLD_SIZE" not in env:
            extra_env["WORLD_SIZE"] = str(num_nodes * nproc_per_node)
        if "LOCAL_RANK" not in env:
            extra_env["LOCAL_RANK"] = "0"
        if "MASTER_ADDR" not in env:
            extra_env["MASTER_ADDR"] = master_addr
        if "MASTER_PORT" not in env:
            extra_env["MASTER_PORT"] = master_port

    train_entry = PACKAGE_ROOT / "speed_finetune.py"
    if not train_entry.is_file():
        ap.error(
            "Direct Python training launcher is not part of this compact release. "
            "Use bash scripts/train_IT.sh or bash scripts/train_TaskFT.sh."
        )

    if use_torchrun:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(nproc_per_node),
            "--nnodes",
            str(num_nodes),
            "--node_rank",
            str(node_rank),
            "--master_addr",
            master_addr,
            "--master_port",
            master_port,
            str(train_entry),
        ]
    else:
        cmd = [sys.executable, str(train_entry)]

    cmd += train_args

    _run(cmd, cwd=REPO_ROOT, extra_env=extra_env)

    package_dir = _resolve_packaging_dir(output_dir)

    if not args.no_prepare_hf:
        model_family = _infer_model_family(args.model_name, args.modeling_family)
        _prepare_hf_repo(
            package_dir,
            model_name=args.model_name,
            model_family=model_family,
            speed_modeling_path=args.speed_modeling_path,
            cache_dir=args.cache_dir,
            revision=args.revision,
            token=args.token,
            local_files_only=args.local_files_only,
        )

    if args.push_to_hub:
        token = args.token or os.environ.get("HF_TOKEN", "")
        if not token:
            raise RuntimeError("HF_TOKEN not set (or pass --token).")
        repo_id = args.hf_repo_id
        if not repo_id:
            org = args.hf_repo_org
            pkg_path = package_dir.resolve()
            base_name = pkg_path.name or "speed-model"
            if base_name in {"best", "best_GC"} and pkg_path.parent.name:
                base_name = pkg_path.parent.name
            repo_id = f"{org}/{base_name}" if org else base_name
        from huggingface_hub import create_repo, upload_folder
        create_repo(repo_id, exist_ok=True, private=bool(args.private_repo), token=token)
        upload_folder(
            repo_id=repo_id,
            folder_path=str(package_dir),
            token=token,
            commit_message="SPEED model packaging",
            allow_patterns=["*"],
        )
        print(f"✅ Uploaded to Hub: {repo_id}")


if __name__ == "__main__":
    main()
