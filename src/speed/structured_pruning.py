#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


_ATTN_LOG_ALPHA = "_structured_attn_log_alpha"
_MLP_LOG_ALPHA = "_structured_mlp_log_alpha"
_TRAIN_HOOKS = "_structured_train_hooks"
_FIXED_ATTN = "_structured_fixed_attn_values"
_FIXED_MLP = "_structured_fixed_mlp_values"
_FIXED_HOOKS = "_structured_fixed_hooks"


def _unwrap_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "module"):
        model = model.module
    try:
        from peft import PeftModel  # type: ignore
        if isinstance(model, PeftModel):
            try:
                model = model.get_base_model()
            except Exception:
                model = getattr(model, "base_model", model)
    except Exception:
        pass
    return model


def get_decoder_layer_owner(model: nn.Module) -> nn.Module:
    m = _unwrap_model(model)
    for attr in ("model", "transformer", "backbone", "base_model", "language_model"):
        if hasattr(m, attr):
            cand = getattr(m, attr)
            if hasattr(cand, "layers") and isinstance(getattr(cand, "layers", None), nn.ModuleList):
                return cand
            if hasattr(cand, "decoder") and hasattr(cand.decoder, "layers"):
                if isinstance(getattr(cand.decoder, "layers", None), nn.ModuleList):
                    return cand.decoder
    if hasattr(m, "layers") and isinstance(getattr(m, "layers", None), nn.ModuleList):
        return m
    for child in m.modules():
        if child is m:
            continue
        if hasattr(child, "layers") and isinstance(getattr(child, "layers", None), nn.ModuleList):
            return child
    raise AttributeError("Could not locate decoder module with `.layers`.")


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    return get_decoder_layer_owner(model).layers


def compute_keep_indices(n_layers: int, keep_layers: int, strategy: str = "lower") -> list[int]:
    n = int(n_layers)
    k = int(keep_layers)
    if n <= 0:
        return []
    if k <= 0 or k >= n:
        return list(range(n))
    st = (strategy or "lower").strip().lower()
    if st == "upper":
        return list(range(n - k, n))
    if st == "uniform":
        if k == 1:
            return [0]
        raw = torch.linspace(0, n - 1, steps=k, dtype=torch.float32).round().tolist()
        idxs: list[int] = []
        used = set()
        for r in raw:
            i = int(r)
            if i not in used:
                idxs.append(i)
                used.add(i)
        cur = 0
        while len(idxs) < k and cur < n:
            if cur not in used:
                idxs.append(cur)
                used.add(cur)
            cur += 1
        return sorted(idxs[:k])
    return list(range(k))


def _set_num_hidden_layers(model: nn.Module, n_layers: int) -> None:
    n = int(n_layers)
    owner = get_decoder_layer_owner(model)
    for obj in (
        model,
        _unwrap_model(model),
        owner,
        getattr(owner, "model", None),
    ):
        if obj is None:
            continue
        cfg = getattr(obj, "config", None)
        if cfg is not None and hasattr(cfg, "num_hidden_layers"):
            try:
                cfg.num_hidden_layers = n
            except Exception:
                pass


def apply_depth_pruning(model: nn.Module, keep_layers: int, strategy: str = "lower") -> dict:
    layers = get_decoder_layers(model)
    n_before = len(layers)
    idxs = compute_keep_indices(n_before, int(keep_layers), strategy=strategy)
    if idxs == list(range(n_before)):
        return {
            "applied": False,
            "reason": "no_change",
            "n_before": n_before,
            "n_after": n_before,
            "keep_indices": idxs,
            "strategy": (strategy or "lower"),
        }

    owner = get_decoder_layer_owner(model)
    owner.layers = nn.ModuleList([layers[i] for i in idxs])
    if hasattr(owner, "speed_specials") and isinstance(getattr(owner, "speed_specials", None), nn.ParameterList):
        specials = getattr(owner, "speed_specials")
        if specials is not None and len(specials) >= n_before:
            owner.speed_specials = nn.ParameterList([specials[i] for i in idxs])

    _set_num_hidden_layers(model, len(idxs))
    return {
        "applied": True,
        "n_before": n_before,
        "n_after": len(idxs),
        "keep_indices": idxs,
        "strategy": (strategy or "lower"),
    }


def _remove_hooks(handles: Optional[list]) -> None:
    if not handles:
        return
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass


def remove_trainable_gates(model: nn.Module, remove_params: bool = False) -> None:
    host = _gate_host(model)
    _remove_hooks(getattr(host, _TRAIN_HOOKS, None))
    setattr(host, _TRAIN_HOOKS, [])
    if remove_params:
        for name in (_ATTN_LOG_ALPHA, _MLP_LOG_ALPHA):
            if hasattr(host, name):
                try:
                    delattr(host, name)
                except Exception:
                    pass


def remove_fixed_gates(model: nn.Module) -> None:
    host = _gate_host(model)
    _remove_hooks(getattr(host, _FIXED_HOOKS, None))
    setattr(host, _FIXED_HOOKS, [])
    for name in (_FIXED_ATTN, _FIXED_MLP):
        if hasattr(host, name):
            try:
                delattr(host, name)
            except Exception:
                pass


def _register_parameter(module: nn.Module, name: str, param: nn.Parameter) -> None:
    if hasattr(module, name):
        try:
            delattr(module, name)
        except Exception:
            pass
    module.register_parameter(name, param)


def _gate_host(model: nn.Module) -> nn.Module:
    if any(hasattr(model, n) for n in (_ATTN_LOG_ALPHA, _MLP_LOG_ALPHA, _FIXED_ATTN, _FIXED_MLP)):
        return model
    return _unwrap_model(model)


def attach_trainable_gates(
    model: nn.Module,
    *,
    init_attn: float = 2.0,
    init_mlp: float = 2.0,
    train_attn: bool = True,
    train_mlp: bool = True,
) -> dict:
    host = _unwrap_model(model)
    remove_fixed_gates(host)
    remove_trainable_gates(host, remove_params=False)

    layers = get_decoder_layers(model)
    n = len(layers)
    if n <= 0:
        raise RuntimeError("No decoder layers found for gate attachment.")

    attn_log_alpha = nn.Parameter(torch.full((n,), float(init_attn), dtype=torch.float32))
    mlp_log_alpha = nn.Parameter(torch.full((n,), float(init_mlp), dtype=torch.float32))
    attn_log_alpha.requires_grad_(bool(train_attn))
    mlp_log_alpha.requires_grad_(bool(train_mlp))
    _register_parameter(host, _ATTN_LOG_ALPHA, attn_log_alpha)
    _register_parameter(host, _MLP_LOG_ALPHA, mlp_log_alpha)

    handles: list = []
    for li, layer in enumerate(layers):
        if hasattr(layer, "self_attn"):
            def _attn_hook(_module, _inputs, output, idx=li):
                gate = torch.sigmoid(getattr(host, _ATTN_LOG_ALPHA)[idx])
                if isinstance(output, tuple) and output:
                    first = output[0]
                    if torch.is_tensor(first):
                        scaled = first * gate.to(device=first.device, dtype=first.dtype)
                        return (scaled, *output[1:])
                    return output
                if torch.is_tensor(output):
                    return output * gate.to(device=output.device, dtype=output.dtype)
                return output
            handles.append(layer.self_attn.register_forward_hook(_attn_hook))

        if hasattr(layer, "mlp"):
            def _mlp_hook(_module, _inputs, output, idx=li):
                gate = torch.sigmoid(getattr(host, _MLP_LOG_ALPHA)[idx])
                if torch.is_tensor(output):
                    return output * gate.to(device=output.device, dtype=output.dtype)
                return output
            handles.append(layer.mlp.register_forward_hook(_mlp_hook))

    setattr(host, _TRAIN_HOOKS, handles)
    return {"num_layers": n}


def get_gate_probs(model: nn.Module) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    host = _gate_host(model)
    attn = getattr(host, _ATTN_LOG_ALPHA, None)
    mlp = getattr(host, _MLP_LOG_ALPHA, None)
    attn_probs = torch.sigmoid(attn) if isinstance(attn, torch.Tensor) else None
    mlp_probs = torch.sigmoid(mlp) if isinstance(mlp, torch.Tensor) else None
    return attn_probs, mlp_probs


def gate_regularization(
    model: nn.Module,
    *,
    attn_coeff: float = 0.0,
    mlp_coeff: float = 0.0,
) -> torch.Tensor:
    attn_probs, mlp_probs = get_gate_probs(model)
    reg: Optional[torch.Tensor] = None
    if attn_probs is not None and float(attn_coeff) > 0.0:
        reg = float(attn_coeff) * attn_probs.mean()
    if mlp_probs is not None and float(mlp_coeff) > 0.0:
        term = float(mlp_coeff) * mlp_probs.mean()
        reg = term if reg is None else (reg + term)
    if reg is not None:
        return reg
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = torch.device("cpu")
    return torch.zeros((), device=dev, dtype=torch.float32)


def save_structured_gates(
    model: nn.Module,
    out_path: str | Path,
    *,
    threshold: float = 0.5,
    extra: Optional[dict] = None,
) -> bool:
    host = _gate_host(model)
    attn_log_alpha = getattr(host, _ATTN_LOG_ALPHA, None)
    mlp_log_alpha = getattr(host, _MLP_LOG_ALPHA, None)
    if not isinstance(attn_log_alpha, torch.Tensor) and not isinstance(mlp_log_alpha, torch.Tensor):
        return False

    attn_probs, mlp_probs = get_gate_probs(model)
    payload: dict = {
        "format": "structured_gates_v1",
        "threshold": float(threshold),
    }
    if isinstance(attn_log_alpha, torch.Tensor):
        payload["attn_log_alpha"] = attn_log_alpha.detach().cpu()
    if isinstance(mlp_log_alpha, torch.Tensor):
        payload["mlp_log_alpha"] = mlp_log_alpha.detach().cpu()
    if isinstance(attn_probs, torch.Tensor):
        ap = attn_probs.detach().cpu()
        payload["attn_probs"] = ap
        payload["attn_keep_mask"] = (ap >= float(threshold)).to(torch.int64)
    if isinstance(mlp_probs, torch.Tensor):
        mp = mlp_probs.detach().cpu()
        payload["mlp_probs"] = mp
        payload["mlp_keep_mask"] = (mp >= float(threshold)).to(torch.int64)
    if extra:
        payload.update(extra)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    return True


def load_structured_gates(path: str | Path) -> dict:
    data = torch.load(str(path), map_location="cpu")
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected gate file format: {path}")
    return data


def _register_buffer(module: nn.Module, name: str, value: torch.Tensor) -> None:
    if hasattr(module, name):
        try:
            delattr(module, name)
        except Exception:
            pass
    module.register_buffer(name, value, persistent=False)


def attach_fixed_gates(
    model: nn.Module,
    *,
    attn_values: Optional[torch.Tensor] = None,
    mlp_values: Optional[torch.Tensor] = None,
) -> dict:
    host = _unwrap_model(model)
    remove_trainable_gates(host, remove_params=False)
    remove_fixed_gates(host)

    layers = get_decoder_layers(model)
    n = len(layers)
    if n <= 0:
        raise RuntimeError("No decoder layers found for fixed gate attachment.")

    def _fit(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        t = x.detach().float().view(-1)
        if t.numel() < n:
            pad = torch.ones((n - t.numel(),), dtype=t.dtype)
            t = torch.cat([t, pad], dim=0)
        elif t.numel() > n:
            t = t[:n]
        return t

    attn = _fit(attn_values)
    mlp = _fit(mlp_values)
    if attn is not None:
        _register_buffer(host, _FIXED_ATTN, attn)
    if mlp is not None:
        _register_buffer(host, _FIXED_MLP, mlp)

    handles: list = []
    for li, layer in enumerate(layers):
        if attn is not None and hasattr(layer, "self_attn"):
            def _attn_hook(_module, _inputs, output, idx=li):
                gates = getattr(host, _FIXED_ATTN)
                gate = gates[idx]
                if isinstance(output, tuple) and output:
                    first = output[0]
                    if torch.is_tensor(first):
                        scaled = first * gate.to(device=first.device, dtype=first.dtype)
                        return (scaled, *output[1:])
                    return output
                if torch.is_tensor(output):
                    return output * gate.to(device=output.device, dtype=output.dtype)
                return output
            handles.append(layer.self_attn.register_forward_hook(_attn_hook))
        if mlp is not None and hasattr(layer, "mlp"):
            def _mlp_hook(_module, _inputs, output, idx=li):
                gates = getattr(host, _FIXED_MLP)
                gate = gates[idx]
                if torch.is_tensor(output):
                    return output * gate.to(device=output.device, dtype=output.dtype)
                return output
            handles.append(layer.mlp.register_forward_hook(_mlp_hook))

    setattr(host, _FIXED_HOOKS, handles)
    return {"num_layers": n}


def apply_learned_gates(
    model: nn.Module,
    gate_path: str | Path,
    *,
    threshold: float = 0.5,
    hard: bool = True,
    attn_only: bool = False,
    mlp_only: bool = False,
) -> dict:
    data = load_structured_gates(gate_path)

    def _read_probs(prefix: str) -> Optional[torch.Tensor]:
        probs = data.get(f"{prefix}_probs")
        if isinstance(probs, torch.Tensor):
            return probs.float()
        log_alpha = data.get(f"{prefix}_log_alpha")
        if isinstance(log_alpha, torch.Tensor):
            return torch.sigmoid(log_alpha.float())
        keep = data.get(f"{prefix}_keep_mask")
        if isinstance(keep, torch.Tensor):
            return keep.float()
        return None

    attn_probs = _read_probs("attn")
    mlp_probs = _read_probs("mlp")
    if attn_probs is None and mlp_probs is None:
        raise RuntimeError(f"Gate file has no usable attn/mlp fields: {gate_path}")

    th = float(threshold)
    attn_values = None if mlp_only else (attn_probs >= th).float() if (hard and attn_probs is not None) else attn_probs
    mlp_values = None if attn_only else (mlp_probs >= th).float() if (hard and mlp_probs is not None) else mlp_probs
    attach_fixed_gates(model, attn_values=attn_values, mlp_values=mlp_values)

    attn_keep = int(attn_values.sum().item()) if isinstance(attn_values, torch.Tensor) else None
    mlp_keep = int(mlp_values.sum().item()) if isinstance(mlp_values, torch.Tensor) else None
    return {
        "path": str(gate_path),
        "hard": bool(hard),
        "threshold": th,
        "attn_keep": attn_keep,
        "attn_total": int(attn_values.numel()) if isinstance(attn_values, torch.Tensor) else None,
        "mlp_keep": mlp_keep,
        "mlp_total": int(mlp_values.numel()) if isinstance(mlp_values, torch.Tensor) else None,
    }


def contiguous_upper_attn_drop_start(attn_keep_mask: torch.Tensor) -> Optional[int]:
    if attn_keep_mask is None:
        return None
    m = attn_keep_mask.detach().view(-1).to(torch.int64)
    n = int(m.numel())
    if n == 0:
        return None
    zeros = (m == 0).nonzero(as_tuple=False)
    if zeros.numel() == 0:
        return None
    start = int(zeros[0, 0].item())
    if start > 0 and bool((m[:start] == 1).all()) and bool((m[start:] == 0).all()):
        return start
    if start == 0 and bool((m == 0).all()):
        return 0
    return None
