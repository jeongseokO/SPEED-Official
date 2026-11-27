#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cache-aware gradient checkpointing utilities for SPEED training.

This module provides custom gradient checkpointing that is compatible with use_cache=True,
allowing memory-efficient training while preserving KV cache and gradient flow.

Key Features:
- Compatible with use_cache=True (KV cache preserved)
- Compatible with Flash Attention 2 (no double recomputation issues)
- Full gradient flow maintained
- Memory efficient (hidden states recomputed in backward)

IMPORTANT: This implementation handles the KV cache correctly by:
1. In forward: cache is updated normally
2. In backward recomputation: we skip cache updates to prevent corruption
"""

from typing import Any, Tuple, Optional, List
import torch
import torch.nn as nn
from functools import wraps


class CacheAwareCheckpointFunction(torch.autograd.Function):
    """
    Custom checkpoint function that preserves KV cache during gradient computation.

    Key features:
    - Recomputes hidden states in backward pass (saves memory)
    - Preserves KV cache without recomputation (maintains SPEED efficiency)
    - Maintains full gradient flow (no detached gradients)
    - Works correctly with Flash Attention 2

    This solves the fundamental incompatibility between standard gradient checkpointing
    and use_cache=True in transformers.
    """

    @staticmethod
    def forward(ctx, run_function, preserve_rng_state, *args):
        """
        Forward pass: run the function and save minimal state for backward.

        Note: kwargs dict is passed as the last element of args because
        torch.autograd.Function.apply() only accepts positional arguments.
        """
        ctx.run_function = run_function
        ctx.preserve_rng_state = preserve_rng_state

        # Extract kwargs dict from args (passed as last positional argument due to .apply() limitation)
        if args and isinstance(args[-1], dict):
            kwargs = args[-1]
            args = args[:-1]
        else:
            kwargs = {}
        ctx.kwargs = kwargs

        # Compute the forward-start cache length (primarily for debugging).
        # We still derive from attention_mask when available because it reflects
        # the cache state before any layer ran. Backward recomputation will use
        # caller-provided values or derive per-layer lengths from the cache itself.
        #
        # attention_mask shape: [batch, 1, seq_len, past_len + seq_len]
        # So: initial_cache_seq_len = mask.shape[-1] - seq_len
        attention_mask = kwargs.get('attention_mask', None)
        seq_len = None
        for arg in args:
            if isinstance(arg, torch.Tensor) and arg.dim() >= 2:
                seq_len = arg.shape[1]  # [batch, seq_len, hidden_dim]
                break

        if attention_mask is not None and seq_len is not None:
            # Derive from attention mask shape and SAVE the mask shape for backward
            ctx.attention_mask_key_len = attention_mask.shape[-1]
            ctx.initial_cache_seq_len = ctx.attention_mask_key_len - seq_len
        else:
            ctx.attention_mask_key_len = None
            # Fallback to cache-based detection
            past_key_values = kwargs.get('past_key_values', None)
            if past_key_values is None:
                ctx.initial_cache_seq_len = 0
            elif hasattr(past_key_values, 'get_seq_length'):
                ctx.initial_cache_seq_len = past_key_values.get_seq_length()
            else:
                ctx.initial_cache_seq_len = 0

        # Save seq_len for backward
        ctx.seq_len = seq_len

        # CRITICAL: Clone the attention_mask tensor to ensure we have the correct
        # mask shape in backward, even if the original tensor is somehow modified
        if attention_mask is not None:
            ctx.saved_attention_mask = attention_mask.clone()
        else:
            ctx.saved_attention_mask = None

        # DEBUG: Print forward checkpoint info
        import os
        if os.environ.get('DEBUG_CHECKPOINT', '0') == '1':
            mask_shape = attention_mask.shape if attention_mask is not None else None
            print(f"[CKPT FWD] seq_len={seq_len}, mask_shape={mask_shape}, "
                  f"initial_cache_seq_len={ctx.initial_cache_seq_len}")

        # Save RNG states if needed (for dropout consistency)
        if preserve_rng_state:
            ctx.fwd_cpu_state = torch.get_rng_state()
            ctx.had_cuda = torch.cuda.is_available() and any(
                isinstance(arg, torch.Tensor) and arg.is_cuda for arg in args
            )
            if ctx.had_cuda:
                ctx.fwd_gpu_devices, ctx.fwd_gpu_states = get_device_states(*args)

        # Run forward pass WITH gradients (we need the graph for backward)
        # But we'll discard intermediate activations
        outputs = run_function(*args, **kwargs)

        # Separate tensors that need grad from others
        tensor_args = []
        ctx.tensor_indices = []
        ctx.non_tensor_args = {}

        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                tensor_args.append(arg)
                ctx.tensor_indices.append(i)
            else:
                ctx.non_tensor_args[i] = arg

        ctx.num_args = len(args)

        # Save tensor inputs for backward
        ctx.save_for_backward(*tensor_args)

        # Handle output - extract the hidden_states tensor
        if isinstance(outputs, tuple):
            ctx.output_structure = 'tuple'
            ctx.num_outputs = len(outputs)
        elif hasattr(outputs, 'last_hidden_state'):
            ctx.output_structure = 'dataclass'
        else:
            ctx.output_structure = 'tensor'

        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        """
        Backward pass: recompute forward to get activations, then compute gradients.

        IMPORTANT: We handle the KV cache by NOT writing to it during recomputation.
        The cache was already updated in the actual forward pass.
        """
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError(
                "Checkpointing is not compatible with .grad() or when an `inputs` parameter"
                " is passed to .backward(). Please use .backward() and make sure inputs "
                " don't require gradients."
            )

        # Restore saved tensors
        saved_tensors = ctx.saved_tensors

        # Reconstruct args
        args = [None] * ctx.num_args
        tensor_idx = 0
        for i in range(ctx.num_args):
            if i in ctx.tensor_indices:
                args[i] = saved_tensors[tensor_idx].detach().requires_grad_(
                    saved_tensors[tensor_idx].requires_grad
                )
                tensor_idx += 1
            else:
                args[i] = ctx.non_tensor_args[i]

        # Modify kwargs to prevent cache modification during recomputation
        kwargs = dict(ctx.kwargs)

        # CRITICAL: For backward recomputation, we must handle the KV cache carefully.
        # Key insight: use_cache=False tells LlamaAttention to READ from cache but NOT WRITE.
        # This prevents cache corruption while allowing correct attention computation.
        if 'use_cache' in kwargs:
            kwargs['use_cache'] = False  # Read-only mode: don't modify cache in recomputation

        # Use saved attention_mask to ensure consistency with forward pass
        if ctx.saved_attention_mask is not None:
            kwargs['attention_mask'] = ctx.saved_attention_mask

        # NOTE: Do not override _initial_cache_seq_len here.
        # Layer code can derive the correct past length from the cache itself
        # (and/or use a caller-provided _initial_cache_seq_len), avoiding
        # per-layer cache length mismatches in backward recomputation.

        # Restore RNG state for dropout consistency
        if ctx.preserve_rng_state:
            rng_devices = []
            if ctx.had_cuda:
                rng_devices = ctx.fwd_gpu_devices

            with torch.random.fork_rng(devices=rng_devices, enabled=ctx.preserve_rng_state):
                if ctx.preserve_rng_state:
                    torch.set_rng_state(ctx.fwd_cpu_state)
                    if ctx.had_cuda:
                        set_device_states(ctx.fwd_gpu_devices, ctx.fwd_gpu_states)

                # Recompute forward with gradients enabled
                with torch.enable_grad():
                    outputs = ctx.run_function(*args, **kwargs)
        else:
            with torch.enable_grad():
                outputs = ctx.run_function(*args, **kwargs)

        # Extract output tensors for backward
        if ctx.output_structure == 'tuple':
            output_tensors = [o for o in outputs if isinstance(o, torch.Tensor) and o.requires_grad]
        elif ctx.output_structure == 'dataclass':
            # For model outputs like BaseModelOutputWithPast
            output_tensors = []
            if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
                if outputs.last_hidden_state.requires_grad:
                    output_tensors.append(outputs.last_hidden_state)
        else:
            output_tensors = [outputs] if outputs.requires_grad else []

        # Filter grad_outputs to match output_tensors
        grad_outputs_filtered = []
        for go in grad_outputs:
            if isinstance(go, torch.Tensor):
                grad_outputs_filtered.append(go)

        if not output_tensors:
            # No tensors require gradients
            # +1 for kwargs dict passed as last positional arg
            return (None, None) + tuple(None for _ in range(ctx.num_args)) + (None,)

        # Compute gradients
        torch.autograd.backward(output_tensors, grad_outputs_filtered[:len(output_tensors)])

        # Collect gradients for input tensors
        grads = [None, None]  # For run_function and preserve_rng_state
        for i in range(ctx.num_args):
            if i in ctx.tensor_indices:
                idx = ctx.tensor_indices.index(i)
                tensor = saved_tensors[idx]
                if tensor.requires_grad:
                    # Find the corresponding detached tensor
                    detached = args[i]
                    grads.append(detached.grad if detached.grad is not None else None)
                else:
                    grads.append(None)
            else:
                grads.append(None)

        # Add None for kwargs dict passed as last positional arg
        grads.append(None)

        return tuple(grads)


def get_device_states(*args) -> Tuple[Tuple[torch.device, ...], Tuple[torch.Tensor, ...]]:
    """
    Get RNG states for all CUDA devices used by the input tensors.
    """
    devices = []
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.is_cuda:
            device = arg.device
            if device not in devices:
                devices.append(device)

    if not devices:
        return (), ()

    states = []
    for device in devices:
        with torch.cuda.device(device):
            states.append(torch.cuda.get_rng_state())

    return tuple(devices), tuple(states)


def set_device_states(devices: Tuple[torch.device, ...], states: Tuple[torch.Tensor, ...]) -> None:
    """
    Set RNG states for specified CUDA devices.
    """
    for device, state in zip(devices, states):
        with torch.cuda.device(device):
            torch.cuda.set_rng_state(state)


def checkpoint_with_cache(
    function,
    *args,
    preserve_rng_state: bool = True,
    **kwargs
):
    """
    Cache-aware gradient checkpointing wrapper.

    This function provides similar interface to torch.utils.checkpoint.checkpoint
    but preserves KV cache, making it compatible with use_cache=True.

    IMPORTANT: During backward recomputation, use_cache is automatically set to False
    to prevent cache corruption. The cache already has correct values from forward.

    Args:
        function: The module or function to checkpoint
        *args: Positional arguments to pass to the function
        preserve_rng_state: Whether to preserve RNG state (default: True for dropout)
        **kwargs: Keyword arguments to pass to the function

    Returns:
        Output of the function (hidden_states, past_key_values, ...)

    Example:
        >>> # In transformer layer forward
        >>> if self.gradient_checkpointing and self.training:
        >>>     hidden_states = checkpoint_with_cache(
        >>>         layer.__call__,
        >>>         hidden_states,
        >>>         attention_mask=attention_mask,
        >>>         past_key_values=past_key_values,
        >>>         use_cache=True,  # Will be False in backward recomputation
        >>>     )
    """
    return CacheAwareCheckpointFunction.apply(
        function, preserve_rng_state, *args, kwargs
    )


def should_use_checkpoint(model: nn.Module) -> bool:
    """
    Check if gradient checkpointing should be used.

    Args:
        model: The model to check

    Returns:
        True if checkpointing is enabled and model is in training mode
    """
    return (
        getattr(model, "gradient_checkpointing", False)
        and model.training
    )


# Alternative implementation using torch.utils.checkpoint with modifications
def checkpoint_layer_with_cache(
    layer_fn,
    hidden_states: torch.Tensor,
    **kwargs
) -> torch.Tensor:
    """
    Alternative checkpoint implementation using a simpler approach.

    This version:
    1. Runs forward normally (cache gets updated)
    2. In backward, recomputes without updating cache

    Args:
        layer_fn: The layer forward function
        hidden_states: Input hidden states
        **kwargs: Additional arguments (attention_mask, past_key_values, etc.)

    Returns:
        Output hidden states
    """

    class LayerCheckpoint(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden_states, *flat_kwargs_values):
            # Reconstruct kwargs from flattened values
            kwargs_keys = ctx.kwargs_keys
            kwargs = dict(zip(kwargs_keys, flat_kwargs_values))

            # Run forward normally
            with torch.no_grad():
                output = layer_fn(hidden_states, **kwargs)

            # Save for backward
            ctx.save_for_backward(hidden_states)
            ctx.kwargs = kwargs
            ctx.layer_fn = layer_fn

            # Handle output type
            if isinstance(output, tuple):
                ctx.output_is_tuple = True
                return output[0]  # Return hidden_states
            else:
                ctx.output_is_tuple = False
                return output

        @staticmethod
        def backward(ctx, grad_output):
            hidden_states, = ctx.saved_tensors
            kwargs = ctx.kwargs

            # Modify kwargs for recomputation
            recompute_kwargs = dict(kwargs)
            if 'use_cache' in recompute_kwargs:
                recompute_kwargs['use_cache'] = False

            # Recompute with gradients
            hidden_states = hidden_states.detach().requires_grad_(True)

            with torch.enable_grad():
                output = ctx.layer_fn(hidden_states, **recompute_kwargs)
                if isinstance(output, tuple):
                    output_tensor = output[0]
                else:
                    output_tensor = output

            # Compute gradients
            torch.autograd.backward(output_tensor, grad_output)

            # Return gradients
            return (hidden_states.grad,) + tuple(None for _ in ctx.kwargs)

    # Flatten kwargs for autograd.Function
    LayerCheckpoint.kwargs_keys = list(kwargs.keys())
    return LayerCheckpoint.apply(hidden_states, *kwargs.values())


__all__ = [
    "checkpoint_with_cache",
    "should_use_checkpoint",
    "CacheAwareCheckpointFunction",
    "checkpoint_layer_with_cache",
]
