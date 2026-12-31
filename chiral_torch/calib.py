# SPDX-License-Identifier: MIT
"""Activation-importance (diagonal input second moment ``E[x^2]``) calibration helper."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from .codebooks import BLOCK_SIZE
from .nn import _should_skip


def _infer_model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def _move_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    return obj


def _run_forward(model: nn.Module, batch: Any) -> None:
    if isinstance(batch, Mapping):
        model(**batch)
    elif isinstance(batch, torch.Tensor):
        model(batch)
    elif isinstance(batch, (tuple, list)):
        model(*batch)
    else:
        raise TypeError(
            f"Unsupported calibration batch type {type(batch).__name__}; "
            "expected Tensor, Mapping, tuple, or list."
        )


def collect_activation_importance(
    model: nn.Module,
    inputs: Iterable[Any],
    skip_modules: Sequence[str] = ("lm_head",),
    max_tokens: int = 4096,
    min_in_features: int = BLOCK_SIZE,
    device: Optional[torch.device] = None,
    accumulate_on_cpu: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collect per-layer diagonal input second moments ``E[x^2]`` via forward pre-hooks.

    Args:
        model: Model whose eligible ``nn.Linear`` layers are instrumented.
        inputs: Iterable of calibration batches (``Tensor``, ``Mapping`` forwarded as
            ``model(**batch)``, or ``tuple``/``list`` forwarded as ``model(*batch)``).
        skip_modules: Layer names (full or leaf) excluded from calibration.
        max_tokens: Maximum number of input tokens accumulated per layer (default 4096).
        min_in_features: Minimum ``in_features`` required to instrument a layer.
        device: Optional device to move batches onto (defaults to model's first parameter device).
        accumulate_on_cpu: If ``True``, move flattened activations to CPU before
            accumulating in ``float64`` (saves VRAM on very large models).

    Returns:
        Dictionary mapping module name to 1D ``float32`` CPU tensor of shape
        ``(in_features,)`` containing ``E[x^2]``.
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    target_device = _infer_model_device(model) if device is None else torch.device(device)
    sums: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    def _make_hook(name: str, in_features: int):
        def _hook(_mod: nn.Module, args: tuple) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            seen = counts.get(name, 0)
            remaining = max_tokens - seen
            if remaining <= 0:
                return
            x = args[0].detach()
            if x.numel() == 0:
                return
            x_2d = x.reshape(-1, in_features)
            if x_2d.shape[0] > remaining:
                x_2d = x_2d[:remaining]
            if accumulate_on_cpu:
                x_2d = x_2d.cpu()
            sq = x_2d.to(torch.float64).pow(2).sum(dim=0)
            if name not in sums:
                sums[name] = sq
            else:
                sums[name].add_(sq)
            counts[name] = seen + x_2d.shape[0]

        return _hook

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if _should_skip(name, skip_modules):
            continue
        if module.in_features < min_in_features or module.in_features % BLOCK_SIZE != 0:
            continue
        handles.append(module.register_forward_pre_hook(_make_hook(name, module.in_features)))

    if not handles:
        return {}

    # Record per-submodule training flags (preorder) so mixed train/eval states survive.
    training_states = {m: m.training for m in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            for batch in inputs:
                if len(counts) == len(handles) and all(c >= max_tokens for c in counts.values()):
                    break
                moved = _move_to_device(batch, target_device)
                _run_forward(model, moved)
    finally:
        for h in handles:
            h.remove()
        for m, state in training_states.items():
            m.train(state)

    importance_map: Dict[str, torch.Tensor] = {}
    for name, sq_sum in sums.items():
        cnt = counts.get(name, 0)
        if cnt > 0:
            importance_map[name] = (sq_sum / float(cnt)).to(device="cpu", dtype=torch.float32)
    return importance_map
