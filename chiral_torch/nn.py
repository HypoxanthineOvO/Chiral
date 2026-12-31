# SPDX-License-Identifier: MIT
"""PyTorch module wrappers for Chiral-3.5 and Chiral-4.5 quantized linear layers."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .codebooks import BLOCK_SIZE, format_block_bytes, normalize_format
from .quant import (
    dequantize_chiral_35,
    dequantize_chiral_45,
    quantize_chiral_35,
    quantize_chiral_45,
)


@dataclass
class ChiralConfig:
    """Configuration for quantizing linear layers with Chiral-3.5 or Chiral-4.5."""

    fmt: str = "chiral_35"
    packed: bool = True
    chunk_size: int = 0
    skip_modules: Tuple[str, ...] = ("lm_head",)
    min_in_features: int = BLOCK_SIZE
    compute_dtype: Optional[torch.dtype] = None

    def __post_init__(self) -> None:
        self.fmt = normalize_format(self.fmt)
        if self.chunk_size < 0:
            raise ValueError(f"chunk_size must be >= 0, got {self.chunk_size}")
        if self.min_in_features < 0:
            raise ValueError(f"min_in_features must be >= 0, got {self.min_in_features}")
        self.skip_modules = tuple(self.skip_modules)

    @property
    def block_bytes(self) -> int:
        return format_block_bytes(self.fmt)

    @property
    def bpw(self) -> float:
        return (self.block_bytes * 8) / float(BLOCK_SIZE)


def _should_skip(name: str, skip_modules: Sequence[str]) -> bool:
    if not skip_modules:
        return False
    leaf = name.rsplit(".", 1)[-1]
    for pattern in skip_modules:
        if name == pattern or leaf == pattern or name.endswith(f".{pattern}"):
            return True
    return False


def _set_submodule(root: nn.Module, name: str, module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


class ChiralLinear(nn.Module):
    """Quantized drop-in replacement for ``nn.Linear`` using Chiral-3.5 or Chiral-4.5.

    Supports two storage modes:
    - ``packed=True`` (default): stores packed ``uint8`` wire bytes
      (``14/32`` or ``18/32`` bytes per weight) and dequantizes on-the-fly in
      ``forward`` (optionally chunked along output rows via ``chunk_size``).
    - ``packed=False``: stores pre-dequantized floating-point weights for fast
      PTQ perplexity and benchmark evaluation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        fmt: str = "chiral_35",
        packed: bool = True,
        chunk_size: int = 0,
        compute_dtype: Optional[torch.dtype] = None,
        device: Optional[Union[torch.device, str]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or in_features % BLOCK_SIZE != 0:
            raise ValueError(
                f"in_features must be a positive multiple of {BLOCK_SIZE}, got {in_features}"
            )
        if out_features <= 0:
            raise ValueError(f"out_features must be positive, got {out_features}")
        if chunk_size < 0:
            raise ValueError(f"chunk_size must be >= 0, got {chunk_size}")

        self.in_features = in_features
        self.out_features = out_features
        self.fmt = normalize_format(fmt)
        self.packed = bool(packed)
        self.chunk_size = int(chunk_size)
        self.compute_dtype = compute_dtype
        self._block_bytes = format_block_bytes(self.fmt)
        self._packed_cols = (in_features // BLOCK_SIZE) * self._block_bytes

        buf_dtype = dtype if dtype is not None else (
            compute_dtype if compute_dtype is not None else torch.float32
        )
        if self.packed:
            self.register_buffer(
                "weight_packed",
                torch.zeros((out_features, self._packed_cols), device=device, dtype=torch.uint8),
            )
            self.register_buffer("weight", None)
        else:
            self.register_buffer("weight_packed", None)
            self.register_buffer(
                "weight",
                torch.zeros((out_features, in_features), device=device, dtype=buf_dtype),
            )

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((out_features,), device=device, dtype=buf_dtype),
            )
        else:
            self.register_buffer("bias", None)

    @property
    def bpw(self) -> float:
        return (self._block_bytes * 8) / float(BLOCK_SIZE)

    @property
    def weight_nbytes(self) -> int:
        buf = self.weight_packed if self.packed else self.weight
        return 0 if buf is None else buf.numel() * buf.element_size()

    def dequantize_weight(
        self,
        dtype: Optional[torch.dtype] = None,
        row_start: int = 0,
        row_end: Optional[int] = None,
    ) -> torch.Tensor:
        """Return dequantized weight tensor (or row slice) in ``dtype``."""
        target_dtype = dtype if dtype is not None else (
            self.compute_dtype if self.compute_dtype is not None else torch.float32
        )
        if not self.packed:
            w = self.weight if row_end is None and row_start == 0 else self.weight[row_start:row_end]
            return w if w.dtype == target_dtype else w.to(target_dtype)

        wp = (
            self.weight_packed
            if row_end is None and row_start == 0
            else self.weight_packed[row_start:row_end]
        )
        out_rows = wp.shape[0]
        deq_fn = dequantize_chiral_35 if self.fmt == "chiral_35" else dequantize_chiral_45
        return deq_fn(wp, out_shape=(out_rows, self.in_features), dtype=target_dtype)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        fmt: str = "chiral_35",
        importance: Optional[torch.Tensor] = None,
        packed: bool = True,
        chunk_size: int = 0,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "ChiralLinear":
        """Quantize an ``nn.Linear`` layer into a ``ChiralLinear`` module."""
        fmt = normalize_format(fmt)
        w = linear.weight.detach()
        bias_tensor = None if linear.bias is None else linear.bias.detach().clone()
        target_dtype = compute_dtype if compute_dtype is not None else w.dtype

        quant_fn = quantize_chiral_35 if fmt == "chiral_35" else quantize_chiral_45
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=bias_tensor is not None,
            fmt=fmt,
            packed=packed,
            chunk_size=chunk_size,
            compute_dtype=compute_dtype,
            device=w.device,
            dtype=target_dtype,
        )

        if packed:
            mod.weight_packed.copy_(quant_fn(w, importance=importance, return_dequant=False))
        else:
            _, deq = quant_fn(w, importance=importance, return_dequant=True)
            mod.weight.copy_(deq.to(target_dtype))

        if bias_tensor is not None:
            mod.bias.copy_(bias_tensor.to(device=w.device, dtype=target_dtype))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.compute_dtype if self.compute_dtype is not None else x.dtype
        x_in = x if x.dtype == target_dtype else x.to(target_dtype)
        bias = None
        if self.bias is not None:
            bias = self.bias if self.bias.dtype == target_dtype else self.bias.to(target_dtype)

        if not self.packed:
            w = self.weight if self.weight.dtype == target_dtype else self.weight.to(target_dtype)
            return F.linear(x_in, w, bias)

        if self.chunk_size > 0 and self.chunk_size < self.out_features:
            outs = []
            for start in range(0, self.out_features, self.chunk_size):
                end = min(start + self.chunk_size, self.out_features)
                w_chunk = self.dequantize_weight(dtype=target_dtype, row_start=start, row_end=end)
                b_chunk = None if bias is None else bias[start:end]
                outs.append(F.linear(x_in, w_chunk, b_chunk))
            return torch.cat(outs, dim=-1)

        w_full = self.dequantize_weight(dtype=target_dtype)
        return F.linear(x_in, w_full, bias)

    def extra_repr(self) -> str:
        parts = [
            f"in_features={self.in_features}",
            f"out_features={self.out_features}",
            f"bias={self.bias is not None}",
            f"fmt={self.fmt!r}",
            f"bpw={self.bpw:.2f}",
            f"packed={self.packed}",
        ]
        if self.packed and self.chunk_size > 0:
            parts.append(f"chunk_size={self.chunk_size}")
        if self.compute_dtype is not None:
            parts.append(f"compute_dtype={self.compute_dtype}")
        return ", ".join(parts)


def _collect_shared_weight_module_ids(root: nn.Module) -> set[int]:
    """Return IDs of ``nn.Linear`` modules whose ``weight`` is shared with another module."""
    param_owners: Dict[int, set[int]] = {}
    ptr_owners: Dict[Tuple[str, int, int], set[int]] = {}

    for module in root.modules():
        mid = id(module)
        for _pname, param in module.named_parameters(recurse=False):
            if param is None:
                continue
            param_owners.setdefault(id(param), set()).add(mid)
            ptr = param.data_ptr()
            if ptr != 0:
                dev = param.device
                key = (dev.type, -1 if dev.index is None else dev.index, ptr)
                ptr_owners.setdefault(key, set()).add(mid)

    tied_linear_ids: set[int] = set()
    for module in root.modules():
        if not isinstance(module, nn.Linear):
            continue
        w = module.weight
        owners = param_owners.get(id(w), set())
        if len(owners) > 1:
            tied_linear_ids.add(id(module))
            continue
        ptr = w.data_ptr()
        if ptr != 0:
            dev = w.device
            key = (dev.type, -1 if dev.index is None else dev.index, ptr)
            if len(ptr_owners.get(key, set())) > 1:
                tied_linear_ids.add(id(module))

    return tied_linear_ids


def quantize_model(
    model: nn.Module,
    fmt: str = "chiral_35",
    importance_map: Optional[Mapping[str, torch.Tensor]] = None,
    skip_modules: Sequence[str] = ("lm_head",),
    packed: bool = True,
    min_in_features: int = BLOCK_SIZE,
    chunk_size: int = 0,
    compute_dtype: Optional[torch.dtype] = None,
    inplace: bool = True,
    return_stats: bool = False,
    allow_untie: bool = False,
) -> Union[nn.Module, Tuple[nn.Module, Dict[str, Any]]]:
    """Replace eligible ``nn.Linear`` layers in ``model`` with ``ChiralLinear``.

    Layers whose ``in_features < min_in_features``, ``in_features % 32 != 0``, or
    whose name matches ``skip_modules`` are left unchanged and recorded in the
    quantization stats dictionary (attached as ``model.chiral_stats`` and
    optionally returned when ``return_stats=True``).

    If multiple attribute paths alias the exact same ``nn.Linear`` instance,
    every alias is replaced with the same ``ChiralLinear`` instance (unless any
    alias matches ``skip_modules``, in which case all aliases are skipped).
    If an ``nn.Linear`` shares its ``weight`` parameter/storage with another
    distinct module (for example tied ``lm_head.weight`` and
    ``embed_tokens.weight``), it is skipped and recorded in ``skipped_tied``
    unless ``allow_untie=True``.
    """
    fmt = normalize_format(fmt)
    target_model = model if inplace else copy.deepcopy(model)

    # Group all attribute paths by unique nn.Linear instance to handle module aliasing.
    linear_aliases: Dict[int, list[Tuple[str, nn.Linear]]] = {}
    for name, module in target_model.named_modules(remove_duplicate=False):
        if isinstance(module, nn.Linear):
            linear_aliases.setdefault(id(module), []).append((name, module))

    tied_linear_ids = (
        set() if allow_untie else _collect_shared_weight_module_ids(target_model)
    )

    skipped_by_name = []
    skipped_too_small = []
    skipped_non_multiple = []
    skipped_tied = []
    quantized_names = []
    original_bytes = 0
    quantized_bytes = 0

    for mid, aliases in linear_aliases.items():
        names = [n for n, _ in aliases]
        module = aliases[0][1]

        if any(_should_skip(n, skip_modules) for n in names):
            skipped_by_name.extend(names)
            continue
        if module.in_features < min_in_features:
            skipped_too_small.extend(names)
            continue
        if module.in_features % BLOCK_SIZE != 0:
            skipped_non_multiple.extend(names)
            continue
        if mid in tied_linear_ids:
            skipped_tied.extend(names)
            continue

        imp = None
        if importance_map is not None:
            for n in names:
                if n in importance_map:
                    imp = importance_map[n]
                    break

        q_mod = ChiralLinear.from_linear(
            module,
            fmt=fmt,
            importance=imp,
            packed=packed,
            chunk_size=chunk_size,
            compute_dtype=compute_dtype,
        )
        orig_w = module.weight
        original_bytes += orig_w.numel() * orig_w.element_size()
        quantized_bytes += q_mod.weight_nbytes
        for n in names:
            _set_submodule(target_model, n, q_mod)
        quantized_names.append(names[0])

    stats: Dict[str, Any] = {
        "format": fmt,
        "packed": packed,
        "quantized_layers": len(quantized_names),
        "skipped_layers": (
            len(skipped_by_name)
            + len(skipped_too_small)
            + len(skipped_non_multiple)
            + len(skipped_tied)
        ),
        "skipped_by_name": skipped_by_name,
        "skipped_too_small": skipped_too_small,
        "skipped_non_multiple_of_32": skipped_non_multiple,
        "skipped_tied": skipped_tied,
        "original_weight_bytes": original_bytes,
        "quantized_weight_bytes": quantized_bytes,
        "compression_ratio": (
            float(original_bytes) / float(quantized_bytes) if quantized_bytes > 0 else 1.0
        ),
    }
    target_model.chiral_stats = stats  # type: ignore[attr-defined]
    if return_stats:
        return target_model, stats
    return target_model
