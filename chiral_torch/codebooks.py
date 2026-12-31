# SPDX-License-Identifier: MIT
"""Analytical mirrored-coset codebooks and E5M3 scale tables for Chiral formats.

All constants match ``reference/chiral_ref.py`` and ``reference/chiral_format.h``
exactly. Tables are cached per ``(device, dtype)``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

BLOCK_SIZE: int = 32
BLOCK_BYTES_35: int = 14
BLOCK_BYTES_45: int = 18
E5M3_MAX_CODE: int = 247


def _mirror(row: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(-level for level in reversed(row))


def _cosets(*rows: Tuple[int, ...]) -> Tuple[Tuple[int, ...], ...]:
    return rows + tuple(_mirror(row) for row in reversed(rows))


MC35_REG: Tuple[Tuple[int, ...], ...] = _cosets(
    (-31, -17, -10, -4, 1, 6, 12, 19),
    (-26, -15, -9, -3, 2, 7, 13, 22),
)
MC35_Z0: Tuple[Tuple[int, ...], ...] = _cosets(
    (-31, -18, -10, -3, 0, 6, 13, 23),
    (-26, -10, -4, -1, 0, 2, 7, 16),
)
MC45_4X1: Tuple[Tuple[int, ...], ...] = _cosets(
    (-52, -37, -29, -22, -17, -12, -7, -3, 1, 5, 10, 14, 19, 25, 32, 43),
)

_SCALE_MANTISSA: Tuple[int, ...] = tuple(c if c < 8 else 8 + (c & 7) for c in range(248))
_SCALE_POWER: Tuple[int, ...] = tuple(-17 if c < 8 else (c >> 3) - 18 for c in range(248))
_SCALE_FLOATS: Tuple[float, ...] = tuple(
    float(_SCALE_MANTISSA[c]) * (2.0 ** _SCALE_POWER[c]) for c in range(248)
) + (0.0,) * 8

_SCALE_EDGES_35: Tuple[float, ...] = tuple(
    15.5 * (_SCALE_FLOATS[c] + _SCALE_FLOATS[c + 1]) for c in range(247)
)
_SCALE_EDGES_45: Tuple[float, ...] = tuple(
    26.0 * (_SCALE_FLOATS[c] + _SCALE_FLOATS[c + 1]) for c in range(247)
)

_E5M3_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_CODEBOOK_CACHE: Dict[Tuple[str, torch.device, torch.dtype], torch.Tensor] = {}
_MIDPOINT_CACHE: Dict[Tuple[str, torch.device, torch.dtype], torch.Tensor] = {}
_EDGES_CACHE: Dict[Tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def normalize_format(fmt: str) -> str:
    """Canonicalize format name to ``'chiral_35'`` or ``'chiral_45'``."""
    key = fmt.lower().replace("-", "_")
    if key in ("chiral_35", "chiral35", "35", "mc35_z0"):
        return "chiral_35"
    if key in ("chiral_45", "chiral45", "45", "mc45_4x1"):
        return "chiral_45"
    raise ValueError(f"Unsupported Chiral format {fmt!r}; expected 'chiral_35' or 'chiral_45'.")


def format_block_bytes(fmt: str) -> int:
    """Return wire bytes per 32-weight block (14 for Chiral-3.5, 18 for Chiral-4.5)."""
    return BLOCK_BYTES_35 if normalize_format(fmt) == "chiral_35" else BLOCK_BYTES_45


def get_e5m3_table(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return cached 256-entry E5M3 scale lookup table (reserved 248..255 decode to 0.0)."""
    device = torch.device(device)
    key = (device, dtype)
    table = _E5M3_CACHE.get(key)
    if table is None:
        table = torch.tensor(_SCALE_FLOATS, device=device, dtype=dtype)
        _E5M3_CACHE[key] = table
    return table


def e5m3_to_float(codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode unsigned E5M3 scale byte tensor to floating-point values."""
    table = get_e5m3_table(codes.device, dtype=dtype)
    return table[codes.to(torch.long)]


def get_codebook(
    fmt: str, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return cached integer codebook levels.

    - ``chiral_35``: shape ``(2, 4, 8)`` where dim 0 selects ``0=reg``, ``1=z0``.
    - ``chiral_45``: shape ``(2, 16)``.
    """
    fmt = normalize_format(fmt)
    device = torch.device(device)
    key = (fmt, device, dtype)
    table = _CODEBOOK_CACHE.get(key)
    if table is None:
        if fmt == "chiral_35":
            table = torch.tensor([MC35_REG, MC35_Z0], device=device, dtype=dtype)
        else:
            table = torch.tensor(MC45_4X1, device=device, dtype=dtype)
        _CODEBOOK_CACHE[key] = table
    return table


def get_unit_midpoints(
    fmt: str, device: torch.device, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Return cached unscaled decision midpoints ``0.5 * (row[k] + row[k + 1])``.

    - ``chiral_35``: shape ``(2, 4, 7)`` where dim 0 selects ``0=reg``, ``1=z0``.
    - ``chiral_45``: shape ``(2, 15)``.
    """
    fmt = normalize_format(fmt)
    device = torch.device(device)
    key = (fmt, device, dtype)
    mids = _MIDPOINT_CACHE.get(key)
    if mids is None:
        cb = get_codebook(fmt, device=device, dtype=dtype)
        mids = 0.5 * (cb[..., :-1] + cb[..., 1:])
        _MIDPOINT_CACHE[key] = mids
    return mids


def get_scale_edges(
    fmt: str, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return cached 247 E5M3 scale midpoint edges for candidate center lookup."""
    fmt = normalize_format(fmt)
    device = torch.device(device)
    key = (fmt, device, dtype)
    edges = _EDGES_CACHE.get(key)
    if edges is None:
        raw = _SCALE_EDGES_35 if fmt == "chiral_35" else _SCALE_EDGES_45
        edges = torch.tensor(raw, device=device, dtype=dtype)
        _EDGES_CACHE[key] = edges
    return edges
