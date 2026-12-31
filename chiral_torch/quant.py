# SPDX-License-Identifier: MIT
"""Vectorized PyTorch pack/unpack, quantize/dequantize, and fake-quant for Chiral-3.5 and Chiral-4.5.

Matches ``reference/chiral_ref.py`` and ``reference/chiral_format.h`` bit-for-bit on both
CPU and CUDA, including:
- Exact E5M3 scale encoding/decoding and ``scale % 4 == 0`` ``z0`` bank switching (Chiral-3.5).
- Exact mirrored-coset tie-breaking (lowest selector, lowest scale, lower midpoint index).
- Subnormal, zero, negative-zero, NaN/Inf, and extreme-magnitude float32 handling.
- Exact per-block imatrix preprocessing and dyadic tie-resolution fallback for razor-thin ties.
"""

from __future__ import annotations

from bisect import bisect_left
from math import ldexp, sqrt
from struct import Struct
from typing import Optional, Sequence, Tuple, Union

import torch

from .codebooks import (
    BLOCK_BYTES_35,
    BLOCK_BYTES_45,
    BLOCK_SIZE,
    E5M3_MAX_CODE,
    MC35_REG,
    MC35_Z0,
    MC45_4X1,
    _SCALE_EDGES_35,
    _SCALE_EDGES_45,
    _SCALE_FLOATS,
    _SCALE_MANTISSA,
    _SCALE_POWER,
    e5m3_to_float,
    get_codebook,
    get_e5m3_table,
    get_scale_edges,
    get_unit_midpoints,
)

# Default chunk size (in 32-weight blocks) balances peak VRAM and GPU occupancy.
_DEFAULT_CHUNK_BLOCKS = 65536
_TIE_REL_TOL = 1e-11

_F32 = Struct("<f")
_U32 = Struct("<I")


# ---------------------------------------------------------------------------
# Exact scalar tie-resolution helpers (invoked only for flagged near-tie blocks)
# ---------------------------------------------------------------------------

def _scalar_float_bits(value: float) -> int:
    value = float(value)
    try:
        return _U32.unpack(_F32.pack(value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def _scalar_float_parts(bits: int) -> Tuple[int, int]:
    exponent = (bits >> 23) & 255
    fraction = bits & 0x7FFFFF
    mantissa = fraction + (0x800000 if exponent else 0)
    return (-mantissa if bits >> 31 else mantissa, exponent - 150 if exponent else -149)


def _exact_block_importance(
    values: Tuple[float, ...], raw_bits: Optional[Tuple[int, ...]]
) -> Optional[Tuple[int, ...]]:
    if raw_bits is None:
        return None
    if any(b >= 0x7F800000 and b != 0x80000000 for b in raw_bits):
        return None
    raw = tuple(ldexp(*_scalar_float_parts(b)) for b in raw_bits)
    positive = sum(w > 0 for w in raw)
    sum_sq, sum_w = 0.0, 0.0
    for v, w in zip(values, raw):
        sum_sq += v * v
        sum_w += w
    if positive == 0 or sum_sq == 0.0:
        return None
    floor = 0.05 * (sum_w / positive)
    sigma2 = 2.0 * sum_sq / 32.0
    adjusted = [(w + floor) * sqrt(sigma2 + v * v) for w, v in zip(raw, values)]
    peak = max(adjusted)
    return tuple(_scalar_float_bits(w / peak) for w in adjusted)


def _exact_quantize_one_block(
    width: int, x_vals: Sequence[float], imp_vals: Optional[Sequence[float]]
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
    """Exact dyadic-integer block encoder matching ``reference/chiral_ref.py``."""
    bits = tuple(_scalar_float_bits(v) for v in x_vals)
    raw_bits = None if imp_vals is None else tuple(_scalar_float_bits(v) for v in imp_vals)
    group = 8 if width == 3 else 4
    peak_bits = max(b & 0x7FFFFFFF for b in bits)
    if peak_bits == 0 or peak_bits >= 0x7F800000:
        return 0, (0,) * (32 // group), (0,) * 32

    parts = tuple(_scalar_float_parts(b) for b in bits)
    values = tuple(ldexp(*part) for part in parts)
    weight_bits = _exact_block_importance(values, raw_bits)
    if weight_bits is None:
        weight_bits = (0x3F800000,) * 32
    weights = tuple(_scalar_float_parts(b) for b in weight_bits)

    peak = max(abs(v) for v in values)
    edges = _SCALE_EDGES_35 if width == 3 else _SCALE_EDGES_45
    center = bisect_left(edges, peak)
    if center < len(edges) and (center & 1) and peak == edges[center]:
        center += 1
    center = max(1, center)

    best_score = None
    best_code = 1
    best_selectors: Tuple[int, ...] = (0,) * (32 // group)
    best_indices: Tuple[int, ...] = (0,) * 32

    for code in range(max(1, center - 12), min(E5M3_MAX_CODE, center + 4) + 1):
        sm, sp = _SCALE_MANTISSA[code], _SCALE_POWER[code]
        half_scale = 0.5 * _SCALE_FLOATS[code]
        if width == 4:
            rows = MC45_4X1
        else:
            rows = MC35_Z0 if code % 4 == 0 else MC35_REG
        midpoints = [
            tuple(half_scale * (a + b) for a, b in zip(row, row[1:])) for row in rows
        ]
        selectors = []
        indices = []
        total = 0
        for start in range(0, 32, group):
            group_best = None
            selector = 0
            group_indices: Sequence[int] = ()
            for h, (row, cuts) in enumerate(zip(rows, midpoints)):
                score = 0
                chosen = []
                for j in range(start, start + group):
                    k = bisect_left(cuts, values[j])
                    chosen.append(k)
                    y = sm * row[k]
                    xm, xp = parts[j]
                    wm, wp = weights[j]
                    score += (wm * y * y) << (wp + 2 * sp + 320)
                    score -= (wm * xm * y) << (wp + xp + sp + 1 + 320)
                if group_best is None or score < group_best:
                    group_best = score
                    selector = h
                    group_indices = chosen
            total += group_best  # type: ignore[operator]
            selectors.append(selector)
            indices.extend(group_indices)
        if best_score is None or total < best_score:
            best_score = total
            best_code = code
            best_selectors = tuple(selectors)
            best_indices = tuple(indices)

    return best_code, best_selectors, best_indices


# ---------------------------------------------------------------------------
# Wire pack / unpack helpers
# ---------------------------------------------------------------------------

def _validate_pack_args(
    width: int,
    scale: torch.Tensor,
    selectors: torch.Tensor,
    indices: torch.Tensor,
) -> Tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor]:
    group = 8 if width == 3 else 4
    num_groups = BLOCK_SIZE // group
    selector_mask = (1 << (5 - width)) - 1
    index_mask = (1 << width) - 1

    lead = scale.shape
    if selectors.shape != (*lead, num_groups):
        raise ValueError(
            f"selectors shape {tuple(selectors.shape)} does not match expected {(*lead, num_groups)}"
        )
    if indices.shape != (*lead, BLOCK_SIZE):
        raise ValueError(
            f"indices shape {tuple(indices.shape)} does not match expected {(*lead, BLOCK_SIZE)}"
        )

    s = scale.to(torch.int32)
    sel = selectors.to(torch.int32)
    idx = indices.to(torch.int32)

    if ((s < 0) | (s > 255)).any():
        raise ValueError("scale codes must be in [0, 255]")
    if ((sel < 0) | (sel > selector_mask)).any():
        raise ValueError(f"selectors must be in [0, {selector_mask}]")
    if ((idx < 0) | (idx > index_mask)).any():
        raise ValueError(f"indices must be in [0, {index_mask}]")

    return lead, s, sel, idx


def pack_chiral_35(
    scale: torch.Tensor, selectors: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Pack Chiral-3.5 fields into 14-byte ``uint8`` blocks.

    Args:
        scale: Unsigned scale bytes of shape ``(...)`` in ``[0, 255]``.
        selectors: 4 group coset selectors per block of shape ``(..., 4)`` in ``[0, 3]``.
        indices: 32 level indices per block of shape ``(..., 32)`` in ``[0, 7]``.

    Returns:
        Packed ``uint8`` tensor of shape ``(..., 14)``.
    """
    lead, s, sel, idx = _validate_pack_args(3, scale, selectors, indices)
    return _pack_chiral_35_unchecked(lead, s, sel, idx)


def _pack_chiral_35_unchecked(
    lead: torch.Size, s: torch.Tensor, sel: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    sel_byte = (
        sel[..., 0] | (sel[..., 1] << 2) | (sel[..., 2] << 4) | (sel[..., 3] << 6)
    )
    g = idx.reshape(*lead, 4, 8)
    b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 0x3) << 6)
    b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 0x1) << 7)
    b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
    qs = torch.stack((b0, b1, b2), dim=-1).reshape(*lead, 12)
    return torch.cat(
        (s.unsqueeze(-1), sel_byte.unsqueeze(-1), qs), dim=-1
    ).to(torch.uint8)


def unpack_chiral_35(
    packed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 14-byte Chiral-3.5 ``uint8`` blocks into ``(scale, selectors, indices)``.

    Args:
        packed: ``uint8`` tensor of shape ``(..., 14)``.

    Returns:
        Tuple ``(scale, selectors, indices)`` of ``uint8`` tensors with shapes
        ``(...,)``, ``(..., 4)``, and ``(..., 32)``.
    """
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must have dtype torch.uint8, got {packed.dtype}")
    if packed.ndim < 1 or packed.shape[-1] != BLOCK_BYTES_35:
        raise ValueError(
            f"packed must have last dimension {BLOCK_BYTES_35}, got {tuple(packed.shape)}"
        )
    lead = packed.shape[:-1]
    scale = packed[..., 0]
    sel_byte = packed[..., 1].to(torch.int32)
    selectors = torch.stack(
        (
            sel_byte & 0x3,
            (sel_byte >> 2) & 0x3,
            (sel_byte >> 4) & 0x3,
            (sel_byte >> 6) & 0x3,
        ),
        dim=-1,
    ).to(torch.uint8)

    qs = packed[..., 2:].reshape(*lead, 4, 3).to(torch.int32)
    b0, b1, b2 = qs[..., 0], qs[..., 1], qs[..., 2]
    indices = torch.stack(
        (
            b0 & 0x7,
            (b0 >> 3) & 0x7,
            ((b0 >> 6) & 0x3) | ((b1 & 0x1) << 2),
            (b1 >> 1) & 0x7,
            (b1 >> 4) & 0x7,
            ((b1 >> 7) & 0x1) | ((b2 & 0x3) << 1),
            (b2 >> 2) & 0x7,
            (b2 >> 5) & 0x7,
        ),
        dim=-1,
    ).reshape(*lead, BLOCK_SIZE).to(torch.uint8)
    return scale, selectors, indices


def pack_chiral_45(
    scale: torch.Tensor, selectors: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Pack Chiral-4.5 fields into 18-byte ``uint8`` blocks.

    Args:
        scale: Unsigned scale bytes of shape ``(...)`` in ``[0, 255]``.
        selectors: 8 group mirror selectors per block of shape ``(..., 8)`` in ``[0, 1]``.
        indices: 32 level indices per block of shape ``(..., 32)`` in ``[0, 15]``.

    Returns:
        Packed ``uint8`` tensor of shape ``(..., 18)``.
    """
    lead, s, sel, idx = _validate_pack_args(4, scale, selectors, indices)
    return _pack_chiral_45_unchecked(lead, s, sel, idx)


def _pack_chiral_45_unchecked(
    lead: torch.Size, s: torch.Tensor, sel: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    sel_byte = torch.zeros(lead, device=s.device, dtype=torch.int32)
    for g in range(8):
        sel_byte = sel_byte | (sel[..., g] << g)
    qs = idx[..., 0::2] | (idx[..., 1::2] << 4)
    return torch.cat(
        (s.unsqueeze(-1), sel_byte.unsqueeze(-1), qs), dim=-1
    ).to(torch.uint8)


def unpack_chiral_45(
    packed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 18-byte Chiral-4.5 ``uint8`` blocks into ``(scale, selectors, indices)``.

    Args:
        packed: ``uint8`` tensor of shape ``(..., 18)``.

    Returns:
        Tuple ``(scale, selectors, indices)`` of ``uint8`` tensors with shapes
        ``(...,)``, ``(..., 8)``, and ``(..., 32)``.
    """
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must have dtype torch.uint8, got {packed.dtype}")
    if packed.ndim < 1 or packed.shape[-1] != BLOCK_BYTES_45:
        raise ValueError(
            f"packed must have last dimension {BLOCK_BYTES_45}, got {tuple(packed.shape)}"
        )
    lead = packed.shape[:-1]
    scale = packed[..., 0]
    sel_byte = packed[..., 1].to(torch.int32)
    selectors = torch.stack(
        tuple((sel_byte >> g) & 0x1 for g in range(8)), dim=-1
    ).to(torch.uint8)

    qs = packed[..., 2:].to(torch.int32)
    indices = torch.stack((qs & 0x0F, (qs >> 4) & 0x0F), dim=-1).reshape(
        *lead, BLOCK_SIZE
    ).to(torch.uint8)
    return scale, selectors, indices


# ---------------------------------------------------------------------------
# Internal vectorized encoder & decoder
# ---------------------------------------------------------------------------

def _prepare_weights_and_importance(
    w: torch.Tensor, importance: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Size]:
    if not w.is_floating_point():
        raise TypeError(f"Expected floating-point tensor, got {w.dtype}")
    if w.ndim < 1 or w.shape[-1] % BLOCK_SIZE != 0:
        raise ValueError(
            f"Last dimension must be a multiple of {BLOCK_SIZE}, got shape {tuple(w.shape)}"
        )
    orig_shape = w.shape
    x = w.detach().contiguous().to(torch.float32).reshape(-1, BLOCK_SIZE)

    imp_flat: Optional[torch.Tensor] = None
    if importance is not None:
        if not importance.is_floating_point():
            raise TypeError(f"Expected floating-point importance tensor, got {importance.dtype}")
        imp_t = importance.detach().to(device=w.device, dtype=torch.float32)
        if imp_t.ndim == 1:
            if imp_t.shape[0] != orig_shape[-1]:
                raise ValueError(
                    f"1D importance length {imp_t.shape[0]} must match last dim {orig_shape[-1]}"
                )
            imp_t = imp_t.expand(orig_shape)
        elif imp_t.shape != orig_shape:
            try:
                imp_t = torch.broadcast_to(imp_t, orig_shape)
            except RuntimeError as exc:
                raise ValueError(
                    f"importance shape {tuple(importance.shape)} is not broadcastable to {tuple(orig_shape)}"
                ) from exc
        imp_flat = imp_t.contiguous().reshape(-1, BLOCK_SIZE)
    return x, imp_flat, orig_shape


def _compute_effective_weights_chunk(
    x_f32: torch.Tensor, imp_f32: Optional[torch.Tensor]
) -> torch.Tensor:
    """Vectorized per-block imatrix preprocessing matching ``reference/chiral_ref.py``."""
    n = x_f32.shape[0]
    ones = torch.ones((n, BLOCK_SIZE), device=x_f32.device, dtype=torch.float64)
    if imp_f32 is None:
        return ones

    # Inspect raw IEEE-754 binary32 bits as unsigned uint32-equivalent via int64.
    wb = imp_f32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    # Reject any negative finite/inf/nan (except -0.0 == 0x80000000) and +inf/+nan.
    bad_imp = ((wb >= 0x7F800000) & (wb != 0x80000000)).any(dim=-1)

    v64 = x_f32.to(torch.float64)
    w64 = imp_f32.to(torch.float64)

    positive = (w64 > 0.0).sum(dim=-1)
    sum_sq = (v64 * v64).sum(dim=-1)
    sum_w = w64.sum(dim=-1)

    invalid = bad_imp | (positive == 0) | (sum_sq == 0.0)
    safe_pos = torch.clamp(positive, min=1).to(torch.float64)
    floor_w = 0.05 * (sum_w / safe_pos)
    sigma2 = 2.0 * sum_sq / float(BLOCK_SIZE)
    adjusted = (w64 + floor_w.unsqueeze(-1)) * torch.sqrt(sigma2.unsqueeze(-1) + v64 * v64)
    peak = adjusted.amax(dim=-1, keepdim=True)
    safe_peak = torch.where(peak > 0.0, peak, torch.ones_like(peak))
    eff = (adjusted / safe_peak).to(torch.float32).to(torch.float64)
    return torch.where(invalid.unsqueeze(-1), ones, eff)


def _quantize_chunk(
    fmt: str,
    x_f32: torch.Tensor,
    imp_f32: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized quantization of ``(N, 32)`` float32 blocks.

    Returns ``(best_code, best_sel, best_idx)`` as ``int32`` tensors of shapes
    ``(N,)``, ``(N, num_groups)``, ``(N, 32)``.
    """
    is_35 = fmt == "chiral_35"
    width = 3 if is_35 else 4
    group = 8 if is_35 else 4
    num_groups = BLOCK_SIZE // group
    device = x_f32.device
    n = x_f32.shape[0]

    # Inspect float32 bits so subnormals survive and NaN/Inf trigger all-zero block.
    x_mag_bits = x_f32.view(torch.int32) & 0x7FFFFFFF
    peak_bits = x_mag_bits.amax(dim=-1)
    zero_or_nonfinite = (peak_bits == 0) | (peak_bits >= 0x7F800000)

    # Zero out non-finite lanes during arithmetic to keep tensors clean (masked back to 0 at end).
    x_safe_f32 = torch.where(zero_or_nonfinite.unsqueeze(-1), torch.zeros_like(x_f32), x_f32)
    x_f64 = x_safe_f32.to(torch.float64)
    w_f64 = _compute_effective_weights_chunk(x_safe_f32, imp_f32)

    # Compute candidate scale center matching bisect_left(edges, peak) + odd tie bump.
    edges = get_scale_edges(fmt, device=device, dtype=torch.float32)
    peak = x_safe_f32.abs().amax(dim=-1)
    center = torch.searchsorted(edges, peak, right=False)
    in_bounds = center < edges.shape[0]
    safe_center = center.clamp(max=edges.shape[0] - 1)
    at_odd_edge = in_bounds & ((center & 1) == 1) & (peak == edges[safe_center])
    center = torch.where(at_odd_edge, center + 1, center).clamp(min=1)

    scale_table = get_e5m3_table(device=device, dtype=torch.float64)
    codebook = get_codebook(fmt, device=device, dtype=torch.float64)
    unit_mids = get_unit_midpoints(fmt, device=device, dtype=torch.float64)

    x_g = x_f64.reshape(n, num_groups, group)
    w_g = w_f64.reshape(n, num_groups, group)

    best_total = torch.full((n,), float("inf"), device=device, dtype=torch.float64)
    best_code = torch.zeros((n,), device=device, dtype=torch.int32)
    best_sel = torch.zeros((n, num_groups), device=device, dtype=torch.int32)
    best_idx = torch.zeros((n, BLOCK_SIZE), device=device, dtype=torch.int32)

    # Track near-ties so any block where float64 rounding could flip a tie gets
    # resolved by exact dyadic integer arithmetic matching reference/chiral_ref.py.
    has_group_tie = torch.zeros((n,), device=device, dtype=torch.bool)
    second_total = torch.full((n,), float("inf"), device=device, dtype=torch.float64)
    best_term_scale = torch.zeros((n,), device=device, dtype=torch.float64)
    max_term_scale = torch.zeros((n,), device=device, dtype=torch.float64)
    prev_code = torch.full((n,), -1, device=device, dtype=torch.int32)

    for offset in range(-12, 5):
        code = (center + offset).clamp(min=1, max=E5M3_MAX_CODE).to(torch.int32)
        is_dup = code == prev_code
        prev_code = code
        code_l = code.to(torch.long)
        scale = scale_table[code_l]  # (N,)

        if is_35:
            is_z0 = (code_l & 3) == 0
            bank = is_z0.to(torch.long)
            levels = codebook[bank]      # (N, 4, 8)
            mids = unit_mids[bank]       # (N, 4, 7)
            # cuts: (N, 4, 7)
            cuts = mids * scale[:, None, None]
            # Compare x against cuts: (N, 4, 8, 1) > (N, 1, 7) per coset -> (N, 4, 4, 8)
            # Reshape x_g: (N, 4, 1, 8, 1), cuts: (N, 1, 4, 1, 7)
            idx_all = (
                x_g[:, :, None, :, None] > cuts[:, None, :, None, :]
            ).sum(dim=-1)  # (N, 4, 4, 8) long
            # Gather levels: levels[:, None, :, :] -> (N, 1, 4, 8)
            lvl_exp = levels[:, None, :, :].expand(n, num_groups, 4, 8)
            y_int = torch.gather(lvl_exp, dim=-1, index=idx_all)  # (N, 4, 4, 8)
        else:
            # Chiral-4.5: single bank (2, 16)
            cuts = unit_mids[None, :, :] * scale[:, None, None]  # (N, 2, 15)
            idx_all = (
                x_g[:, :, None, :, None] > cuts[:, None, :, None, :]
            ).sum(dim=-1)  # (N, 8, 2, 4) long
            lvl_exp = codebook[None, None, :, :].expand(n, num_groups, 2, 16)
            y_int = torch.gather(lvl_exp, dim=-1, index=idx_all)  # (N, 8, 2, 4)

        y = y_int * scale[:, None, None, None]
        w_b = w_g[:, :, None, :]
        x_b = x_g[:, :, None, :]
        t1 = w_b * (y * y)
        t2 = 2.0 * w_b * (x_b * y)
        term_err = t1 - t2
        group_scores = term_err.sum(dim=-1)  # (N, num_groups, selectors)
        group_mag = (t1.abs() + t2.abs()).sum(dim=-1)  # (N, num_groups, selectors)

        # argmin returns the lowest index on ties (matching reference iteration order).
        min_g_score, sel_g = group_scores.min(dim=-1)  # (N, num_groups)
        total = min_g_score.sum(dim=-1)  # (N,)
        total_mag = group_mag.gather(-1, sel_g.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

        # Gather winning indices for each group.
        gather_idx = sel_g[:, :, None, None].expand(n, num_groups, 1, group)
        chosen_idx = idx_all.gather(dim=2, index=gather_idx).squeeze(2).reshape(n, BLOCK_SIZE)

        # Detect any near-tie among coset selectors for this non-duplicate scale.
        # Ignore cosets whose selected level vector y_int is identical to the winner's
        # (e.g. all-zero groups or sparse z0 groups sharing a single level like -10/+10),
        # and all-zero groups whose symmetric cosets have identical t1 and t2 == 0.
        y_win = y_int.gather(dim=2, index=gather_idx)
        y_differs = (y_int != y_win).any(dim=-1)
        group_nonzero = (x_g != 0.0).any(dim=-1).unsqueeze(-1)
        min_g_mag = group_mag.amax(dim=-1, keepdim=True)
        g_near_tie = (
            group_nonzero
            & y_differs
            & (min_g_mag > 0.0)
            & ((group_scores - min_g_score.unsqueeze(-1)) <= (_TIE_REL_TOL * min_g_mag))
        )
        cand_group_tie = g_near_tie.any(dim=(-1, -2)) & (~is_dup)

        # Strictly better than current best updates winner (earlier scale wins exact ties).
        better = (~is_dup) & (total < best_total)
        # Track runner-up total among distinct codes for scale near-tie check.
        cand_second = torch.where(
            better,
            best_total,
            torch.where((~is_dup) & (total < second_total), total, second_total),
        )
        second_total = cand_second
        max_term_scale = torch.maximum(max_term_scale, total_mag)
        best_term_scale = torch.where(better, total_mag, best_term_scale)

        best_total = torch.where(better, total, best_total)
        best_code = torch.where(better, code, best_code)
        best_sel = torch.where(better.unsqueeze(-1), sel_g.to(torch.int32), best_sel)
        best_idx = torch.where(better.unsqueeze(-1), chosen_idx.to(torch.int32), best_idx)
        has_group_tie = torch.where(better, cand_group_tie, has_group_tie)

    tot_mag_ref = torch.maximum(best_term_scale, max_term_scale)
    scale_tie = (tot_mag_ref > 0.0) & (
        (second_total - best_total) <= (_TIE_REL_TOL * tot_mag_ref)
    )
    need_exact = (~zero_or_nonfinite) & (has_group_tie | scale_tie)

    # Zero / non-finite blocks encode to all zeros.
    if zero_or_nonfinite.any():
        keep = ~zero_or_nonfinite
        best_code = torch.where(keep, best_code, torch.zeros_like(best_code))
        best_sel = torch.where(keep.unsqueeze(-1), best_sel, torch.zeros_like(best_sel))
        best_idx = torch.where(keep.unsqueeze(-1), best_idx, torch.zeros_like(best_idx))

    # Resolve any flagged near-tie blocks with exact dyadic integer arithmetic.
    exact_indices = need_exact.nonzero(as_tuple=False).squeeze(-1)
    if exact_indices.numel() > 0:
        idx_cpu = exact_indices.cpu()
        x_sub = x_safe_f32[exact_indices].cpu().tolist()
        imp_sub = None if imp_f32 is None else imp_f32[exact_indices].cpu().tolist()
        resolved_codes = []
        resolved_sels = []
        resolved_idxs = []
        for i in range(len(x_sub)):
            c, s, k = _exact_quantize_one_block(
                width, x_sub[i], None if imp_sub is None else imp_sub[i]
            )
            resolved_codes.append(c)
            resolved_sels.append(s)
            resolved_idxs.append(k)
        dev_idx = idx_cpu.to(device=device)
        best_code[dev_idx] = torch.tensor(resolved_codes, device=device, dtype=torch.int32)
        best_sel[dev_idx] = torch.tensor(resolved_sels, device=device, dtype=torch.int32)
        best_idx[dev_idx] = torch.tensor(resolved_idxs, device=device, dtype=torch.int32)

    return best_code, best_sel, best_idx


def _quantize_impl(
    fmt: str,
    w: torch.Tensor,
    importance: Optional[torch.Tensor],
    return_dequant: bool,
    chunk_blocks: int,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    is_35 = fmt == "chiral_35"
    block_bytes = BLOCK_BYTES_35 if is_35 else BLOCK_BYTES_45
    x_flat, imp_flat, orig_shape = _prepare_weights_and_importance(w, importance)
    total_blocks = x_flat.shape[0]
    k_blocks = orig_shape[-1] // BLOCK_SIZE
    out_packed_shape = (*orig_shape[:-1], k_blocks * block_bytes)

    if total_blocks == 0:
        empty_packed = torch.empty(out_packed_shape, device=w.device, dtype=torch.uint8)
        if return_dequant:
            return empty_packed, torch.empty(orig_shape, device=w.device, dtype=w.dtype)
        return empty_packed

    if chunk_blocks <= 0:
        chunk_blocks = _DEFAULT_CHUNK_BLOCKS

    packed_out = torch.empty((total_blocks, block_bytes), device=w.device, dtype=torch.uint8)
    deq_out: Optional[torch.Tensor] = (
        torch.empty((total_blocks, BLOCK_SIZE), device=w.device, dtype=torch.float32)
        if return_dequant
        else None
    )

    for start in range(0, total_blocks, chunk_blocks):
        end = min(start + chunk_blocks, total_blocks)
        x_c = x_flat[start:end]
        imp_c = None if imp_flat is None else imp_flat[start:end]
        code, sel, idx = _quantize_chunk(fmt, x_c, imp_c)
        lead = torch.Size((end - start,))
        if is_35:
            packed_out[start:end] = _pack_chiral_35_unchecked(lead, code, sel, idx)
        else:
            packed_out[start:end] = _pack_chiral_45_unchecked(lead, code, sel, idx)
        if deq_out is not None:
            deq_out[start:end] = _decode_fields(fmt, code, sel, idx, torch.float32)

    packed_reshaped = packed_out.reshape(out_packed_shape)
    if deq_out is not None:
        return packed_reshaped, deq_out.to(w.dtype).reshape(orig_shape)
    return packed_reshaped


def _decode_fields(
    fmt: str,
    code: torch.Tensor,
    sel: torch.Tensor,
    idx: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Decode unpacked integer fields ``(N,)``, ``(N, G)``, ``(N, 32)`` to ``(N, 32)``."""
    is_35 = fmt == "chiral_35"
    device = code.device
    n = code.shape[0]
    code_l = code.to(torch.long)
    sel_l = sel.to(torch.long)
    idx_l = idx.to(torch.long)
    scale = e5m3_to_float(code_l, dtype=torch.float32)  # (N,)

    flat_table = get_codebook(fmt, device=device, dtype=torch.float32).reshape(-1)
    if is_35:
        is_z0 = (code_l & 3) == 0
        bank_off = is_z0.to(torch.long)[:, None, None] << 5
        tbl_idx = bank_off | (sel_l[:, :, None] << 3) | idx_l.reshape(n, 4, 8)
    else:
        tbl_idx = (sel_l[:, :, None] << 4) | idx_l.reshape(n, 8, 4)

    levels = flat_table[tbl_idx].reshape(n, BLOCK_SIZE)
    vals = scale[:, None] * levels
    # Explicit zero mask avoids -0.0 when scale == 0 (code 0 or reserved 248..255).
    zero = torch.zeros((), device=device, dtype=torch.float32)
    vals = torch.where(scale[:, None] == 0.0, zero, vals)
    return vals.to(dtype)


def _dequantize_impl(
    fmt: str,
    packed: torch.Tensor,
    out_shape: Optional[Sequence[int]],
    dtype: torch.dtype,
) -> torch.Tensor:
    is_35 = fmt == "chiral_35"
    block_bytes = BLOCK_BYTES_35 if is_35 else BLOCK_BYTES_45

    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must have dtype torch.uint8, got {packed.dtype}")
    if packed.ndim < 1 or packed.shape[-1] % block_bytes != 0:
        raise ValueError(
            f"packed last dim must be a multiple of {block_bytes}, got shape {tuple(packed.shape)}"
        )

    k_blocks = packed.shape[-1] // block_bytes
    inferred_shape = (*packed.shape[:-1], k_blocks * BLOCK_SIZE)
    if out_shape is None:
        target_shape = inferred_shape
    else:
        target_shape = tuple(out_shape)
        if len(target_shape) < 1 or target_shape[-1] % BLOCK_SIZE != 0:
            raise ValueError(
                f"out_shape last dim must be a multiple of {BLOCK_SIZE}, got {target_shape}"
            )
        expected_numel = k_blocks * BLOCK_SIZE
        lead_numel = 1
        for d in packed.shape[:-1]:
            lead_numel *= d
        target_numel = 1
        for d in target_shape:
            target_numel *= d
        if target_numel != lead_numel * expected_numel:
            raise ValueError(
                f"out_shape {target_shape} (numel={target_numel}) does not match "
                f"packed tensor capacity (numel={lead_numel * expected_numel})"
            )

    if packed.numel() == 0:
        return torch.empty(target_shape, device=packed.device, dtype=dtype)

    blocks = packed.contiguous().reshape(-1, block_bytes)
    if is_35:
        code, sel, idx = unpack_chiral_35(blocks)
    else:
        code, sel, idx = unpack_chiral_45(blocks)
    return _decode_fields(fmt, code, sel, idx, dtype).reshape(target_shape)


# ---------------------------------------------------------------------------
# Public Chiral-3.5 and Chiral-4.5 API
# ---------------------------------------------------------------------------

def quantize_chiral_35(
    w: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
    return_dequant: bool = False,
    chunk_blocks: int = _DEFAULT_CHUNK_BLOCKS,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize floating-point weights to packed Chiral-3.5 (14 B / 32 weights).

    Args:
        w: Input tensor of shape ``(..., K)`` where ``K % 32 == 0``.
        importance: Optional raw activation importance tensor (e.g. diagonal
            ``E[x^2]``). May have shape ``(K,)``, ``w.shape``, or any shape
            broadcastable to ``w.shape``.
        return_dequant: If ``True``, also return the dequantized tensor in ``w.dtype``.
        chunk_blocks: Maximum number of 32-weight blocks processed per vectorized chunk.

    Returns:
        Packed ``uint8`` tensor of shape ``(..., K // 32 * 14)``, or
        ``(packed, dequantized)`` if ``return_dequant=True``.
    """
    return _quantize_impl("chiral_35", w, importance, return_dequant, chunk_blocks)


def dequantize_chiral_35(
    packed: torch.Tensor,
    out_shape: Optional[Sequence[int]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed Chiral-3.5 ``uint8`` bytes back to floating-point weights."""
    return _dequantize_impl("chiral_35", packed, out_shape, dtype)


def fake_quant_chiral_35(
    w: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    chunk_blocks: int = _DEFAULT_CHUNK_BLOCKS,
) -> torch.Tensor:
    """Encode and decode Chiral-3.5, matching ``dequantize(quantize(w))`` bit-for-bit."""
    _, deq = _quantize_impl("chiral_35", w, importance, True, chunk_blocks)
    return deq if dtype is None else deq.to(dtype)


def quantize_chiral_45(
    w: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
    return_dequant: bool = False,
    chunk_blocks: int = _DEFAULT_CHUNK_BLOCKS,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize floating-point weights to packed Chiral-4.5 (18 B / 32 weights).

    Args:
        w: Input tensor of shape ``(..., K)`` where ``K % 32 == 0``.
        importance: Optional raw activation importance tensor (e.g. diagonal
            ``E[x^2]``). May have shape ``(K,)``, ``w.shape``, or any shape
            broadcastable to ``w.shape``.
        return_dequant: If ``True``, also return the dequantized tensor in ``w.dtype``.
        chunk_blocks: Maximum number of 32-weight blocks processed per vectorized chunk.

    Returns:
        Packed ``uint8`` tensor of shape ``(..., K // 32 * 18)``, or
        ``(packed, dequantized)`` if ``return_dequant=True``.
    """
    return _quantize_impl("chiral_45", w, importance, return_dequant, chunk_blocks)


def dequantize_chiral_45(
    packed: torch.Tensor,
    out_shape: Optional[Sequence[int]] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed Chiral-4.5 ``uint8`` bytes back to floating-point weights."""
    return _dequantize_impl("chiral_45", packed, out_shape, dtype)


def fake_quant_chiral_45(
    w: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
    chunk_blocks: int = _DEFAULT_CHUNK_BLOCKS,
) -> torch.Tensor:
    """Encode and decode Chiral-4.5, matching ``dequantize(quantize(w))`` bit-for-bit."""
    _, deq = _quantize_impl("chiral_45", w, importance, True, chunk_blocks)
    return deq if dtype is None else deq.to(dtype)
