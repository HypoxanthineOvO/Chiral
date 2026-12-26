# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Scalar Chiral wire format and encoder for one block of 32 binary32 weights.

Byte 0 holds a shared unsigned E5M3 scale. Byte 1 packs coset selectors
(two bits per group of eight for 3.5, one bit per group of four for 4.5).
The payload concatenates 3- or 4-bit level indices. Selectors and indices
are both stored least significant first, with weights in input order.

The decoder multiplies the selected integer levels by the block scale.
The encoder searches nearby scale codes and picks one coset per group by
weighted squared error. The imatrix argument gives raw importance values
for this block, which are converted to effective weights before the search.
"""

from bisect import bisect_left
from math import ldexp, sqrt
from struct import Struct


def _mirror(row):
    return tuple(-level for level in reversed(row))


def _cosets(*rows):
    return rows + tuple(_mirror(row) for row in reversed(rows))


MC35_Z0 = {
    "reg": _cosets(
        (-31, -17, -10, -4, 1, 6, 12, 19),
        (-26, -15, -9, -3, 2, 7, 13, 22),
    ),
    "z0": _cosets(
        (-31, -18, -10, -3, 0, 6, 13, 23),
        (-26, -10, -4, -1, 0, 2, 7, 16),
    ),
}
MC45_4x1 = _cosets((-52, -37, -29, -22, -17, -12, -7, -3, 1, 5, 10, 14, 19, 25, 32, 43))


def _scale_parts(code):
    return (code, -17) if code < 8 else (8 + (code & 7), (code >> 3) - 18)


def e5m3_to_float(code):
    """Decode an unsigned scale byte, including zero and the reserved codes."""
    if not 0 <= code <= 255:
        raise ValueError("scale code must be a byte")
    return 0.0 if code >= 248 else ldexp(*_scale_parts(code))


def _group_size(width):
    return 8 if width == 3 else 4


def _levels(width, code):
    if width == 4:
        return MC45_4x1
    return MC35_Z0["z0" if code % 4 == 0 else "reg"]


def _pack(width, scale, selectors, indices):
    group = _group_size(width)
    selector_bits = 5 - width
    selectors, indices = tuple(selectors), tuple(indices)
    if not 0 <= scale <= 255 or len(selectors) != 32 // group or len(indices) != 32:
        raise ValueError("expected one scale byte, one selector per group, and 32 indices")
    if any(not 0 <= h < 1 << selector_bits for h in selectors):
        raise ValueError("selector out of range")
    if any(not 0 <= k < 1 << width for k in indices):
        raise ValueError("index out of range")
    sel = sum(h << (selector_bits * g) for g, h in enumerate(selectors))
    payload = sum(k << (width * j) for j, k in enumerate(indices))
    return bytes((scale, sel)) + payload.to_bytes(4 * width, "little")


def _unpack(width, block):
    if len(block) != 2 + 4 * width:
        raise ValueError("invalid Chiral block size")
    selector_bits = 5 - width
    payload = int.from_bytes(block[2:], "little")
    selectors = tuple((block[1] >> (selector_bits * g)) & ((1 << selector_bits) - 1)
                      for g in range(32 // _group_size(width)))
    indices = tuple((payload >> (width * j)) & ((1 << width) - 1) for j in range(32))
    return block[0], selectors, indices


def pack_chiral_35(scale, selectors, indices):
    """Pack a scale byte, four selectors and 32 indices into 14 bytes."""
    return _pack(3, scale, selectors, indices)


def pack_chiral_45(scale, selectors, indices):
    """Pack a scale byte, eight selectors and 32 indices into 18 bytes."""
    return _pack(4, scale, selectors, indices)


def unpack_chiral_35(block):
    """Return (scale byte, selectors, indices) in input order."""
    return _unpack(3, block)


def unpack_chiral_45(block):
    """Return (scale byte, selectors, indices) in input order."""
    return _unpack(4, block)


def _dequantize(width, block):
    code, selectors, indices = _unpack(width, block)
    scale = e5m3_to_float(code)
    if scale == 0:
        return [0.0] * 32
    rows = _levels(width, code)
    group = _group_size(width)
    return [scale * rows[selectors[j // group]][k] for j, k in enumerate(indices)]


def dequantize_chiral_35(block):
    """Decode one 14-byte block to 32 weights."""
    return _dequantize(3, block)


def dequantize_chiral_45(block):
    """Decode one 18-byte block to 32 weights."""
    return _dequantize(4, block)


_F32 = Struct("<f")
_U32 = Struct("<I")


def _float_bits(value):
    value = float(value)
    try:
        return _U32.unpack(_F32.pack(value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def _float_parts(bits):
    """Return integer mantissa and power of two, preserving float subnormals."""
    exponent = (bits >> 23) & 255
    fraction = bits & 0x7FFFFF
    mantissa = fraction + (0x800000 if exponent else 0)
    return (-mantissa if bits >> 31 else mantissa, exponent - 150 if exponent else -149)


def _importance(values, raw_bits):
    if raw_bits is None:
        return None
    if any(b >= 0x7F800000 and b != 0x80000000 for b in raw_bits):
        return None
    raw = tuple(ldexp(*_float_parts(b)) for b in raw_bits)
    positive = sum(w > 0 for w in raw)
    # Accumulate left to right, including on Python versions with compensated sum().
    sum_sq, sum_w = 0.0, 0.0
    for v, w in zip(values, raw):
        sum_sq += v * v
        sum_w += w
    if positive == 0 or sum_sq == 0:
        return None
    floor = 0.05 * (sum_w / positive)
    sigma2 = 2.0 * sum_sq / 32
    adjusted = [(w + floor) * sqrt(sigma2 + v * v) for w, v in zip(raw, values)]
    peak = max(adjusted)
    return tuple(_float_bits(w / peak) for w in adjusted)


# All scale midpoints and level midpoints fit exactly in binary32.
_SCALE = tuple(e5m3_to_float(c) for c in range(248))
_SCALE_EDGES = {
    width: tuple(half_range * (a + b) for a, b in zip(_SCALE, _SCALE[1:]))
    for width, half_range in ((3, 15.5), (4, 26.0))
}


def _search(width, values, parts, weight_bits):
    group = _group_size(width)
    if weight_bits is None:
        weight_bits = (0x3F800000,) * 32
    weights = tuple(_float_parts(b) for b in weight_bits)
    peak = max(map(abs, values))
    edges = _SCALE_EDGES[width]
    center = bisect_left(edges, peak)
    if center < len(edges) and center & 1 and peak == edges[center]:
        center += 1
    center = max(1, center)
    best_score = None
    for code in range(max(1, center - 12), min(247, center + 4) + 1):
        sm, sp = _scale_parts(code)
        half_scale = 0.5 * _SCALE[code]
        rows = _levels(width, code)
        midpoints = [tuple(half_scale * (a + b) for a, b in zip(row, row[1:]))
                     for row in rows]
        selectors, indices = [], []
        total = 0
        for start in range(0, 32, group):
            group_best = None
            for h, (row, cuts) in enumerate(zip(rows, midpoints)):
                score, chosen = 0, []
                for j in range(start, start + group):
                    k = bisect_left(cuts, values[j])  # Midpoint ties pick the lower index.
                    chosen.append(k)
                    y = sm * row[k]
                    xm, xp = parts[j]
                    wm, wp = weights[j]
                    # Drop w*x*x and express the remaining terms in units of 2^-320.
                    score += (wm * y * y) << (wp + 2 * sp + 320)
                    score -= (wm * xm * y) << (wp + xp + sp + 1 + 320)
                if group_best is None or score < group_best:
                    group_best, selector, group_indices = score, h, chosen
            total += group_best
            selectors.append(selector)
            indices.extend(group_indices)
        # Iteration order breaks equal scores by the lowest selector and scale.
        if best_score is None or total < best_score:
            best_score = total
            best_block = _pack(width, code, selectors, indices)
    return best_block


def _quantize(width, values, imatrix):
    bits = tuple(map(_float_bits, values))
    raw_bits = None if imatrix is None else tuple(map(_float_bits, imatrix))
    if len(bits) != 32 or (raw_bits is not None and len(raw_bits) != 32):
        raise ValueError("expected 32 weights and 32 optional importance values")
    peak = max(b & 0x7FFFFFFF for b in bits)
    if peak == 0 or peak >= 0x7F800000:
        return bytes(2 + 4 * width)
    parts = tuple(_float_parts(b) for b in bits)
    values = tuple(ldexp(*part) for part in parts)
    return _search(width, values, parts, _importance(values, raw_bits))


def quantize_chiral_35(values, imatrix=None):
    """Encode one block of 32 weights to 14 bytes."""
    return _quantize(3, values, imatrix)


def quantize_chiral_45(values, imatrix=None):
    """Encode one block of 32 weights to 18 bytes."""
    return _quantize(4, values, imatrix)
