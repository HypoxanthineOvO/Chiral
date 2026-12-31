# SPDX-License-Identifier: MIT
"""Vectorized PyTorch implementation of Chiral-3.5 and Chiral-4.5 quantization.

Matches ``reference/chiral_ref.py`` and ``reference/chiral_format.h`` bit-for-bit.
"""

from .calib import collect_activation_importance
from .nn import ChiralConfig, ChiralLinear, quantize_model
from .quant import (
    dequantize_chiral_35,
    dequantize_chiral_45,
    fake_quant_chiral_35,
    fake_quant_chiral_45,
    pack_chiral_35,
    pack_chiral_45,
    quantize_chiral_35,
    quantize_chiral_45,
    unpack_chiral_35,
    unpack_chiral_45,
)

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "ChiralConfig",
    "ChiralLinear",
    "collect_activation_importance",
    "dequantize_chiral_35",
    "dequantize_chiral_45",
    "fake_quant_chiral_35",
    "fake_quant_chiral_45",
    "pack_chiral_35",
    "pack_chiral_45",
    "quantize_chiral_35",
    "quantize_chiral_45",
    "quantize_model",
    "unpack_chiral_35",
    "unpack_chiral_45",
]
