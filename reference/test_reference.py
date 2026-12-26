# SPDX-License-Identifier: MIT
"""Run with python3 reference/test_reference.py (C checks use cc or gcc)."""

import ctypes
import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

import chiral_ref as ref


FORMATS = (
    (35, 14, ref.pack_chiral_35, ref.unpack_chiral_35,
     ref.quantize_chiral_35, ref.dequantize_chiral_35),
    (45, 18, ref.pack_chiral_45, ref.unpack_chiral_45,
     ref.quantize_chiral_45, ref.dequantize_chiral_45),
)
TINY = 2.0 ** -149
MAX_FLOAT = float.fromhex("0x1.fffffep+127")
FLOATS = ctypes.c_float * 32


def blocks():
    rng = random.Random(44)
    ordinary = [rng.gauss(0, 1) for _ in range(32)]
    sparse = [float(j % 9 == 0) for j in range(32)]
    yield [0.0, -0.0] * 16, None
    yield [TINY] * 32, None
    yield [-TINY, TINY, -0.0, 0.0] * 8, [TINY, 0.0] * 16
    yield [TINY, 1.0] * 16, [TINY, 0.0] * 16
    for nonfinite in (math.nan, math.inf, -math.inf):
        yield ordinary[:31] + [nonfinite], sparse
    yield [MAX_FLOAT, -MAX_FLOAT, TINY, -TINY] * 8, sparse
    yield ordinary, None
    yield ordinary, sparse
    for bad in ([0.0] * 32, [-TINY] + sparse[1:], [math.nan] + sparse[1:],
                [math.inf] + sparse[1:], [1.0, -0.0] * 16):
        yield ordinary, bad
    for exponent in range(-20, 20, 3):
        yield [math.ldexp(rng.uniform(-1, 1), exponent) for _ in range(32)], sparse


class FormatTests(unittest.TestCase):
    def test_wire_bytes(self):
        indices35, selectors35 = tuple(range(8)) * 4, (0, 1, 2, 3)
        indices45, selectors45 = tuple(range(16)) * 2, (0, 1) * 4
        wire35 = bytes.fromhex("51 e4 " + "88 c6 fa " * 4)
        wire45 = bytes.fromhex("51 aa " + "10 32 54 76 98 ba dc fe " * 2)
        self.assertEqual(len(wire35), 14)
        self.assertEqual(len(wire45), 18)
        self.assertEqual(ref.pack_chiral_35(81, selectors35, indices35), wire35)
        self.assertEqual(ref.pack_chiral_45(81, selectors45, indices45), wire45)
        self.assertEqual(ref.unpack_chiral_35(wire35), (81, selectors35, indices35))
        self.assertEqual(ref.unpack_chiral_45(wire45), (81, selectors45, indices45))

    def test_mirrored_cosets(self):
        for family in (*ref.MC35_Z0.values(), ref.MC45_4x1):
            for row, mirror in zip(family, reversed(family)):
                self.assertEqual(mirror, tuple(-x for x in reversed(row)))

    def test_e5m3(self):
        self.assertEqual(ref.e5m3_to_float(0), 0.0)
        self.assertEqual(ref.e5m3_to_float(1), 2 ** -17)
        self.assertEqual(ref.e5m3_to_float(7), 7 * 2 ** -17)
        self.assertEqual(ref.e5m3_to_float(8), 2 ** -14)
        self.assertEqual(ref.e5m3_to_float(120), 1.0)
        self.assertEqual(ref.e5m3_to_float(247), 61440.0)
        for code in range(248, 256):
            self.assertEqual(ref.e5m3_to_float(code), 0.0)
            for _, size, _, _, _, decode in FORMATS:
                wire = bytes([code]) + b"\xff" * (size - 1)
                self.assertEqual(struct.pack("<32f", *decode(wire)), bytes(128))

    def test_edge_quantization(self):
        for fmt, size, _, _, quantize, _ in FORMATS:
            with self.subTest(format=fmt):
                for value in (0.0, -0.0, math.nan, math.inf, -math.inf):
                    self.assertEqual(quantize([0.0] * 31 + [value]), bytes(size))
                self.assertEqual(quantize([MAX_FLOAT] * 32), b"\xf7" + b"\xff" * (size - 1))
                subnormal = ("0400" + "244992" * 4 if fmt == 35 else "0100" + "88" * 16)
                self.assertEqual(quantize([TINY] * 32), bytes.fromhex(subnormal))

    def test_importance(self):
        rng = random.Random(44)
        values = [rng.gauss(0, 1) for _ in range(32)]
        sparse = [float(j % 9 == 0) for j in range(32)]
        for fmt, _, _, _, quantize, _ in FORMATS:
            with self.subTest(format=fmt):
                unweighted = quantize(values)
                self.assertNotEqual(quantize(values, sparse), unweighted)
                for bad in (0.0, -TINY, math.nan, math.inf):
                    weights = [1.0] * 32 if bad else [0.0] * 32
                    weights[0] = bad
                    self.assertEqual(quantize(values, weights), unweighted)


C_WRAPPER = r"""
#include "chiral_format.h"
#define WRAP(N) \
    void encode##N(const float *x, chiral_block_##N *b, const float *w) { \
        chiral_quantize_block_##N(x, b, w); \
    } \
    void decode##N(const chiral_block_##N *b, float *x) { \
        chiral_dequantize_block_##N(b, x); \
    }
WRAP(35)
WRAP(45)
"""


class CParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            raise unittest.SkipTest("no C compiler")
        tmp = tempfile.TemporaryDirectory(prefix="chiral_reference_")
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "wrapper.c"
        source.write_text(C_WRAPPER, encoding="ascii")
        library = root / "wrapper.so"
        subprocess.run([cc, "-std=c11", "-O2", "-fPIC", "-shared",
                        "-I", str(Path(__file__).resolve().parent),
                        str(source), "-lm", "-o", str(library)], check=True)
        cls.library = ctypes.CDLL(str(library))

    def test_wire_and_float_bits(self):
        rng = random.Random(451)
        for fmt, size, pack, unpack, quantize, dequantize in FORMATS:
            byte_array = ctypes.c_uint8 * size
            encode = getattr(self.library, f"encode{fmt}")
            decode = getattr(self.library, f"decode{fmt}")
            encode.argtypes = (ctypes.POINTER(ctypes.c_float), byte_array,
                               ctypes.POINTER(ctypes.c_float))
            decode.argtypes = (byte_array, FLOATS)
            encode.restype = decode.restype = None
            encoded = byte_array()
            out = FLOATS()
            for n, (values, importance) in enumerate(blocks()):
                with self.subTest(format=fmt, block=n):
                    weights = None if importance is None else FLOATS(*importance)
                    encode(FLOATS(*values), encoded, weights)
                    expected = quantize(values, importance)
                    self.assertEqual(bytes(encoded), expected)
                    self.assertEqual(pack(*unpack(bytes(encoded))), expected)
                    decode(encoded, out)
                    self.assertEqual(bytes(out), struct.pack("=32f", *dequantize(expected)))
            for code in range(256):
                with self.subTest(format=fmt, scale=code):
                    wire = bytes([code] + [rng.randrange(256) for _ in range(size - 1)])
                    self.assertEqual(pack(*unpack(wire)), wire)
                    decode(byte_array.from_buffer_copy(wire), out)
                    self.assertEqual(bytes(out), struct.pack("=32f", *dequantize(wire)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
