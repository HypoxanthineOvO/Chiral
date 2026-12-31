# SPDX-License-Identifier: MIT
"""Comprehensive test suite for ``chiral_torch``.

Verifies bit-exact byte and float32 parity against ``reference/chiral_ref.py``
on both CPU and CUDA (when available), plus ``ChiralLinear``, ``quantize_model``,
``collect_activation_importance``, and 4096x4096 throughput.
"""

from __future__ import annotations

import copy
import math
import random
import struct
import sys
import time
import unittest
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "reference"))

import chiral_ref as ref  # noqa: E402
import chiral_torch  # noqa: E402
from chiral_torch import (  # noqa: E402
    ChiralConfig,
    ChiralLinear,
    collect_activation_importance,
    dequantize_chiral_35,
    dequantize_chiral_45,
    fake_quant_chiral_35,
    fake_quant_chiral_45,
    pack_chiral_35,
    pack_chiral_45,
    quantize_chiral_35,
    quantize_chiral_45,
    quantize_model,
    unpack_chiral_35,
    unpack_chiral_45,
)
from chiral_torch.codebooks import e5m3_to_float  # noqa: E402

TINY = 2.0 ** -149
MAX_FLOAT = float.fromhex("0x1.fffffep+127")


def _available_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def _reference_blocks() -> list[tuple[str, list[float], list[float] | None]]:
    rng = random.Random(44)
    cases: list[tuple[str, list[float], list[float] | None]] = []
    ordinary = [rng.gauss(0, 1) for _ in range(32)]
    sparse = [float(j % 9 == 0) for j in range(32)]

    cases.append(("zero_negzero", [0.0, -0.0] * 16, None))
    cases.append(("tiny_all", [TINY] * 32, None))
    cases.append(("tiny_mixed_imp", [-TINY, TINY, -0.0, 0.0] * 8, [TINY, 0.0] * 16))
    cases.append(("tiny_one_imp", [TINY, 1.0] * 16, [TINY, 0.0] * 16))
    for name, nonfinite in (("nan", math.nan), ("inf", math.inf), ("ninf", -math.inf)):
        cases.append((f"nonfinite_{name}", ordinary[:31] + [nonfinite], sparse))
    cases.append(("max_and_tiny", [MAX_FLOAT, -MAX_FLOAT, TINY, -TINY] * 8, sparse))
    cases.append(("ordinary_unw", ordinary, None))
    cases.append(("ordinary_sparse", ordinary, sparse))
    for label, bad in (
        ("imp_zeros", [0.0] * 32),
        ("imp_neg_tiny", [-TINY] + sparse[1:]),
        ("imp_nan", [math.nan] + sparse[1:]),
        ("imp_inf", [math.inf] + sparse[1:]),
        ("imp_negzero", [1.0, -0.0] * 16),
    ):
        cases.append((label, ordinary, bad))
    for exponent in range(-20, 20, 3):
        cases.append(
            (
                f"exp_{exponent}",
                [math.ldexp(rng.uniform(-1, 1), exponent) for _ in range(32)],
                sparse,
            )
        )

    # Symmetric & dyadic tie-breaking stress blocks.
    cases.append(("sym_pm1", [1.0, -1.0] * 16, None))
    cases.append(("sym_dyadic", [0.5, -0.5, 0.25, -0.25] * 8, None))
    cases.append(("sym_rev_pair", [-0.75, 0.75] * 16, None))
    cases.append(("sym_pm1_weighted", [1.0, -1.0] * 16, [1.0] * 32))
    cases.append(("max_all", [MAX_FLOAT] * 32, None))
    cases.append(("neg_max_all", [-MAX_FLOAT] * 32, None))

    # Exact midpoint tie values for Chiral-3.5 (scale=120 -> 1.0) and Chiral-4.5.
    mid35 = [0.5 * (a + b) for a, b in zip(ref.MC35_Z0["z0"][0], ref.MC35_Z0["z0"][0][1:])]
    cases.append(("exact_mids_35", (mid35 + [-m for m in mid35] + [0.0] * 18)[:32], None))
    mid45 = [0.5 * (a + b) for a, b in zip(ref.MC45_4x1[0], ref.MC45_4x1[0][1:])]
    cases.append(("exact_mids_45", (mid45 + [-m for m in mid45] + [0.0, 0.0])[:32], None))

    # Mixed zero + nonzero groups.
    cases.append(("mixed_zero_groups", [0.0] * 8 + ordinary[8:16] + [0.0] * 8 + ordinary[24:], None))
    cases.append(("single_outlier", [0.0] * 31 + [3.5], None))

    # Heavy-tailed, Gaussian, Laplace, uniform random blocks across scales.
    for i in range(64):
        scale = math.ldexp(1.0, rng.randint(-12, 10))
        dist = i % 4
        if dist == 0:
            vals = [rng.gauss(0.0, scale) for _ in range(32)]
        elif dist == 1:
            u = [max(1e-6, min(1.0 - 1e-6, rng.random())) for _ in range(32)]
            vals = [scale * (-math.copysign(1.0, x - 0.5) * math.log(1.0 - 2.0 * abs(x - 0.5))) for x in u]
        elif dist == 2:
            vals = [rng.uniform(-scale, scale) for _ in range(32)]
        else:
            vals = [scale * rng.gauss(0.0, 1.0) / max(0.05, abs(rng.gauss(0.0, 1.0))) for _ in range(32)]
        imp = None if (i % 2 == 0) else [rng.random() ** 2 for _ in range(32)]
        cases.append((f"rand_{i}", vals, imp))

    # Near-boundary peak vs scale midpoint edges.
    for code in (1, 2, 3, 4, 7, 8, 120, 245, 246):
        edge35 = 15.5 * (ref.e5m3_to_float(code) + ref.e5m3_to_float(code + 1))
        cases.append((f"edge35_c{code}", [edge35, -edge35] * 16, None))
        edge45 = 26.0 * (ref.e5m3_to_float(code) + ref.e5m3_to_float(code + 1))
        cases.append((f"edge45_c{code}", [edge45, -edge45] * 16, None))

    return cases


class TestCodebooksAndWire(unittest.TestCase):
    def test_wire_vectors_match_reference(self):
        for device in _available_devices():
            with self.subTest(device=str(device)):
                s = torch.tensor([81], device=device, dtype=torch.uint8)
                sel35 = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.uint8)
                idx35 = torch.tensor([list(range(8)) * 4], device=device, dtype=torch.uint8)
                p35 = pack_chiral_35(s, sel35, idx35)
                expected35 = ref.pack_chiral_35(81, (0, 1, 2, 3), tuple(range(8)) * 4)
                self.assertEqual(bytes(p35.cpu().numpy().tobytes()), expected35)
                us, usel, uidx = unpack_chiral_35(p35)
                self.assertTrue(torch.equal(us, s))
                self.assertTrue(torch.equal(usel, sel35))
                self.assertTrue(torch.equal(uidx, idx35))

                sel45 = torch.tensor([[0, 1] * 4], device=device, dtype=torch.uint8)
                idx45 = torch.tensor([list(range(16)) * 2], device=device, dtype=torch.uint8)
                p45 = pack_chiral_45(s, sel45, idx45)
                expected45 = ref.pack_chiral_45(81, (0, 1) * 4, tuple(range(16)) * 2)
                self.assertEqual(bytes(p45.cpu().numpy().tobytes()), expected45)
                us, usel, uidx = unpack_chiral_45(p45)
                self.assertTrue(torch.equal(us, s))
                self.assertTrue(torch.equal(usel, sel45))
                self.assertTrue(torch.equal(uidx, idx45))

    def test_all_e5m3_codes_and_reserved_dequant(self):
        for device in _available_devices():
            with self.subTest(device=str(device)):
                codes = torch.arange(256, device=device, dtype=torch.uint8)
                decoded = e5m3_to_float(codes, dtype=torch.float32).cpu().tolist()
                for c in range(256):
                    self.assertEqual(decoded[c], ref.e5m3_to_float(c))

                # Random payloads across all 256 scale bytes (including reserved 248..255).
                rng = random.Random(451)
                for block_bytes, deq_fn, ref_deq in (
                    (14, dequantize_chiral_35, ref.dequantize_chiral_35),
                    (18, dequantize_chiral_45, ref.dequantize_chiral_45),
                ):
                    wires = [
                        bytes([c] + [rng.randrange(256) for _ in range(block_bytes - 1)])
                        for c in range(256)
                    ]
                    packed = torch.tensor(
                        [list(w) for w in wires], device=device, dtype=torch.uint8
                    )
                    got = deq_fn(packed, dtype=torch.float32).cpu().numpy().tobytes()
                    exp = b"".join(struct.pack("<32f", *ref_deq(w)) for w in wires)
                    self.assertEqual(got, exp)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            quantize_chiral_35(torch.randn(4, 30))
        with self.assertRaises(ValueError):
            quantize_chiral_45(torch.randn(4, 48))
        with self.assertRaises(ValueError):
            dequantize_chiral_35(torch.zeros(4, 15, dtype=torch.uint8))
        with self.assertRaises(ValueError):
            dequantize_chiral_45(torch.zeros(4, 14, dtype=torch.uint8))
        with self.assertRaises(ValueError):
            quantize_chiral_35(torch.randn(4, 64), importance=torch.ones(32))
        with self.assertRaises(TypeError):
            quantize_chiral_35(torch.ones(4, 32, dtype=torch.int32))
        with self.assertRaises(TypeError):
            dequantize_chiral_35(torch.zeros(4, 14, dtype=torch.int32))


class TestBitExactParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = _reference_blocks()

    def test_bit_exact_blocks_cpu_and_cuda(self):
        formats = (
            ("chiral_35", 14, quantize_chiral_35, dequantize_chiral_35, fake_quant_chiral_35,
             ref.quantize_chiral_35, ref.dequantize_chiral_35),
            ("chiral_45", 18, quantize_chiral_45, dequantize_chiral_45, fake_quant_chiral_45,
             ref.quantize_chiral_45, ref.dequantize_chiral_45),
        )
        for device in _available_devices():
            for fmt_name, bbytes, q_fn, deq_fn, fq_fn, ref_q, ref_deq in formats:
                # Test every case individually for crisp failure messages.
                unw_vals = []
                unw_names = []
                w_vals = []
                w_imps = []
                w_names = []
                for name, vals, imp in self.cases:
                    if imp is None:
                        unw_vals.append(vals)
                        unw_names.append(name)
                    else:
                        w_vals.append(vals)
                        w_imps.append(imp)
                        w_names.append(name)

                with self.subTest(device=str(device), fmt=fmt_name, weighted=False):
                    x = torch.tensor(unw_vals, device=device, dtype=torch.float32)
                    packed, deq = q_fn(x, return_dequant=True)
                    deq2 = deq_fn(packed, out_shape=x.shape, dtype=torch.float32)
                    fq = fq_fn(x)
                    self.assertEqual(packed.shape, (len(unw_vals), bbytes))
                    self.assertEqual(deq.cpu().numpy().tobytes(), deq2.cpu().numpy().tobytes())
                    self.assertEqual(deq.cpu().numpy().tobytes(), fq.cpu().numpy().tobytes())
                    for i, name in enumerate(unw_names):
                        exp_bytes = ref_q(unw_vals[i], None)
                        got_bytes = packed[i].cpu().numpy().tobytes()
                        self.assertEqual(got_bytes, exp_bytes, f"byte mismatch on {fmt_name} {device} {name}")
                        exp_f32 = struct.pack("<32f", *ref_deq(exp_bytes))
                        got_f32 = deq[i].cpu().numpy().tobytes()
                        self.assertEqual(got_f32, exp_f32, f"float mismatch on {fmt_name} {device} {name}")

                with self.subTest(device=str(device), fmt=fmt_name, weighted=True):
                    x = torch.tensor(w_vals, device=device, dtype=torch.float32)
                    imp_t = torch.tensor(w_imps, device=device, dtype=torch.float32)
                    packed, deq = q_fn(x, importance=imp_t, return_dequant=True)
                    deq2 = deq_fn(packed, out_shape=x.shape, dtype=torch.float32)
                    fq = fq_fn(x, importance=imp_t)
                    self.assertEqual(packed.shape, (len(w_vals), bbytes))
                    self.assertEqual(deq.cpu().numpy().tobytes(), deq2.cpu().numpy().tobytes())
                    self.assertEqual(deq.cpu().numpy().tobytes(), fq.cpu().numpy().tobytes())
                    for i, name in enumerate(w_names):
                        exp_bytes = ref_q(w_vals[i], w_imps[i])
                        got_bytes = packed[i].cpu().numpy().tobytes()
                        self.assertEqual(got_bytes, exp_bytes, f"byte mismatch on {fmt_name} {device} {name}")
                        exp_f32 = struct.pack("<32f", *ref_deq(exp_bytes))
                        got_f32 = deq[i].cpu().numpy().tobytes()
                        self.assertEqual(got_f32, exp_f32, f"float mismatch on {fmt_name} {device} {name}")

    def test_shapes_dtypes_and_1d_importance_broadcast(self):
        torch.manual_seed(7)
        for device in _available_devices():
            for fmt_name, bbytes, q_fn, deq_fn, fq_fn, ref_q, _ in (
                ("chiral_35", 14, quantize_chiral_35, dequantize_chiral_35, fake_quant_chiral_35,
                 ref.quantize_chiral_35, ref.dequantize_chiral_35),
                ("chiral_45", 18, quantize_chiral_45, dequantize_chiral_45, fake_quant_chiral_45,
                 ref.quantize_chiral_45, ref.dequantize_chiral_45),
            ):
                # 3D tensor with 1D per-channel importance (in_features=64).
                w = torch.randn(2, 3, 64, device=device, dtype=torch.float32)
                imp = torch.rand(64, device=device, dtype=torch.float32) + 0.01
                packed = q_fn(w, importance=imp)
                self.assertEqual(packed.shape, (2, 3, 2 * bbytes))
                # Spot-check every block matches reference.
                w_cpu = w.cpu().tolist()
                imp_cpu = imp.cpu().tolist()
                p_cpu = packed.cpu().numpy()
                for b0 in range(2):
                    for b1 in range(3):
                        for kb in range(2):
                            sl = slice(kb * 32, (kb + 1) * 32)
                            exp = ref_q(w_cpu[b0][b1][sl], imp_cpu[sl])
                            got = p_cpu[b0, b1, kb * bbytes : (kb + 1) * bbytes].tobytes()
                            self.assertEqual(got, exp)

                # float16 and bfloat16 inputs roundtrip bit-identically vs float32 cast.
                for dt in (torch.float16, torch.bfloat16):
                    w_dt = w.to(dt)
                    p_dt = q_fn(w_dt)
                    p_f32 = q_fn(w_dt.float())
                    self.assertTrue(torch.equal(p_dt, p_f32))
                    fq_dt = fq_fn(w_dt)
                    self.assertEqual(fq_dt.dtype, dt)
                    self.assertTrue(torch.equal(fq_dt, deq_fn(p_dt, w_dt.shape, dtype=dt)))

                # Empty tensor.
                empty_w = torch.empty(0, 64, device=device, dtype=torch.float32)
                empty_p = q_fn(empty_w)
                self.assertEqual(empty_p.shape, (0, 2 * bbytes))
                self.assertEqual(deq_fn(empty_p).shape, (0, 64))

                # Multi-chunk consistency (chunk_blocks=1 vs default).
                w2 = torch.randn(4, 128, device=device, dtype=torch.float32)
                self.assertTrue(torch.equal(q_fn(w2, chunk_blocks=1), q_fn(w2)))


class TestModulesAndCalibration(unittest.TestCase):
    def test_chiral_linear_modes_and_state_dict(self):
        torch.manual_seed(123)
        for device in _available_devices():
            for fmt, bbytes in (("chiral_35", 14), ("chiral_45", 18)):
                for bias in (True, False):
                    for dtype in (torch.float32, torch.float16, torch.bfloat16):
                        lin = nn.Linear(128, 50, bias=bias, device=device, dtype=dtype)
                        x = torch.randn(3, 5, 128, device=device, dtype=dtype)
                        q_packed = ChiralLinear.from_linear(lin, fmt=fmt, packed=True)
                        q_unpacked = ChiralLinear.from_linear(lin, fmt=fmt, packed=False)
                        q_chunked = ChiralLinear.from_linear(
                            lin, fmt=fmt, packed=True, chunk_size=17
                        )

                        self.assertEqual(q_packed.weight_packed.dtype, torch.uint8)
                        self.assertEqual(
                            q_packed.weight_nbytes, 50 * (128 // 32) * bbytes
                        )
                        y_packed = q_packed(x)
                        y_unpacked = q_unpacked(x)
                        y_chunked = q_chunked(x)
                        self.assertEqual(y_packed.dtype, dtype)
                        self.assertTrue(torch.equal(y_packed, y_unpacked))
                        # Chunked matmul may use a different cuBLAS tile order; check exact weight
                        # slice equality and tight output agreement.
                        w_full = q_packed.dequantize_weight(dtype=dtype)
                        w_chunk_cat = torch.cat(
                            [
                                q_chunked.dequantize_weight(dtype=dtype, row_start=s, row_end=min(s + 17, 50))
                                for s in range(0, 50, 17)
                            ],
                            dim=0,
                        )
                        self.assertTrue(torch.equal(w_full, w_chunk_cat))
                        tol = {torch.float32: (1e-5, 1e-6), torch.float16: (1e-3, 1e-3), torch.bfloat16: (1e-2, 1e-2)}[dtype]
                        self.assertTrue(torch.allclose(y_packed, y_chunked, rtol=tol[0], atol=tol[1]))
                        self.assertIn(fmt, q_packed.extra_repr())

                        # state_dict roundtrip.
                        sd = q_packed.state_dict()
                        reloaded = ChiralLinear(
                            128, 50, bias=bias, fmt=fmt, packed=True, device=device, dtype=dtype
                        )
                        reloaded.load_state_dict(sd)
                        self.assertTrue(torch.equal(reloaded(x), y_packed))

    def test_quantize_model_and_calibration(self):
        class ToyBlock(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.proj_in = nn.Linear(d, d * 2, bias=False)
                self.proj_out = nn.Linear(d * 2, d, bias=True)
                self.act = nn.GELU()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.proj_out(self.act(self.proj_in(x)))

        class ToyLM(nn.Module):
            def __init__(self, vocab: int = 128, d: int = 64):
                super().__init__()
                self.embed = nn.Embedding(vocab, d)
                self.blocks = nn.Sequential(ToyBlock(d), ToyBlock(d))
                self.odd = nn.Linear(50, d)  # Non-multiple of 32 (skipped)
                self.tiny = nn.Linear(16, d)  # Below min_in_features (skipped)
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(input_ids)
                h = self.blocks(h)
                return self.lm_head(h)

        torch.manual_seed(0)
        for device in _available_devices():
            model = ToyLM().to(device)
            model.train()

            # Check config properties.
            cfg = ChiralConfig(fmt="chiral_35")
            self.assertEqual(cfg.block_bytes, 14)
            self.assertAlmostEqual(cfg.bpw, 3.5)

            # Calibration with dict batches and token cap.
            batches = [{"input_ids": torch.randint(0, 128, (2, 24), device=device)} for _ in range(5)]
            imp_map = collect_activation_importance(model, batches, max_tokens=64)
            self.assertTrue(model.training)  # Restored training mode
            self.assertEqual(len(model._forward_pre_hooks), 0)
            self.assertIn("blocks.0.proj_in", imp_map)
            self.assertIn("blocks.0.proj_out", imp_map)
            self.assertNotIn("lm_head", imp_map)
            self.assertNotIn("odd", imp_map)
            self.assertNotIn("tiny", imp_map)
            self.assertEqual(imp_map["blocks.0.proj_in"].shape, (64,))
            self.assertEqual(imp_map["blocks.0.proj_in"].dtype, torch.float32)

            # Quantize copy (inplace=False) leaves original untouched.
            orig_copy = copy.deepcopy(model)
            q_model, stats = quantize_model(
                model,
                fmt="chiral_35",
                importance_map=imp_map,
                packed=True,
                inplace=False,
                return_stats=True,
            )
            self.assertIsInstance(model.blocks[0].proj_in, nn.Linear)
            self.assertIsInstance(q_model.blocks[0].proj_in, ChiralLinear)
            self.assertIsInstance(q_model.lm_head, nn.Linear)
            self.assertIsInstance(q_model.odd, nn.Linear)
            self.assertIsInstance(q_model.tiny, nn.Linear)
            self.assertEqual(stats["quantized_layers"], 4)
            self.assertEqual(stats["skipped_by_name"], ["lm_head"])
            self.assertEqual(stats["skipped_non_multiple_of_32"], ["odd"])
            self.assertEqual(stats["skipped_too_small"], ["tiny"])
            self.assertAlmostEqual(stats["compression_ratio"], 32.0 / 3.5, places=4)

            ids = torch.randint(0, 128, (2, 12), device=device)
            with torch.no_grad():
                y_fp = orig_copy.eval()(ids)
                y_q = q_model.eval()(ids)
            self.assertEqual(y_q.shape, y_fp.shape)
            self.assertTrue(torch.isfinite(y_q).all())

            # Weighted quantization should reduce activation-weighted error on skewed inputs.
            lin = nn.Linear(128, 64, bias=False, device=device, dtype=torch.float32)
            skew = torch.ones(128, device=device, dtype=torch.float32)
            skew[:16] = 100.0
            _, w_unw = quantize_chiral_35(lin.weight.data, return_dequant=True)
            _, w_imp = quantize_chiral_35(lin.weight.data, importance=skew, return_dequant=True)
            err_unw = (((lin.weight.data - w_unw) ** 2) * skew).mean().item()
            err_imp = (((lin.weight.data - w_imp) ** 2) * skew).mean().item()
            self.assertLess(err_imp, err_unw)

            # Check Tensor & tuple batch handling in collect_activation_importance.
            mlp = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64)).to(device)
            imp_t = collect_activation_importance(mlp, [torch.randn(4, 64)], max_tokens=8)
            imp_tup = collect_activation_importance(mlp, [(torch.randn(4, 64),)], max_tokens=8)
            self.assertEqual(set(imp_t.keys()), {"0", "1"})
            self.assertEqual(set(imp_tup.keys()), {"0", "1"})

    def test_quantize_model_shared_modules_and_tied_weights(self):
        class AliasedAndTiedModel(nn.Module):
            def __init__(self, vocab: int = 96, d: int = 64):
                super().__init__()
                self.embed = nn.Embedding(vocab, d)
                shared = nn.Linear(d, d, bias=False)
                self.alias_a = shared
                self.alias_b = shared
                self.tied_a = nn.Linear(d, d, bias=True)
                self.tied_b = nn.Linear(d, d, bias=True)
                self.tied_b.weight = self.tied_a.weight
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.lm_head.weight = self.embed.weight

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                h = self.embed(ids)
                h = self.alias_b(self.alias_a(h))
                h = self.tied_b(self.tied_a(h))
                return self.lm_head(h)

        torch.manual_seed(11)
        for device in _available_devices():
            with self.subTest(device=str(device)):
                model = AliasedAndTiedModel().to(device)
                self.assertIs(model.alias_a, model.alias_b)
                self.assertIs(model.lm_head.weight, model.embed.weight)
                self.assertIs(model.tied_a.weight, model.tied_b.weight)

                # (a) inplace=False preserves original and keeps aliasing + ties.
                q_copy, stats = quantize_model(
                    model,
                    fmt="chiral_35",
                    skip_modules=(),
                    packed=True,
                    inplace=False,
                    return_stats=True,
                )
                self.assertIsInstance(model.alias_a, nn.Linear)
                self.assertIsInstance(model.alias_b, nn.Linear)
                self.assertIs(model.alias_a, model.alias_b)
                self.assertIsInstance(q_copy.alias_a, ChiralLinear)
                self.assertIs(q_copy.alias_a, q_copy.alias_b)
                self.assertEqual(stats["quantized_layers"], 1)
                self.assertEqual(
                    stats["original_weight_bytes"], 64 * 64 * 4
                )
                self.assertEqual(
                    stats["quantized_weight_bytes"], 64 * (64 // 32) * 14
                )
                # Tied weights skipped and preserved.
                self.assertIsInstance(q_copy.lm_head, nn.Linear)
                self.assertIs(q_copy.lm_head.weight, q_copy.embed.weight)
                self.assertIsInstance(q_copy.tied_a, nn.Linear)
                self.assertIsInstance(q_copy.tied_b, nn.Linear)
                self.assertIs(q_copy.tied_a.weight, q_copy.tied_b.weight)
                self.assertEqual(
                    sorted(stats["skipped_tied"]), ["lm_head", "tied_a", "tied_b"]
                )
                self.assertEqual(stats["skipped_layers"], 3)

                # (b) Skipping one alias skips all aliases of that shared instance.
                q_skip, skip_stats = quantize_model(
                    model,
                    fmt="chiral_35",
                    skip_modules=("alias_b",),
                    inplace=False,
                    return_stats=True,
                )
                self.assertIsInstance(q_skip.alias_a, nn.Linear)
                self.assertIsInstance(q_skip.alias_b, nn.Linear)
                self.assertIs(q_skip.alias_a, q_skip.alias_b)
                self.assertEqual(sorted(skip_stats["skipped_by_name"]), ["alias_a", "alias_b"])
                self.assertEqual(skip_stats["quantized_layers"], 0)

                # (c) allow_untie=True explicitly allows quantizing tied Linear layers.
                q_untie, untie_stats = quantize_model(
                    model,
                    fmt="chiral_45",
                    skip_modules=(),
                    inplace=False,
                    allow_untie=True,
                    return_stats=True,
                )
                self.assertIs(q_untie.alias_a, q_untie.alias_b)
                self.assertIsInstance(q_untie.alias_a, ChiralLinear)
                self.assertIsInstance(q_untie.tied_a, ChiralLinear)
                self.assertIsInstance(q_untie.tied_b, ChiralLinear)
                self.assertIsInstance(q_untie.lm_head, ChiralLinear)
                self.assertIsInstance(q_untie.embed, nn.Embedding)
                self.assertEqual(untie_stats["quantized_layers"], 4)
                self.assertEqual(untie_stats["skipped_tied"], [])

                # (d) inplace=True replaces both alias paths with the same ChiralLinear.
                quantize_model(model, fmt="chiral_35", skip_modules=(), inplace=True)
                self.assertIsInstance(model.alias_a, ChiralLinear)
                self.assertIs(model.alias_a, model.alias_b)
                self.assertIs(model.lm_head.weight, model.embed.weight)
                self.assertIs(model.tied_a.weight, model.tied_b.weight)

                ids = torch.randint(0, 96, (2, 8), device=device)
                with torch.no_grad():
                    self.assertTrue(torch.isfinite(model(ids)).all())

    def test_collect_activation_importance_preserves_mixed_train_eval(self):
        class MixedStateModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(64, 64)
                self.drop1 = nn.Dropout(0.5)
                self.fc2 = nn.Linear(64, 64)
                self.drop2 = nn.Dropout(0.5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.drop2(self.fc2(self.drop1(self.fc1(x))))

        for device in _available_devices():
            with self.subTest(device=str(device)):
                model = MixedStateModel().to(device)
                model.train()
                model.fc1.eval()
                model.drop1.eval()
                model.fc2.train()
                model.drop2.train()
                expected = {name: m.training for name, m in model.named_modules()}
                self.assertEqual(
                    expected,
                    {"": True, "fc1": False, "drop1": False, "fc2": True, "drop2": True},
                )

                imp = collect_activation_importance(
                    model, [torch.randn(4, 64, device=device)], max_tokens=4
                )
                self.assertEqual(set(imp.keys()), {"fc1", "fc2"})
                actual = {name: m.training for name, m in model.named_modules()}
                self.assertEqual(actual, expected)
                self.assertEqual(len(model._forward_pre_hooks), 0)


class TestThroughput(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU throughput test")
    def test_cuda_4096x4096_throughput(self):
        torch.manual_seed(0)
        w = torch.randn(4096, 4096, device="cuda", dtype=torch.float32)
        imp = torch.rand(4096, device="cuda", dtype=torch.float32) + 0.01

        for fmt, q_fn, deq_fn in (
            ("chiral_35", quantize_chiral_35, dequantize_chiral_35),
            ("chiral_45", quantize_chiral_45, dequantize_chiral_45),
        ):
            # Warmup
            p = q_fn(w, importance=imp)
            _ = deq_fn(p, out_shape=w.shape)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            p = q_fn(w, importance=imp)
            torch.cuda.synchronize()
            t_q = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            d = deq_fn(p, out_shape=w.shape)
            torch.cuda.synchronize()
            t_d = (time.perf_counter() - t0) * 1000.0

            print(
                f"\n[CUDA 4096x4096] {fmt}: quantize={t_q:.1f} ms, dequantize={t_d:.1f} ms, "
                f"packed_bytes={p.numel()} ({p.numel() / (w.numel() * 4):.4f}x fp32)"
            )
            self.assertEqual(d.shape, w.shape)
            self.assertLess(t_q, 2000.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
