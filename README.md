<div align="center">

# Chiral

**Maximum-Entropy Mirrored-Coset Quantization (3.5-Bit / 4.5-Bit) for Low-Bit LLM Inference**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](docs/format_spec.md)
[![Inference Engine](https://img.shields.io/badge/Consumer%20GPU%20Engine-llama.cpp--chiral-0D9488.svg)](#consumer-gpu-inference-toolkit-llamacpp-chiral)
[![Paper](https://img.shields.io/badge/Paper-arXiv%20(Coming%20Soon)-475569.svg)](#citation)

**English** · [简体中文](README_ZH.md) · [What is Chiral?](#what-is-chiral) · [Reference Implementation](#standalone-reference-implementation) · [Consumer-GPU Engine](#consumer-gpu-inference-toolkit-llamacpp-chiral) · [Benchmarks](#verified-benchmarks) · [Citation](#citation)

</div>

---

## What is Chiral?

Existing sub-4-bit LLM quantization formats struggle with a fundamental efficiency barrier: uniform integer and microscaling formats (such as `Q3_K` or `MXFP4`) lose steep accuracy below 4 bits, while irregular lookup-table quantizers (such as `IQ3_S`) rely on large codebooks and complex bit unpacking that hurt decoding efficiency. **Chiral** attacks this directly from information theory: we analytically derive the **maximum-entropy, minimum-distortion discrete value set** under **mirrored-coset symmetry** (`h_mirror = -rev(h)`). Instead of wasting code states on redundant symmetric levels or paying for runtime table lookups, Chiral packs maximum information into every 3.5-bit (**Chiral-3.5**) and 4.5-bit (**Chiral-4.5**) code while keeping every codebook row resident in 32-bit GPU registers for branchless `PRMT + __dp4a` execution. The same analytical codebook also extends directly to data-free **Chiral-KV-3.5** cache compression.

In end-to-end evaluations on **`Qwen4-35B-A3B`**, **Chiral-3.5** scores **`185.0 / 500`** (Fair) and **`180.7 / 500`** (Release, `6.7184` WikiText-2 PPL) on our 5-task real-world agent suite — outperforming same-size `IQ3_S` (`142.9 / 500`) by **+42.1 points** and staying close to standard 4-bit `Q4_K_M` (`213.7 / 500`) while saving **`5.27 GiB`** of VRAM. At 4.5 bits, **Chiral-4.5** (`19.07 GiB`) beats exact byte-matched `experts-Q4_K` on WikiText-2 PPL (`6.6723` vs `6.6732`) and delivers comparable real-world performance to `Q4_K_M` while saving **`1.42 GiB`**.

Just as importantly, these exact bit-widths line up cleanly with today's strongest compact open-weight models and consumer single-GPU memory tiers. For a 35B-A3B MoE model like `Qwen4-35B-A3B`, **Chiral-3.5 (`15.22 GiB`) fits comfortably on a single 24 GB GPU (RTX 4090 / 3090)** with enough headroom left for **full 1M (`1,048,576`) context and native Multi-Token Prediction (`22.30 GiB` net peak VRAM, `0 OOM`, `4/4` Needle hits)**, while **Chiral-4.5 (`19.07 GiB`) lets single 32 GB GPUs (RTX 5090)** run at an even higher precision tier with `211+ tok/s` decode throughput.

<p align="center">
  <img src="assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B capability, 1M+MTP throughput, and RTX 4090 VRAM breakdown" width="100%">
</p>

### What This Repository Contains

This main repository (`Chiral`) holds the **format specification and standalone reference implementation**:

- **Format Specification ([docs/format_spec.md](docs/format_spec.md)):** Bit-exact wire layouts for `Chiral-3.5` (`14 B / 32 weights`), `Chiral-4.5` (`18 B / 32 weights`), `E5M3` scales, mirrored-coset codebooks, and `Chiral-KV-3.5`.
- **Standalone Reference Codec ([reference/](reference/)):** Self-contained C11/C++17 (`chiral_format.h`) and Python (`chiral_ref.py`) quantize/dequantize implementations plus unit tests (`test_reference.py`), cross-verified bit-for-bit against our production CPU/CUDA kernels.
- **Consumer-GPU Inference Engine (`llama.cpp-chiral`):** Maintained in a dedicated companion repository (detailed below) so the core Chiral format and reference codec stay clean and self-contained here.

> Hardware RTL and 28 nm EDA files from the Chiral paper are maintained separately and are not included in this pure-software release.

---

## Standalone Reference Implementation

To inspect Chiral's exact bit layout, test quantization error on your own tensors, or port Chiral to another framework (PyTorch, Triton, vLLM, etc.), start with [`reference/`](reference/):

| File | Description |
|---|---|
| [`reference/chiral_format.h`](reference/chiral_format.h) | Dependency-free C11/C++17 header defining `chiral_block_35` (`14 B`), `chiral_block_45` (`18 B`), `E5M3` scale decoding, mirrored coset tables, and scalar quantize/dequantize |
| [`reference/chiral_ref.py`](reference/chiral_ref.py) | Pure-Python reference implementation of `Chiral-3.5` & `Chiral-4.5` (pack, unpack, importance-weighted quantize, dequantize) |
| [`reference/test_reference.py`](reference/test_reference.py) | Self-contained verification suite (wire sizes, chiral symmetry, reserved scales, edge cases, and Python-vs-C bit-exact parity) |
| [`docs/format_spec.md`](docs/format_spec.md) | Complete wire-format and mathematical specification |

```bash
python3 reference/test_reference.py
```

### Format Summary

| Format | Block Size | Wire Size | Nominal BPW | Codebook & Scale Layout | GPU Unpack |
|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | 32 | 14 B | **3.50** | 1 B `E5M3` scale (`%4==0` couples heavy-tail `z0` bank) + 4×2-bit coset selectors + 32×3-bit indices | Branchless `2-PRMT + __dp4a` |
| **Chiral-4.5** (`MC45_4x1`) | 32 | 18 B | **4.50** | 1 B `E5M3` scale + 8×1-bit mirror selectors + 32×4-bit nibbles (16-entry mirrored Lloyd-Max table) | Branchless `3-PRMT + __dp4a` |
| **Chiral-KV-3.5** | 32 | 14 B | **3.50** | Analytical, data-free reuse of `MC35_Z0` + warp-level 2-candidate GPU encoder (`c <= 208`) | Zero-spill `fattn-vec` & tile-decoded MMA FA |

---

## Consumer-GPU Inference Toolkit (`llama.cpp-chiral`)

To validate Chiral under real local-deployment workloads rather than offline fake-quantization perplexity, we built a dedicated consumer-GPU inference repository: **`llama.cpp-chiral`** *(companion repository based on `llama.cpp` `b13710`)*.

`llama.cpp-chiral` is our active **personal single-card inference engine** for pushing 24 GB and 32 GB GPUs through mathematically structured low-bit formats and system-level CUDA optimizations:

- **Production CPU AVX2 & CUDA Kernels:** Bit-exact AVX2 quantizer, branchless `2-PRMT` (`Chiral-3.5`) & `3-PRMT` (`Chiral-4.5`) CUDA MMVQ/MMQ/Fused-SwiGLU kernels, and a `(cc, nsm)` device policy table across `Ampere+` GPUs (calibrated for RTX 4090 & RTX 5090, conservative defaults for unmeasured GPUs).
- **24 GB Single-Card 1M Context + Native MTP:** Native quantized MMA FlashAttention decoding `q4_0 / q8_0 / chiral_35` K/V tiles directly in shared memory — removing the `~2 GiB` full-layer F16 KV scratch copy — paired with data-free `Chiral-KV-3.5` and zero-spill vector attention (`REG:255 STACK:24 → REG:96 STACK:0`).
- **Sparse-Indexer 1M Acceleration:** Fused quantized `GET_ROWS + lightning_indexer` (eliminating `1.28–2.56 GiB/tok` of intermediate F32 traffic) + GPU-resident incremental QSA tables (`~11–18 MiB` at 1M, `0 / 0` graph reallocations, `+15%–24%` 512K/1M decode speedup).
- **Fair vs. Release Separation:** Default `llama-quantize ... CHIRAL_35 / CHIRAL_45` stays a standard imatrix baseline. Opt-in zero-inference-overhead offline refinement (`--chiral-gram-only` + `--chiral-refine`: hybrid Gram + Block-GPTQ + 32-dim CDQuant + `pow2` scaling) cuts Hessian error by **26.93%** with zero runtime, byte, or VRAM cost.
- **Built for Future Iterations:** Keeping the engine separate lets `llama.cpp-chiral` evolve continuously with upcoming mathematically driven formats (such as 4.0-bit / `Chiral v2` and new KV schemes) while keeping the `Chiral` main repository clean and backend-agnostic.

### Single-Card Deployment Guide (`Qwen4-35B-A3B`)

| Target GPU | Recommended Weight | KV Cache | Context + MTP | Net Peak VRAM | Verified Decode Speed |
|---|---|---|---|---:|---|
| **24 GB** (RTX 4090 / 3090) | `Chiral-3.5` (`15.22 GiB`) | `chiral_35` (data-free) | **Full 1M + MTP (`d=2`)** | **`22.30 GiB`** | `192.6 t/s` (2K) · `157.1 t/s` (32K) · `98.3 t/s` (512K) · `58.9 t/s` (1M) |
| **32 GB** (RTX 5090) | `Chiral-4.5` (`19.07 GiB`) | `q8_0` or `chiral_35` | `128K–1M` + MTP | `19.30 GiB` (4K) / `20.83 GiB` (128K `q8_0`) | `211.3 t/s` (`no_mtp`, 4K) · `195.9 t/s` (128K server mean) |

See **`llama.cpp-chiral`** for build flags, quantization commands, and ready-to-run `llama-server` presets.

---

## Verified Benchmarks

### 1. `Qwen4-35B-A3B` Internal 5-Task Real-World Agent Suite & WikiText-2 PPL

Evaluated with identical inference and agent settings (`-c 131072 -fa on -ngl 99 -ctk q8_0 -ctv q8_0`, CPU-mmap lazy `engram-Q8_0.gguf`, reasoning on) on our internal 5-task suite (**A/B**: repository code review, **C**: cross-file C++ GPU-simulator bugfix, **D**: 12 MB novel lore retrieval, **E**: WebGL frontend engineering; 100 pts each):

| Precision | Size (GiB / BPW) | WT2 Full (145c) | Task A | Task B | Task C | Task D | Task E | Total (/ 500) | 24 GB GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 (16.01) | — | **37.0** | 48.3 | **85.0** | 89.7 | 60.0 | **320.0** | ✗ |
| `Q8_0` | 35.60 (8.52) | — | 34.0 | 50.3 | **85.0** | **91.0** | **75.0** | **335.3** | ✗ |
| `Q4_K_M` | 20.49 (4.90) | 6.6635 | 33.7 | **51.7** | 15.0 | 78.3 | 35.0 | 213.7 | △ (`~128K`) |
| **`Chiral-4.5` (Fair)** | **19.07 (4.56)** | **6.6723** | —\* | 48.3 | 0.0 | 88.3 | 30.0 | 166.7\* | △ (`~128K`) |
| **`Chiral-3.5` (Fair)** | **15.22 (3.64)** | 6.7351 | 33.7 | 40.0 | 15.0 | 86.3 | 10.0 | **185.0** | ✓ (`1M+MTP`) |
| **`Chiral-3.5` (Release)** | **15.22 (3.64)** | **6.7184** | 31.3 | 43.7 | 0.0 | **90.7** | 15.0 | 180.7 | ✓ (`1M+MTP`) |
| `IQ3_S` | 14.75 (3.53) | 6.8778 | 24.3 | 41.3 | 0.0 | 77.3 | 0.0 | 142.9 | ✓ |

<sub>Legend: `✓` fits comfortably (`1M+MTP` verified for `Chiral-3.5`), `△` fits short/mid context only, `✗` exceeds 24 GB VRAM. Task E is blind-reviewed by a human evaluator on live WebGL builds. \*`Chiral-4.5` hit a single-step `length` truncation on Task A (`166.7` is the sum of the 4 completed tasks). On WikiText-2, `Chiral-4.5` (`19.07 GiB`) beats exact same-byte `experts-Q4_K` on both 10-chunk (`5.8367` vs `5.8455`) and full 145-chunk (`6.6723` vs `6.6732`).</sub>

### 2. Single RTX 4090 (24 GB) Full 1M Context + Native MTP (`d=2`)

| Context Length | Needle | Prefill (tok/s) | Decode (tok/s) | MTP Accept Rate | Graph Reallocs | Net Peak VRAM |
|---|:---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

Short-context (`2K`) RTX 4090 decode with `Chiral-KV-3.5` reaches **`160.0 t/s`** (`no_mtp`) and **`192.6 t/s`** (`MTP d=2`) on real Chinese+Python coding (`231.3–235.3 t/s` on WikiText), within `2.2%–3.4%` of `q8_0` KV while matching `q8_0`/`f16` WikiText-2 PPL (`5.9413` vs `5.9426` / `5.9364`).

### 3. Single RTX 5090 (32 GB) `Chiral-4.5` vs. `Q4_K` / `Q4_K_M`

| Model | Size (GiB / BPW) | WT2 10c PPL | WT2 Full (145c) PPL | Prefill (tok/s) | Decode (tok/s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`Chiral-4.5` (Fair)** | **19.07 (4.56)** | **5.8367** | **6.6723** | 3,177.7 | **211.3** | **19,765 MiB** (`-1,328` vs `Q4_K_M`) |
| `experts-Q4_K` (same-byte) | 19.07 (4.56) | 5.8455 | 6.6732 | 3,567.9 | 223.3 | 19,765 MiB |
| `Q4_K_M` | 20.49 (4.90) | 5.8421 | 6.6635 | 3,734.5 | 218.5 | 21,093 MiB |
| `Chiral-3.5` (Release) | 15.22 (3.64) | 5.9144 | 6.7184 | 3,428.7 | 216.9 | 15,925 MiB |

---

## Roadmap

- **Current (`v0.1`):** Bit-exact `Chiral-3.5` & `Chiral-4.5` reference codecs, full `llama.cpp-chiral` CPU/CUDA engine, data-free `Chiral-KV-3.5`, 24 GB RTX 4090 1M+MTP & 32 GB RTX 5090 deployment, opt-in offline second-order refinement.
- **Next:** Tail-rollback QSA table updates for faster 1M+MTP decode, KL-sensitivity `3.5 + 4.5` mixed precision, and next-generation mathematically structured formats (such as 4.0-bit `Chiral v2`) plus additional inference backends.

---

## Citation

```bibtex
@article{he2026chiral,
  title   = {Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference},
  author  = {He, Yunxiang and Chen, Quanyu and Lou, Xin},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
  note    = {Equal contribution: Yunxiang He and Quanyu Chen; corresponding author: Xin Lou (ShanghaiTech University)}
}
```

## License

Released under the [MIT License](LICENSE).
