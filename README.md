<div align="center">

# Chiral

**Maximum-Entropy Mirrored-Coset Quantization (3.5-Bit / 4.5-Bit) for Low-Bit LLM Inference**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](docs/format_spec.md)
[![Inference Engine](https://img.shields.io/badge/Consumer%20GPU%20Engine-llama.cpp--chiral-0D9488.svg)](https://github.com/HypoxanthineOvO/llama.cpp-chiral)
[![arXiv](https://img.shields.io/badge/arXiv-2612.42837-B31B1B.svg)](https://arxiv.org/abs/2612.42837)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Pre--Quantized%20GGUFs-F59E0B.svg)](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)

**English** · [简体中文](README_ZH.md) · [What is Chiral?](#what-is-chiral) · [Reference Implementation](#standalone-reference-implementation) · [Consumer-GPU Engine](#consumer-gpu-inference-toolkit-llamacpp-chiral) · [Benchmarks](#verified-benchmarks) · [Citation](#citation)

</div>

---

## What is Chiral?

Existing sub-4-bit LLM quantization formats struggle with a fundamental efficiency barrier: uniform integer and microscaling formats (such as `Q3_K` or `MXFP4`) lose steep accuracy below 4 bits, while irregular lookup-table quantizers (such as `IQ3_S`) rely on large codebooks and complex bit unpacking that hurt decoding efficiency. **Chiral** attacks this directly from information theory: we analytically derive the **maximum-entropy, minimum-distortion discrete value set** under **mirrored-coset symmetry** (`h_mirror = -rev(h)`). Instead of wasting code states on redundant symmetric levels or paying for runtime table lookups, Chiral packs maximum information into every 3.5-bit (**Chiral-3.5**) and 4.5-bit (**Chiral-4.5**) code while keeping every codebook row resident in 32-bit GPU registers for branchless `PRMT + __dp4a` execution. The same analytical codebook also extends directly to data-free **Chiral-KV-3.5** cache compression.

In apples-to-apples end-to-end evaluations on **`Qwen4-35B-A3B`** (identical 100-chunk multi-domain imatrix and identical protected non-expert tensors), **Chiral-3.5** (`15.22 GiB`) scores **`342.5 / 800`** (Fair) and **`339.8 / 800`** (Release, `6.7184` WikiText-2 PPL) across our 8-task real-world coding & agent suite — outperforming apples-to-apples **`IQ3_S` Fair** (`14.98 GiB`, `302.2 / 800`, `6.8997` PPL) by **+37.6 to +40.3 points** and edging standard 4-bit `Q4_K_M` (`20.49 GiB`, `337.2 / 800`) while saving **`5.27 GiB`** of VRAM. At the 4-bit footprint, **`Chiral-4.5 M`** (`20.42 GiB`, `68 MiB` smaller than `Q4_K_M`) scores **`354.7 / 800`** (**+17.5 points** over `Q4_K_M`, including **`195.7 / 400`** across all 4 repository code reviews — matching `Q8_0` at `193.3`) and beats same-imatrix `Q4_K_M` on full WikiText-2 PPL (`6.6718` vs `6.6738`).

Just as importantly, these exact bit-widths line up cleanly with today's strongest compact open-weight models and consumer single-GPU memory tiers. For a 35B-A3B MoE model like `Qwen4-35B-A3B`, **Chiral-3.5 (`15.22 GiB`) fits comfortably on a single 24 GB GPU (RTX 4090 / 3090)** with enough headroom left for **full 1M (`1,048,576`) context and native Multi-Token Prediction (`22.30 GiB` net peak VRAM, `0 OOM`, `4/4` Needle hits)**, while **`Chiral-4.5 M` (`20.42 GiB`) or compact `Chiral-4.5` (`19.07 GiB`) lets single 32 GB GPUs (RTX 5090)** surpass `Q4_K_M` at **`202–211 tok/s`** decode throughput.

<p align="center">
  <img src="assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B capability, 1M+MTP throughput, and RTX 4090 VRAM breakdown" width="100%">
</p>

### What This Repository Contains

This main repository (`Chiral`) holds the **format specification and standalone reference implementation**:

- **Format Specification ([docs/format_spec.md](docs/format_spec.md)):** Bit-exact wire layouts for `Chiral-3.5` (`14 B / 32 weights`), `Chiral-4.5` (`18 B / 32 weights`), `E5M3` scales, mirrored-coset codebooks, and `Chiral-KV-3.5`.
- **Standalone Reference Codec ([reference/](reference/)):** Self-contained C11/C++17 (`chiral_format.h`) and Python (`chiral_ref.py`) quantize/dequantize implementations plus unit tests (`test_reference.py`), cross-verified bit-for-bit against our production CPU/CUDA kernels.
- **PyTorch Package ([chiral_torch/](chiral_torch/)):** Installable, vectorized CPU/CUDA PyTorch package (`chiral-torch`) with bit-exact `Chiral-3.5` / `Chiral-4.5` codecs, packed `ChiralLinear` modules, activation-importance calibration, and HuggingFace evaluation example ([examples/eval_hf_model.py](examples/eval_hf_model.py)).
- **Consumer-GPU Inference Engine ([`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)):** Maintained in a dedicated companion repository (detailed below) so the core Chiral format and reference codec stay clean and self-contained here.

> Hardware RTL and 28 nm EDA files from the Chiral paper are maintained separately and are not included in this pure-software release.

---

## Standalone Reference Implementation

To inspect Chiral's exact bit layout, test quantization error on your own tensors, or port Chiral to another framework (PyTorch, Triton, vLLM, etc.), start with [`reference/`](reference/):

| File | Description |
|---|---|
| [`reference/chiral_format.h`](reference/chiral_format.h) | Dependency-free C11/C++17 header defining `chiral_block_35` (`14 B`), `chiral_block_45` (`18 B`), `E5M3` scale decoding, mirrored coset tables, and scalar quantize/dequantize |
| [`reference/chiral_ref.py`](reference/chiral_ref.py) | Pure-Python reference implementation of `Chiral-3.5` & `Chiral-4.5` (pack, unpack, importance-weighted quantize, dequantize) |
| [`reference/test_reference.py`](reference/test_reference.py) | Self-contained verification suite (wire sizes, chiral symmetry, reserved scales, edge cases, and Python-vs-C bit-exact parity) |
| [`chiral_torch/`](chiral_torch/) | Installable vectorized PyTorch package (`chiral-torch`) matching the reference bit-for-bit on CPU/CUDA, with `ChiralLinear`, `quantize_model`, and `collect_activation_importance` |
| [`examples/eval_hf_model.py`](examples/eval_hf_model.py) | End-to-end HuggingFace causal LM calibration, quantization, and WikiText-2 PPL example |
| [`docs/format_spec.md`](docs/format_spec.md) | Complete wire-format and mathematical specification |

```bash
python3 reference/test_reference.py
```

### PyTorch Integration (`chiral-torch`)

Install directly from GitHub or locally in editable mode (`torch>=2.0`, optional `[eval]` extras for `transformers` / `datasets`):

```bash
pip install git+https://github.com/HypoxanthineOvO/Chiral.git
# or from a local clone:
pip install -e ".[eval]"
```

```python
import torch
from chiral_torch import collect_activation_importance, quantize_chiral_35, quantize_model

packed = quantize_chiral_35(weight)  # uint8, 14 bytes / 32 weights (bit-exact with reference)
imp = collect_activation_importance(model, calib_batches, max_tokens=4096)
model = quantize_model(model, fmt="chiral_35", importance_map=imp, packed=True)
```

For end-to-end HuggingFace WikiText-2 perplexity evaluation, see [`examples/eval_hf_model.py`](examples/eval_hf_model.py). Run the full PyTorch parity suite with `python3 tests/test_chiral_torch.py`.

### Format Summary

| Format | Block Size | Wire Size | Nominal BPW | Codebook & Scale Layout | GPU Unpack |
|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | 32 | 14 B | **3.50** | 1 B `E5M3` scale (`%4==0` couples heavy-tail `z0` bank) + 4×2-bit coset selectors + 32×3-bit indices | Branchless `2-PRMT + __dp4a` |
| **Chiral-4.5** (`MC45_4x1`) | 32 | 18 B | **4.50** | 1 B `E5M3` scale + 8×1-bit mirror selectors + 32×4-bit nibbles (16-entry mirrored Lloyd-Max table) | Branchless `3-PRMT + __dp4a` |
| **Chiral-KV-3.5** | 32 | 14 B | **3.50** | Analytical, data-free reuse of `MC35_Z0` + warp-level 2-candidate GPU encoder (`c <= 208`) | Zero-spill `fattn-vec` & tile-decoded MMA FA |

---

## Consumer-GPU Inference Toolkit (`llama.cpp-chiral`)

To validate Chiral under real local-deployment workloads rather than offline fake-quantization perplexity, we built a dedicated consumer-GPU inference repository: **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)** *(companion repository based on `llama.cpp` `b13710`)*.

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
| **32 GB** (RTX 5090) | `Chiral-4.5 M` (`20.42 GiB`) / `Chiral-4.5` (`19.07 GiB`) | `q8_0` or `chiral_35` | `256K–1M` + MTP | `23.88 GiB` (256K `q8_0`) / `19.30 GiB` (4K) | `202.6 t/s` (`Chiral-4.5 M`, 256K mean) · `211.3 t/s` (`Chiral-4.5`, 4K) |

**Pre-Quantized GGUF Weights (Hugging Face):**
- **MoE (`24 GB` / `32 GB`):** [`Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF) (`Chiral-3.5` Fair/Release `15.22 GiB`, `Chiral-4.5 M` `20.42 GiB`, multi-domain imatrix)
- **Dense (`16 GB` / `24 GB`):** [`Hypoxanthine/Qwen3.8-27B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen3.8-27B-Chiral-GGUF) (`Chiral-3.5` `12.10 GiB`, `Chiral-4.5` `14.65 GiB`, `Chiral-4.5 M` `15.61 GiB`, multi-domain imatrix)

See **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)** for build flags, quantization commands, and ready-to-run `llama-server` presets.

---

## Verified Benchmarks

### 1. `Qwen4-35B-A3B` Internal 8-Task Coding & Agent Suite & WikiText-2 PPL

Evaluated with identical inference and agent settings (`-fa on -ngl 99 -ctk q8_0 -ctv q8_0`, CPU-mmap lazy `engram-Q8_0.gguf`, reasoning on) on our internal 8-task real-world coding & agent suite (**A–D**: 4 repository & engineering code reviews, **E**: Python codebase overfit & boundary audit, **F–G**: 2 cross-file C++ GPU-simulator bugfixes, **H**: 12 MB long-context retrieval & synthesis; 100 pts each):

| Precision | Size (GiB / BPW) | WT2 Full (145c) | A | B | C | D | E | F | G | H | Total (/ 800) | 24 GB GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 (16.01) | — | **37.0** | 48.3 | 56.0 | **62.0** | 55.0 | **85.0** | 2.5 | 89.7 | **435.5** | ✗ |
| `Q8_0` | 35.60 (8.52) | — | 34.0 | 50.3 | 50.7 | 58.3 | 55.0 | **85.0** | 2.5 | **91.0** | **426.8** | ✗ |
| **`Chiral-4.5 M`** | **20.42 (4.88)** | **6.6718** | 33.0 | **60.0** | 47.0 | 55.7 | **60.0** | 7.5 | 2.5 | 89.0 | **354.7** | △ (`~128K`) |
| **`Chiral-3.5` (Fair)** | **15.22 (3.64)** | 6.7351 | 33.7 | 40.0 | 49.7 | 55.3 | **60.0** | 15.0 | 2.5 | 86.3 | **342.5** | ✓ (`1M+MTP`) |
| **`Chiral-3.5` (Release)** | **15.22 (3.64)** | **6.7184** | 31.3 | 43.7 | **57.3** | 54.3 | **60.0** | 0.0 | 2.5 | 90.7 | **339.8** | ✓ (`1M+MTP`) |
| `Q4_K_M` | 20.49 (4.90) | 6.6738\* | 33.7 | 51.7 | 46.7 | 49.3 | **60.0** | 15.0 | 2.5 | 78.3 | 337.2 | △ (`~128K`) |
| `IQ3_S` (Fair) | 14.98 (3.58) | 6.8997 | 34.3 | 29.0 | 41.7 | 56.3 | 55.0 | 0.0 | 2.5 | 83.3 | 302.2 | ✓ |

<sub>Legend: `✓` fits comfortably (`1M+MTP` verified for `Chiral-3.5`), `△` fits short/mid context only, `✗` exceeds 24 GB VRAM. `Chiral-3.5`, `Chiral-4.5 M`, and `IQ3_S (Fair)` share the exact same 100-chunk multi-domain imatrix and identical protected non-expert tensors (`Q4_K`/`Q6_K`/`Q8_0`); default unprotected `IQ3_S` (`14.75 GiB`, wiki imatrix) scored `268.2 / 800`. \*Under the same 100-chunk multi-domain imatrix, `Q4_K_M` measures `6.6738` WT2 PPL (`6.6635` with a wiki-only imatrix); both `Chiral-4.5 M` (`6.6718`) and pure-expert `Chiral-4.5` (`19.07 GiB`, `6.6723`) beat same-imatrix `Q4_K_M`. Across the 4 code-review tasks (`A–D`), `Chiral-4.5 M` (`195.7`) leads `Q8_0` (`193.3`) and `Q4_K_M` (`181.3`), and `Chiral-3.5 (Release)` (`186.7`) also surpasses `Q4_K_M` while saving `5.27 GiB`.</sub>

### 2. Single RTX 4090 (24 GB) Full 1M Context + Native MTP (`d=2`)

| Context Length | Needle | Prefill (tok/s) | Decode (tok/s) | MTP Accept Rate | Graph Reallocs | Net Peak VRAM |
|---|:---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

Short-context (`2K`) RTX 4090 decode with `Chiral-KV-3.5` reaches **`160.0 t/s`** (`no_mtp`) and **`192.6 t/s`** (`MTP d=2`) on real Chinese+Python coding (`231.3–235.3 t/s` on WikiText), within `2.2%–3.4%` of `q8_0` KV while matching `q8_0`/`f16` WikiText-2 PPL (`5.9413` vs `5.9426` / `5.9364`).

### 3. Single RTX 5090 (32 GB) `Chiral-4.5` vs. `Q4_K` / `Q4_K_M`

| Model | Size (GiB / BPW) | WT2 10c PPL | WT2 Full (145c) PPL | Decode (tok/s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **`Chiral-4.5 M`** *(21× `Q6_K`, 100c imatrix)* | **20.42 (4.88)** | 5.8484 | **6.6718** | **202.6** *(256K server)* | **24,453 MiB** *(256K ctx)* |
| **`Chiral-4.5`** *(pure experts, 100c imatrix)* | **19.07 (4.56)** | **5.8367** | **6.6723** | **211.3** *(4K CLI)* | **19,765 MiB** *(4K CLI)* |
| `Q4_K_M` *(100c same-imatrix / 20c wiki)* | 20.49 (4.90) | 5.8781 / 5.8421 | 6.6738 / 6.6635 | 218.5 *(4K CLI)* | 21,093 MiB *(4K CLI)* |
| `experts-Q4_K` *(same-byte control)* | 19.07 (4.56) | 5.8455 | 6.6732 | 223.3 *(4K CLI)* | 19,765 MiB *(4K CLI)* |
| `Chiral-3.5` *(Release, 100c imatrix)* | 15.22 (3.64) | 5.9144 | 6.7184 | 216.9 *(4K CLI)* | 15,925 MiB *(4K CLI)* |
| `IQ3_S` *(Fair, 430 protected, 100c imatrix)* | 14.98 (3.58) | 6.0546 | 6.8997 | 193.1 *(256K server)* | 19,050 MiB *(256K ctx)* |

---

## Roadmap

- **Current (`v1.0`):** Bit-exact `Chiral-3.5` & `Chiral-4.5` reference codecs, full `llama.cpp-chiral` CPU/CUDA engine, data-free `Chiral-KV-3.5`, 24 GB RTX 4090 1M+MTP & 32 GB RTX 5090 deployment, opt-in offline second-order refinement.
- **Next:** Tail-rollback QSA table updates for faster 1M+MTP decode, KL-sensitivity `3.5 + 4.5` mixed precision, and next-generation mathematically structured formats (such as 4.0-bit `Chiral v2`) plus additional inference backends.

---

## Citation

```bibtex
@article{he2026chiral,
  title         = {Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference},
  author        = {He, Yunxiang and Chen, Quanyu and Lou, Xin},
  journal       = {arXiv preprint arXiv:2612.42837},
  year          = {2026},
  eprint        = {2612.42837},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.42837},
  note          = {Equal contribution: Yunxiang He and Quanyu Chen; corresponding author: Xin Lou (ShanghaiTech University)}
}
```

## License

Released under the [MIT License](LICENSE).
