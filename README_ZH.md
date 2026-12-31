<div align="center">

# Chiral

**基于最大信息熵镜像陪集构造的 3.5-bit / 4.5-bit 大模型低比特量化格式家族**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](docs/format_spec.md)
[![Inference Engine](https://img.shields.io/badge/消费级单卡推理引擎-llama.cpp--chiral-0D9488.svg)](https://github.com/HypoxanthineOvO/llama.cpp-chiral)
[![arXiv](https://img.shields.io/badge/arXiv-2612.42837-B31B1B.svg)](https://arxiv.org/abs/2612.42837)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-预量化权重-F59E0B.svg)](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)

[English](README.md) · **简体中文** · [什么是 Chiral](#什么是-chiral) · [独立参考实现](#独立参考实现) · [消费级推理引擎](#消费级单卡推理工具包llamacpp-chiral) · [实测结果](#实测结果) · [引用](#引用)

</div>

---

## 什么是 Chiral？

现有的 4-bit 以下大模型量化长期受限于效率瓶颈：均匀整数和微缩放格式（如 `Q3_K`、`MXFP4`）一旦压到 4-bit 以下精度就会明显下滑；而不规则查表量化（如 `IQ3_S`）依赖大码表和复杂位解包，解码开销高且容易损失复杂任务表现。我们希望设计一套**编码效率最高、硬件解包最轻的量化方式**——**Chiral** 从信息论与解析优化出发，在**镜像陪集对称约束（`h_mirror = -rev(h)`）**下解析求解**信息熵最高、重构失真最小的离散数值集合**。不把码位浪费在冗余对称点上，也不依赖运行期大表查表，Chiral 把最大有效信息密度压进每权重 3.5-bit（**Chiral-3.5**）与 4.5-bit（**Chiral-4.5**）中，同时每行码本可直接常驻 32-bit GPU 寄存器，走完全无分支的 `PRMT + __dp4a` 解包计算；同一套解析码本还直接延伸到无校准数据的 **Chiral-KV-3.5** 缓存压缩。

在 **`Qwen4-35B-A3B`** 端到端公平对照（完全相同的 100 块多域 imatrix 与完全一致的非专家层保护）中，**Chiral-3.5**（`15.22 GiB`）在我们内部的 8 项真实代码与 Agent 评测集上拿到 **`342.5 / 800`**（公平版）和 **`339.8 / 800`**（精炼版，WT2 PPL `6.7184`），在同配方条件下依然领先 **`IQ3_S` 公平版**（`14.98 GiB`，`302.2 / 800`，PPL `6.8997`）**+37.6 至 +40.3 分**，且总分小幅反超常规 4-bit `Q4_K_M`（`20.49 GiB`，`337.2 / 800`）的同时省下 **`5.27 GiB`** 显存。在 4-bit 体量档位，**`Chiral-4.5 M`**（`20.42 GiB`，比 `Q4_K_M` 还小 `68 MiB`）拿到 **`354.7 / 800`**（领先 `Q4_K_M` **+17.5 分**，其中 4 项代码仓库审查合计 **`195.7 / 400`**，追平 `Q8_0` 的 `193.3`），同 imatrix 下 WikiText-2 全量 PPL 也优于 `Q4_K_M`（`6.6718` vs `6.6738`）。

这套位宽设计刚好对上了当下最强开源轻量模型与个人消费级显卡的显存边界。以目前最强的开源小 MoE 模型之一 `Qwen4-35B-A3B` 为例：**Chiral-3.5（`15.22 GiB`）正好能把它完整塞进单张 24 GB 消费级显卡（RTX 4090 / 3090）**，并且留出充足空间跑通 **完整 1M（`1,048,576`）上下文 + 原生 MTP（净峰值 `22.30 GiB`，零 OOM，4 档大海捞针全命中）**；**`Chiral-4.5 M`（`20.42 GiB`）与轻装版 `Chiral-4.5`（`19.07 GiB`）则面向 32 GB 单卡（RTX 5090）**，在超越 `Q4_K_M` 精度的同时稳定跑出 **`202–211 tok/s`** 的生成速度。

<p align="center">
  <img src="assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B 真实任务能力、1M+MTP 吞吐与 RTX 4090 显存账本" width="100%">
</p>

### 本仓库包含什么

本主仓库（`Chiral`）聚焦 **Chiral 格式规范与轻量独立的参考实现**：

- **格式规范（[docs/format_spec.md](docs/format_spec.md)）：** `Chiral-3.5`（14 B / 32 权重）、`Chiral-4.5`（18 B / 32 权重）、`E5M3` 尺度编码、镜像陪集码表与 `Chiral-KV-3.5` 的位级定义。
- **独立参考编解码器（[reference/](reference/)）：** 无外部依赖的 C11/C++17（`chiral_format.h`）与 Python（`chiral_ref.py`）参考量化/反量化代码及自测脚本（`test_reference.py`），与生产推理内核逐位一致，方便几分钟内读透全部算法细节或移植到其他框架。
- **PyTorch 工具包（[chiral_torch/](chiral_torch/)）：** 可直接安装的向量化 CPU/CUDA PyTorch 包（`chiral-torch`），与参考实现逐位一致，提供打包存储的 `ChiralLinear`、激活重要性校准及 HuggingFace 评测示例（[examples/eval_hf_model.py](examples/eval_hf_model.py)）。
- **消费级单卡推理工具包（[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)）：** 放在独立配套仓库维护（见下文），保持主仓目录清爽。

> 论文中的 28 nm RTL 与 EDA 硬件工程独立维护，不包含在本纯软件开源仓库中。

---

## 独立参考实现

如果你想快速核对位级格式、在自己的权重张量上测试量化误差，或将其移植到 PyTorch / Triton / vLLM，直接查看 [`reference/`](reference/)：

| 文件 | 说明 |
|---|---|
| [`reference/chiral_format.h`](reference/chiral_format.h) | 无依赖 C11/C++17 单头文件：定义 `chiral_block_35`（`14 B`）、`chiral_block_45`（`18 B`）、`E5M3` 解码、镜像码表及标量量化/反量化 |
| [`reference/chiral_ref.py`](reference/chiral_ref.py) | 纯 Python 参考实现，完整支持 `Chiral-3.5` 与 `Chiral-4.5` 的打包、解包、带权量化与反量化 |
| [`reference/test_reference.py`](reference/test_reference.py) | 独立自测脚本（校验字节大小、镜像对称性、保留尺度、极端边界，以及 Python 与 C 逐位一致） |
| [`chiral_torch/`](chiral_torch/) | 可安装的向量化 PyTorch 包（`chiral-torch`），CPU/CUDA 与参考实现逐位一致，含 `ChiralLinear`、`quantize_model` 与 `collect_activation_importance` |
| [`examples/eval_hf_model.py`](examples/eval_hf_model.py) | HuggingFace 因果语言模型校准、量化与 WikiText-2 PPL 评测示例脚本 |
| [`docs/format_spec.md`](docs/format_spec.md) | 完整的位级格式与数学规范 |

```bash
python3 reference/test_reference.py
```

### PyTorch 接入（`chiral-torch`）

支持从 GitHub 或本地直接安装（仅依赖 `torch>=2.0`，可选 `[eval]` 附加依赖 `transformers` / `datasets`）：

```bash
pip install git+https://github.com/HypoxanthineOvO/Chiral.git
# 或在本地仓库中可编辑安装：
pip install -e ".[eval]"
```

```python
import torch
from chiral_torch import collect_activation_importance, quantize_chiral_35, quantize_model

packed = quantize_chiral_35(weight)  # uint8，14 字节 / 32 权重（与参考实现逐位一致）
imp = collect_activation_importance(model, calib_batches, max_tokens=4096)
model = quantize_model(model, fmt="chiral_35", importance_map=imp, packed=True)
```

端到端 HuggingFace WikiText-2 困惑度评测见 [`examples/eval_hf_model.py`](examples/eval_hf_model.py)，完整 PyTorch 逐位一致性与功能测试运行 `python3 tests/test_chiral_torch.py`。

### 格式规格一览

| 格式 | 块大小 | 字节/块 | 标称位宽 | 码本与块布局 | GPU 解包方式 |
|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | 32 | 14 B | **3.50 bpw** | 1 B `E5M3` 尺度（`%4==0` 耦合重尾 `z0` 表）+ 4×2-bit 陪集选择 + 32×3-bit 索引 | 无分支 `2-PRMT + __dp4a` |
| **Chiral-4.5** (`MC45_4x1`) | 32 | 18 B | **4.50 bpw** | 1 B `E5M3` 尺度 + 8×1-bit 镜像选择 + 32×4-bit 索引（16 项镜像 Lloyd-Max 码表） | 无分支 `3-PRMT + __dp4a` |
| **Chiral-KV-3.5** | 32 | 14 B | **3.50 bpw** | 纯解析无数据拟合复用 `MC35_Z0` + 单 warp 2 候选在线编码器（`c <= 208`） | 零溢出 `fattn-vec` 与分块解包 MMA FA |

---

## 消费级单卡推理工具包（`llama.cpp-chiral`）

为了在真实本地部署场景下验证 Chiral 的实际效果，我们单独维护了配套的消费级单卡推理仓库 —— **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)**（基于 `llama.cpp` `b13710`）。

它定位为我们面向 **24 GB / 32 GB 个人消费级显卡** 的端到端推理工具包，通过数学结构化低比特格式和底层 CUDA 系统优化持续压榨单卡性能：

- **生产级 CPU AVX2 与 CUDA 内核：** 逐位一致的 AVX2 量化器、无分支 `2-PRMT`（`Chiral-3.5`）与 `3-PRMT`（`Chiral-4.5`）CUDA MMVQ/MMQ/融合 SwiGLU 内核，以及跨 `Ampere+` 架构的 `(cc, nsm)` 设备策略表（RTX 4090 / 5090 实测标定，其余卡走保守默认）。
- **24 GB 单卡满血 1M 上下文 + 原生 MTP：** 在 MMA FlashAttention 中边读边解 `q4_0 / q8_0 / chiral_35` KV 分块，消掉 1M 下约 `2 GiB` 的整层 F16 临时副本；搭配无数据拟合 `Chiral-KV-3.5` 与零溢出向量注意力（`255 寄存器 + 24 B 栈溢出 → 96 寄存器 / 0 溢出`）。
- **超长上下文稀疏索引加速：** 融合量化 `GET_ROWS + lightning_indexer`（消掉单步 `1.28–2.56 GiB` F32 中间读写）+ 显存常驻增量 QSA 索引表（1M 总占 `11–18 MiB`，图重分配 `0 / 0`，512K / 1M 解码提速 **`+24.4%` / `+15.0%`**）。
- **公平版与精炼版解耦：** 默认 `CHIRAL_35 / CHIRAL_45` 保持纯标准 imatrix 基线；可选的零推理开销离线二阶精炼（`--chiral-gram-only` + `--chiral-refine`）将代理 Hessian 误差砍掉 **26.93%**，字节数、显存与推理速度完全不变。
- **支持后续持续演进：** 独立引擎仓便于持续合入后续数学驱动的新格式（如 4.0-bit `Chiral v2`、新 KV 压缩与更多单卡优化），未来需要时也能在同一体系下扩展其他后端。

### 单卡部署推荐（`Qwen4-35B-A3B`）

| 显存档位 | 推荐权重 | KV 缓存 | 上下文与 MTP | 净峰值显存 | 实测生成速度 |
|---|---|---|---|---:|---|
| **24 GB**（RTX 4090 / 3090） | `Chiral-3.5`（`15.22 GiB`） | `chiral_35`（无数据拟合） | **完整 1M + MTP（`d=2`）** | **`22.30 GiB`** | `192.6 t/s` (2K) · `157.1 t/s` (32K) · `98.3 t/s` (512K) · `58.9 t/s` (1M) |
| **32 GB**（RTX 5090） | `Chiral-4.5 M`（`20.42 GiB`）/ `Chiral-4.5`（`19.07 GiB`） | `q8_0` 或 `chiral_35` | `256K–1M` + MTP | `23.88 GiB` (256K `q8_0`) / `19.30 GiB` (4K) | `202.6 t/s`（`Chiral-4.5 M`, 256K 均速）· `211.3 t/s`（`Chiral-4.5`, 4K） |

**现成预量化 GGUF 权重（Hugging Face）：**
- **MoE（24 GB / 32 GB 单卡）：** [`Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)（`Chiral-3.5` 公平版/精炼版 `15.22 GiB`、`Chiral-4.5 M` `20.42 GiB` 与多域 imatrix）
- **Dense（16 GB / 24 GB 单卡）：** [`Hypoxanthine/Qwen3.8-27B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen3.8-27B-Chiral-GGUF)（`Chiral-3.5` `12.10 GiB`、`Chiral-4.5` `14.65 GiB`、`Chiral-4.5 M` `15.61 GiB` 与多域 imatrix）

完整编译、量化与一键启动命令见配套仓库 **[`llama.cpp-chiral`](https://github.com/HypoxanthineOvO/llama.cpp-chiral)**。

---

## 实测结果

### 1. `Qwen4-35B-A3B` 内部 8 项代码与 Agent 评测集及 WikiText-2 PPL

全部档位在完全一致的推理与评测配置下实测（`-fa on -ngl 99 -ctk q8_0 -ctv q8_0`，CPU mmap 懒加载 `engram-Q8_0.gguf`，开启思考），使用我们内部的 8 项真实代码与工程评测集（**A–D**：4 项代码仓库与工程审查，**E**：Python 代码核查与只读边界遵守，**F–G**：2 项跨文件 C++ GPU 模拟器排障，**H**：12 MB 长篇设定检索与整理；每题满分 100）：

| 精度档位 | 体积 (GiB / BPW) | WT2 全量 (145c) | A | B | C | D | E | F | G | H | 总分 (/ 800) | 24 GB 单卡 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 (16.01) | — | **37.0** | 48.3 | 56.0 | **62.0** | 55.0 | **85.0** | 2.5 | 89.7 | **435.5** | ✗ |
| `Q8_0` | 35.60 (8.52) | — | 34.0 | 50.3 | 50.7 | 58.3 | 55.0 | **85.0** | 2.5 | **91.0** | **426.8** | ✗ |
| **`Chiral-4.5 M`** | **20.42 (4.88)** | **6.6718** | 33.0 | **60.0** | 47.0 | 55.7 | **60.0** | 7.5 | 2.5 | 89.0 | **354.7** | △ (`~128K`) |
| **`Chiral-3.5`（公平版）** | **15.22 (3.64)** | 6.7351 | 33.7 | 40.0 | 49.7 | 55.3 | **60.0** | 15.0 | 2.5 | 86.3 | **342.5** | ✓ (`1M+MTP`) |
| **`Chiral-3.5`（精炼版）** | **15.22 (3.64)** | **6.7184** | 31.3 | 43.7 | **57.3** | 54.3 | **60.0** | 0.0 | 2.5 | 90.7 | **339.8** | ✓ (`1M+MTP`) |
| `Q4_K_M` | 20.49 (4.90) | 6.6738\* | 33.7 | 51.7 | 46.7 | 49.3 | **60.0** | 15.0 | 2.5 | 78.3 | 337.2 | △ (`~128K`) |
| `IQ3_S`（公平版） | 14.98 (3.58) | 6.8997 | 34.3 | 29.0 | 41.7 | 56.3 | 55.0 | 0.0 | 2.5 | 83.3 | 302.2 | ✓ |

<sub>符号说明：`✓` 可流畅运行（`Chiral-3.5` 已实测满血 `1M+MTP`），`△` 仅适合短/中上下文，`✗` 超出 24 GB 显存。`Chiral-3.5`、`Chiral-4.5 M` 与 `IQ3_S（公平版）` 使用完全相同的 100 块多域 imatrix 与完全一致的非专家层保护（`Q4_K`/`Q6_K`/`Q8_0`），剥离了配方偏差；未做共享层保护的默认 `IQ3_S`（`14.75 GiB`）8 题总分为 `268.2 / 800`。\*在同一份 100 块多域 imatrix 下，`Q4_K_M` 的全量 WT2 PPL 为 `6.6738`（纯 Wiki 校准为 `6.6635`）；`Chiral-4.5 M`（`6.6718`）与纯专家 `Chiral-4.5`（`19.07 GiB`，`6.6723`）均优于同 imatrix 的 `Q4_K_M`。在 4 项代码审查（`A–D`）上，`Chiral-4.5 M`（`195.7`）超过 `Q8_0`（`193.3`）与 `Q4_K_M`（`181.3`），`Chiral-3.5（精炼版）`（`186.7`）同样反超 `Q4_K_M` 且省下 `5.27 GiB`。</sub>

### 2. 单卡 RTX 4090（24 GB）1M 上下文 + 原生 MTP（`d=2`）

| 上下文长度 | 大海捞针 | Prefill (tok/s) | Decode (tok/s) | MTP 接收率 | 图重分配 | 净峰值显存 |
|---|:---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

短上下文（2K）下，4090 搭配 `Chiral-KV-3.5` 在真实中文+Python 代码生成上达到 **`160.0 t/s`**（`no_mtp`）与 **`192.6 t/s`**（`MTP d=2`），与 `q8_0` KV 仅差 `2.2%–3.4%`，PPL 与 `q8_0`/`f16` 持平（`5.9413` vs `5.9426` / `5.9364`）。

### 3. 单卡 RTX 5090（32 GB）`Chiral-4.5` 对照

| 模型 | 体积 (GiB / BPW) | WT2 10c PPL | WT2 全量 (145c) PPL | Decode (tok/s) | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| **`Chiral-4.5 M`**（21 层 `Q6_K`, 100c imatrix） | **20.42 (4.88)** | 5.8484 | **6.6718** | **202.6**（256K 服务端） | **24,453 MiB**（256K） |
| **`Chiral-4.5`**（纯专家, 100c imatrix） | **19.07 (4.56)** | **5.8367** | **6.6723** | **211.3**（4K CLI） | **19,765 MiB**（4K CLI） |
| `Q4_K_M`（100c 同 imatrix / 20c Wiki） | 20.49 (4.90) | 5.8781 / 5.8421 | 6.6738 / 6.6635 | 218.5（4K CLI） | 21,093 MiB（4K CLI） |
| `experts-Q4_K`（同字节对照） | 19.07 (4.56) | 5.8455 | 6.6732 | 223.3（4K CLI） | 19,765 MiB（4K CLI） |
| `Chiral-3.5`（精炼版, 100c imatrix） | 15.22 (3.64) | 5.9144 | 6.7184 | 216.9（4K CLI） | 15,925 MiB（4K CLI） |
| `IQ3_S`（公平版, 430 保护, 100c imatrix） | 14.98 (3.58) | 6.0546 | 6.8997 | 193.1（256K 服务端） | 19,050 MiB（256K） |

---

## 演进路线

- **当前（`v1.0`）：** `Chiral-3.5` / `Chiral-4.5` 独立参考编解码器、完整 `llama.cpp-chiral` CPU/CUDA 推理引擎、无数据拟合 `Chiral-KV-3.5`、24 GB 4090 1M+MTP 与 32 GB 5090 实测验证、可选离线二阶精炼。
- **后续方向：** 1M+MTP 尾退回滚加速、KL 敏感度 `3.5 + 4.5` 混合精度，以及新一代数学结构化低比特格式（如 4.0-bit `Chiral v2`）与更多推理后端。

---

## 引用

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

## 许可证

采用 [MIT License](LICENSE)。
