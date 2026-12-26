<div align="center">

# Chiral

**基于最大信息熵镜像陪集构造的 3.5-bit / 4.5-bit 大模型低比特量化格式家族**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](docs/format_spec.md)
[![Inference Engine](https://img.shields.io/badge/消费级单卡推理引擎-llama.cpp--chiral-0D9488.svg)](#消费级单卡推理工具包llamacpp-chiral)
[![Paper](https://img.shields.io/badge/Paper-arXiv%20(即将挂出)-475569.svg)](#引用)

[English](README.md) · **简体中文** · [什么是 Chiral](#什么是-chiral) · [独立参考实现](#独立参考实现) · [消费级推理引擎](#消费级单卡推理工具包llamacpp-chiral) · [实测结果](#实测结果) · [引用](#引用)

</div>

---

## 什么是 Chiral？

现有的 4-bit 以下大模型量化长期受限于效率瓶颈：均匀整数和微缩放格式（如 `Q3_K`、`MXFP4`）一旦压到 4-bit 以下精度就会明显下滑；而不规则查表量化（如 `IQ3_S`）依赖大码表和复杂位解包，解码开销高且容易损失复杂任务表现。我们希望设计一套**编码效率最高、硬件解包最轻的量化方式**——**Chiral** 从信息论与解析优化出发，在**镜像陪集对称约束（`h_mirror = -rev(h)`）**下解析求解**信息熵最高、重构失真最小的离散数值集合**。不把码位浪费在冗余对称点上，也不依赖运行期大表查表，Chiral 把最大有效信息密度压进每权重 3.5-bit（**Chiral-3.5**）与 4.5-bit（**Chiral-4.5**）中，同时每行码本可直接常驻 32-bit GPU 寄存器，走完全无分支的 `PRMT + __dp4a` 解包计算；同一套解析码本还直接延伸到无校准数据的 **Chiral-KV-3.5** 缓存压缩。

在 **`Qwen4-35B-A3B`** 端到端实测中，**Chiral-3.5** 在我们内部的 5 项真实 Agent 评测集上拿到 **`185.0 / 500`**（公平版）和 **`180.7 / 500`**（精炼版，WT2 PPL `6.7184`），明显领先同体积 `IQ3_S`（`142.9 / 500`，高出 **+42.1 分**），整体能力接近常规 4-bit `Q4_K_M`（`213.7 / 500`）的同时省下 **`5.27 GiB`** 显存；**Chiral-4.5**（`19.07 GiB`）在 WikiText-2 全量 PPL 上优于同字节 `experts-Q4_K`（`6.6723` vs `6.6732`），实际表现与 `Q4_K_M` 相当且再省 **`1.42 GiB`**。

这套位宽设计刚好对上了当下最强开源轻量模型与个人消费级显卡的显存边界。以目前最强的开源小 MoE 模型之一 `Qwen4-35B-A3B` 为例：**Chiral-3.5（`15.22 GiB`）正好能把它完整塞进单张 24 GB 消费级显卡（RTX 4090 / 3090）**，并且留出充足空间跑通 **完整 1M（`1,048,576`）上下文 + 原生 MTP（净峰值 `22.30 GiB`，零 OOM，4 档大海捞针全命中）**；**Chiral-4.5（`19.07 GiB`）则面向 32 GB 单卡（RTX 5090）**，以更高精度稳定跑出 `211+ tok/s` 的生成速度。

<p align="center">
  <img src="assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B 真实任务能力、1M+MTP 吞吐与 RTX 4090 显存账本" width="100%">
</p>

### 本仓库包含什么

本主仓库（`Chiral`）聚焦 **Chiral 格式规范与轻量独立的参考实现**：

- **格式规范（[docs/format_spec.md](docs/format_spec.md)）：** `Chiral-3.5`（14 B / 32 权重）、`Chiral-4.5`（18 B / 32 权重）、`E5M3` 尺度编码、镜像陪集码表与 `Chiral-KV-3.5` 的位级定义。
- **独立参考编解码器（[reference/](reference/)）：** 无外部依赖的 C11/C++17（`chiral_format.h`）与 Python（`chiral_ref.py`）参考量化/反量化代码及自测脚本（`test_reference.py`），与生产推理内核逐位一致，方便几分钟内读透全部算法细节或移植到其他框架。
- **消费级单卡推理工具包（`llama.cpp-chiral`）：** 放在独立配套仓库维护（见下文），保持主仓目录清爽。

> 论文中的 28 nm RTL 与 EDA 硬件工程独立维护，不包含在本纯软件开源仓库中。

---

## 独立参考实现

如果你想快速核对位级格式、在自己的权重张量上测试量化误差，或将其移植到 PyTorch / Triton / vLLM，直接查看 [`reference/`](reference/)：

| 文件 | 说明 |
|---|---|
| [`reference/chiral_format.h`](reference/chiral_format.h) | 无依赖 C11/C++17 单头文件：定义 `chiral_block_35`（`14 B`）、`chiral_block_45`（`18 B`）、`E5M3` 解码、镜像码表及标量量化/反量化 |
| [`reference/chiral_ref.py`](reference/chiral_ref.py) | 纯 Python 参考实现，完整支持 `Chiral-3.5` 与 `Chiral-4.5` 的打包、解包、带权量化与反量化 |
| [`reference/test_reference.py`](reference/test_reference.py) | 独立自测脚本（校验字节大小、镜像对称性、保留尺度、极端边界，以及 Python 与 C 逐位一致） |
| [`docs/format_spec.md`](docs/format_spec.md) | 完整的位级格式与数学规范 |

```bash
python3 reference/test_reference.py
```

### 格式规格一览

| 格式 | 块大小 | 字节/块 | 标称位宽 | 码本与块布局 | GPU 解包方式 |
|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | 32 | 14 B | **3.50 bpw** | 1 B `E5M3` 尺度（`%4==0` 耦合重尾 `z0` 表）+ 4×2-bit 陪集选择 + 32×3-bit 索引 | 无分支 `2-PRMT + __dp4a` |
| **Chiral-4.5** (`MC45_4x1`) | 32 | 18 B | **4.50 bpw** | 1 B `E5M3` 尺度 + 8×1-bit 镜像选择 + 32×4-bit 索引（16 项镜像 Lloyd-Max 码表） | 无分支 `3-PRMT + __dp4a` |
| **Chiral-KV-3.5** | 32 | 14 B | **3.50 bpw** | 纯解析无数据拟合复用 `MC35_Z0` + 单 warp 2 候选在线编码器（`c <= 208`） | 零溢出 `fattn-vec` 与分块解包 MMA FA |

---

## 消费级单卡推理工具包（`llama.cpp-chiral`）

为了在真实本地部署场景下验证 Chiral 的实际效果，我们单独维护了配套的消费级单卡推理仓库 —— **`llama.cpp-chiral`**（基于 `llama.cpp` `b13710`）。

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
| **32 GB**（RTX 5090） | `Chiral-4.5`（`19.07 GiB`） | `q8_0` 或 `chiral_35` | `128K–1M` + MTP | `19.30 GiB` (4K) / `20.83 GiB` (128K `q8_0`) | `211.3 t/s`（`no_mtp`, 4K）· `195.9 t/s`（128K 均速） |

完整编译、量化与一键启动命令见配套仓库 **`llama.cpp-chiral`**。

---

## 实测结果

### 1. `Qwen4-35B-A3B` 内部 5 项真实 Agent 评测集与 WikiText-2 PPL

全部档位在完全一致的推理与评测配置下实测（`-c 131072 -fa on -ngl 99 -ctk q8_0 -ctv q8_0`，CPU mmap 懒加载 `engram-Q8_0.gguf`，开启思考），使用我们内部的 5 项多步工程评测集（**A/B**：代码仓库审查，**C**：跨文件 C++ GPU 模拟器排障，**D**：12 MB 长篇设定检索，**E**：WebGL 前端工程；每题满分 100）：

| 精度档位 | 体积 (GiB / BPW) | WT2 全量 (145c) | Task A | Task B | Task C | Task D | Task E | 总分 (/ 500) | 24 GB 单卡 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 (16.01) | — | **37.0** | 48.3 | **85.0** | 89.7 | 60.0 | **320.0** | ✗ |
| `Q8_0` | 35.60 (8.52) | — | 34.0 | 50.3 | **85.0** | **91.0** | **75.0** | **335.3** | ✗ |
| `Q4_K_M` | 20.49 (4.90) | 6.6635 | 33.7 | **51.7** | 15.0 | 78.3 | 35.0 | 213.7 | △ (`~128K`) |
| **`Chiral-4.5`（公平版）** | **19.07 (4.56)** | **6.6723** | —\* | 48.3 | 0.0 | 88.3 | 30.0 | 166.7\* | △ (`~128K`) |
| **`Chiral-3.5`（公平版）** | **15.22 (3.64)** | 6.7351 | 33.7 | 40.0 | 15.0 | 86.3 | 10.0 | **185.0** | ✓ (`1M+MTP`) |
| **`Chiral-3.5`（精炼版）** | **15.22 (3.64)** | **6.7184** | 31.3 | 43.7 | 0.0 | **90.7** | 15.0 | 180.7 | ✓ (`1M+MTP`) |
| `IQ3_S` | 14.75 (3.53) | 6.8778 | 24.3 | 41.3 | 0.0 | 77.3 | 0.0 | 142.9 | ✓ |

<sub>符号说明：`✓` 可流畅运行（`Chiral-3.5` 已实测满血 `1M+MTP`），`△` 仅适合短/中上下文，`✗` 超出 24 GB 显存。Task E 由人工盲评实际可交互 WebGL 前端产物得出。\*`Chiral-4.5` 在 Task A 结尾触发单步长度截断（`166.7` 为其余 4 题得分之和）。WikiText-2 上 `Chiral-4.5`（`19.07 GiB`）在 10-chunk（`5.8367` vs `5.8455`）与全量 145-chunk（`6.6723` vs `6.6732`）上均优于同字节 `experts-Q4_K`。</sub>

### 2. 单卡 RTX 4090（24 GB）1M 上下文 + 原生 MTP（`d=2`）

| 上下文长度 | 大海捞针 | Prefill (tok/s) | Decode (tok/s) | MTP 接收率 | 图重分配 | 净峰值显存 |
|---|:---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

短上下文（2K）下，4090 搭配 `Chiral-KV-3.5` 在真实中文+Python 代码生成上达到 **`160.0 t/s`**（`no_mtp`）与 **`192.6 t/s`**（`MTP d=2`），与 `q8_0` KV 仅差 `2.2%–3.4%`，PPL 与 `q8_0`/`f16` 持平（`5.9413` vs `5.9426` / `5.9364`）。

### 3. 单卡 RTX 5090（32 GB）`Chiral-4.5` 对照

| 模型 | 体积 (GiB / BPW) | WT2 10c PPL | WT2 全量 (145c) PPL | Prefill (tok/s) | Decode (tok/s) | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| **`Chiral-4.5`（公平版）** | **19.07 (4.56)** | **5.8367** | **6.6723** | 3,177.7 | **211.3** | **19,765 MiB**（比 `Q4_K_M` 省 `1,328`） |
| `experts-Q4_K`（同字节对照） | 19.07 (4.56) | 5.8455 | 6.6732 | 3,567.9 | 223.3 | 19,765 MiB |
| `Q4_K_M` | 20.49 (4.90) | 5.8421 | 6.6635 | 3,734.5 | 218.5 | 21,093 MiB |
| `Chiral-3.5`（精炼版） | 15.22 (3.64) | 5.9144 | 6.7184 | 3,428.7 | 216.9 | 15,925 MiB |

---

## 演进路线

- **当前（`v0.1`）：** `Chiral-3.5` / `Chiral-4.5` 独立参考编解码器、完整 `llama.cpp-chiral` CPU/CUDA 推理引擎、无数据拟合 `Chiral-KV-3.5`、24 GB 4090 1M+MTP 与 32 GB 5090 实测验证、可选离线二阶精炼。
- **后续方向：** 1M+MTP 尾退回滚加速、KL 敏感度 `3.5 + 4.5` 混合精度，以及新一代数学结构化低比特格式（如 4.0-bit `Chiral v2`）与更多推理后端。

---

## 引用

```bibtex
@article{he2026chiral,
  title   = {Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference},
  author  = {He, Yunxiang and Chen, Quanyu and Lou, Xin},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
  note    = {Equal contribution: Yunxiang He and Quanyu Chen; corresponding author: Xin Lou (ShanghaiTech University)}
}
```

## 许可证

采用 [MIT License](LICENSE)。
