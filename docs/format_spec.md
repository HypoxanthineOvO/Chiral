# Chiral Wire Format Specification

This document specifies the exact bit-level wire layouts of **`Chiral-3.5`** (`MC35_Z0`, 14 bytes / 32 weights = 3.50 bpw) and **`Chiral-4.5`** (`MC45_4x1`, 18 bytes / 32 weights = 4.50 bpw), as well as the shared `E5M3` block scale encoding and data-free **`Chiral-KV-3.5`** cache format.

All blocks encode **32 elements** in little-endian byte order with fixed, frozen integer codebooks — zero per-tensor side tables and zero calibration-dependent codebook fitting.

---

## 1. Shared `E5M3` Block Scale (`uint8_t`)

Each 32-element block carries a single unsigned 8-bit positive floating-point scale `c = scale_e5m3`:

- `c == 0`: exact zero (`0.0f`; entire block decodes to `0.0f`).
- `1 <= c <= 7` (subnormal): `scale = c * 2^(-17)`.
- `8 <= c <= 247` (normal, `e = c >> 3`, `m = c & 7`): `scale = (8 + m) * 2^(e - 18)`.
- `248 <= c <= 255`: **reserved** (decodes to `0.0f` for safety; never emitted by conformant encoders).

Adjacent `E5M3` codes step smoothly by ~8.3%–12.5% across 30+ orders of magnitude while consuming only 1 byte per 32 weights (`0.25 bpw`).

---

## 2. `Chiral-3.5` (`MC35_Z0`, 14 Bytes / 32 Weights = 3.50 bpw)

```c
typedef struct {
    uint8_t scale_e5m3; // byte 0:  E5M3 scale (0..247); (scale_e5m3 % 4 == 0) selects z0 bank
    uint8_t sel;        // byte 1:  4 x 2-bit group coset selectors (group g in bits [2g+1 : 2g])
    uint8_t qs[12];     // bytes 2..13: 32 x 3-bit payload indices (96 bits, packed little-endian)
} chiral_block_35;      // total = 14 bytes = 112 bits = 3.50 bpw
```

### Mirrored-Coset Codebooks (`reg` & `z0`)

Only **two** 8-entry base rows are stored per bank; the other two cosets are their exact negated reversals (**chiral symmetry**: `h_mirror[i] = -h[7 - i]`):

| Bank | Condition | `h = 0` | `h = 1` | `h = 2 = -rev(h=1)` | `h = 3 = -rev(h=0)` |
|---|---|---|---|---|---|
| **`reg`** | `scale_e5m3 % 4 != 0` | `[-31, -17, -10, -4, 1, 6, 12, 19]` | `[-26, -15, -9, -3, 2, 7, 13, 22]` | `[-22, -13, -7, -2, 3, 9, 15, 26]` | `[-19, -12, -6, -1, 4, 10, 17, 31]` |
| **`z0`** (heavy-tail / exact zero) | `scale_e5m3 % 4 == 0` | `[-31, -18, -10, -3, 0, 6, 13, 23]` | `[-26, -10, -4, -1, 0, 2, 7, 16]` | `[-16, -7, -2, 0, 1, 4, 10, 26]` | `[-23, -13, -6, 0, 3, 10, 18, 31]` |

- The 32 elements are partitioned into **4 groups of 8 elements** (`g = 0..3`).
- Group `g` selects its coset `h = (sel >> (2 * g)) & 3`.
- Element `i = 0..31` reads a 3-bit code `q_i` from the 96-bit little-endian bitstream `qs[0..11]` (bits `[3*i + 2 : 3*i]`) and reconstructs:
  `w_i = scale(scale_e5m3) * table[bank][h][q_i]`.
- Because `bank` is coupled to `(scale_e5m3 % 4 == 0)`, heavy-tail / zero-centered blocks obtain an exact `0` level with **zero extra header bits**.

### Why It Unpacks Fast on GPUs

Every 8-entry int8 codebook row fits inside **two 32-bit GPU registers**, and mirrored symmetry folds `h ∈ {2, 3}` into bit-flipped index + negation. In CUDA (`ggml-cuda`), `Chiral-35` unpacks directly into int8 registers using **branchless `2-PRMT + __dp4a`** with zero shared-memory LUT lookups and zero warp divergence.

---

## 3. `Chiral-4.5` (`MC45_4x1`, 18 Bytes / 32 Weights = 4.50 bpw)

```c
typedef struct {
    uint8_t scale_e5m3; // byte 0:  E5M3 scale (0..247)
    uint8_t sel;        // byte 1:  8 x 1-bit mirror selectors (group g in bit g)
    uint8_t qs[16];     // bytes 2..17: 32 x 4-bit nibbles (low nibble = even lane, high nibble = odd lane)
} chiral_block_45;      // total = 18 bytes = 144 bits = 4.50 bpw
```

### Mirrored 16-Entry Lloyd-Max Codebook

A single frozen 16-entry asymmetric base table `h = 0` and its exact mirrored twin `h = 1 = -rev(h = 0)`:

- **`h = 0`**: `[-52, -37, -29, -22, -17, -12, -7, -3, 1, 5, 10, 14, 19, 25, 32, 43]`
- **`h = 1`**: `[-43, -32, -25, -19, -14, -10, -5, -1, 3, 7, 12, 17, 22, 29, 37, 52]`

- The 32 elements are partitioned into **8 groups of 4 elements** (`g = 0..7`), matching CUDA's 4-way `__dp4a` lane width.
- Group `g` selects `h = (sel >> g) & 1`.
- Element `i = 0..31` reads nibble `q_i = (i & 1) ? (qs[i >> 1] >> 4) : (qs[i >> 1] & 0x0F)` and reconstructs:
  `w_i = scale(scale_e5m3) * table[h][q_i]`.
- In CUDA, `Chiral-4.5` unpacks directly into int8 registers via **branchless `3-PRMT + __dp4a`**.

---

## 4. `Chiral-KV-3.5` (Data-Free Online KV & Indexer Cache)

`Chiral-KV-3.5` uses the exact same 14-byte `chiral_block_35` wire format for online K/V and sparse-indexer key compression, subject to two strict runtime invariants:

1. **100% Analytical, Data-Free:** Reuses the frozen `MC35_Z0` integer codebook with optional built-in data-free orthogonal FWHT rotation (`attn_rot`) — never fits KV codebooks on calibration data.
2. **FP16-Safe Online Scale Bound:** Caps online KV scale codes at `c <= 208` (maximum reconstructed magnitude `<= 63,488 < 65,504`) and evaluates 2 fast warp-level analytical candidates (`peak / 31` and `peak / 26`), preventing `half2` overflow in MMA FlashAttention while keeping online write latency minimal.

---

## 5. Reference Implementation

See [`reference/chiral_format.h`](../reference/chiral_format.h) (C11/C++17) and [`reference/chiral_ref.py`](../reference/chiral_ref.py) (Python), verified bit-for-bit against the production kernels in `llama.cpp-chiral`.
