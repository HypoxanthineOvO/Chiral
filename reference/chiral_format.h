/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#ifndef CHIRAL_FORMAT_H
#define CHIRAL_FORMAT_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { CHIRAL_WEIGHTS = 32 };
typedef struct { uint8_t scale_e5m3, sel, qs[12]; } chiral_block_35;
typedef struct { uint8_t scale_e5m3, sel, qs[16]; } chiral_block_45;

#ifdef __cplusplus
#define CHIRAL_ASSERT static_assert
#else
#define CHIRAL_ASSERT _Static_assert
#endif
CHIRAL_ASSERT(sizeof(chiral_block_35) == 14, "Chiral-3.5 wire size");
CHIRAL_ASSERT(sizeof(chiral_block_45) == 18, "Chiral-4.5 wire size");
CHIRAL_ASSERT(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
              FLT_MAX_EXP == 128 && DBL_MANT_DIG == 53, "IEEE binary32/binary64 required");
#undef CHIRAL_ASSERT

// Unsigned E5M3 with exponent bias 15, subnormal codes 1..7 and reserved 248..255.
static inline int chiral_scale_mantissa(int c) { return c < 8 ? c : 8 + (c & 7); }
static inline int chiral_scale_power(int c) { return c < 8 ? -17 : (c >> 3) - 18; }

static inline float chiral_e5m3_to_float(uint8_t code) {
    return code >= 248 ? 0.0f : ldexpf((float)chiral_scale_mantissa(code), chiral_scale_power(code));
}

static inline int chiral_level(int width, int code, int h, int k) {
    static const int8_t mc35_z0[2][2][8] = {
        {{-31, -17, -10, -4, 1, 6, 12, 19}, {-26, -15, -9, -3, 2, 7, 13, 22}}, // reg
        {{-31, -18, -10, -3, 0, 6, 13, 23}, {-26, -10, -4, -1, 0, 2, 7, 16}}, // z0
    };
    static const int8_t mc45_4x1[16] = {
        -52, -37, -29, -22, -17, -12, -7, -3, 1, 5, 10, 14, 19, 25, 32, 43,
    };
    if (width == 4) {
        return h ? -mc45_4x1[15 - k] : mc45_4x1[k];
    }
    const int8_t (*family)[8] = mc35_z0[code % 4 == 0];
    return h < 2 ? family[h][k] : -family[3 - h][7 - k];
}

// The first two bytes hold scale and selectors. Selectors and indices run
// from the least significant bits upwards. Each group occupies whole bytes.
static inline void chiral_decode(int width, int code, uint8_t sel, const uint8_t *qs, float *out) {
    const float scale = chiral_e5m3_to_float((uint8_t)code);
    const int group = width == 3 ? 8 : 4;
    const int selector_bits = width == 3 ? 2 : 1;
    for (int g = 0; g < CHIRAL_WEIGHTS / group; ++g) {
        const int h = (sel >> (selector_bits * g)) & ((1 << selector_bits) - 1);
        uint32_t bits = 0;
        for (int b = 0; b < group * width / 8; ++b) {
            bits |= (uint32_t)*qs++ << (8 * b);
        }
        for (int j = 0; j < group; ++j) {
            const int k = (bits >> (j * width)) & ((1 << width) - 1);
            *out++ = scale == 0.0f ? 0.0f : scale * chiral_level(width, code, h, k);
        }
    }
}

static inline void chiral_dequantize_block_35(const chiral_block_35 *b, float out[CHIRAL_WEIGHTS]) {
    chiral_decode(3, b->scale_e5m3, b->sel, b->qs, out);
}

static inline void chiral_dequantize_block_45(const chiral_block_45 *b, float out[CHIRAL_WEIGHTS]) {
    chiral_decode(4, b->scale_e5m3, b->sel, b->qs, out);
}

static inline int chiral_f32_parts(uint32_t bits, int *power) {
    const int exponent = (bits >> 23) & 255;
    const int fraction = (int)(bits & 0x7fffffu);
    *power = exponent ? exponent - 150 : -149;
    const int mantissa = fraction + (exponent ? 0x800000 : 0);
    return bits >> 31 ? -mantissa : mantissa;
}

// Exact signed sums of dyadic terms, in base 2^32 starting at 2^-320.
// Delay carries until comparison to keep addition independent of term order.
typedef struct { int64_t bin[20]; } chiral_score;

static inline void chiral_score_add(chiral_score *s, int64_t term, int power) {
    const int bin = (power + 320) / 32, shift = (power + 320) % 32;
    const int sign = term < 0 ? -1 : 1;
    const uint64_t mag = (uint64_t)(sign * term), low = mag << shift;
    s->bin[bin]     += sign * (int64_t)(uint32_t)low;
    s->bin[bin + 1] += sign * (int64_t)(low >> 32);
    s->bin[bin + 2] += sign * (int64_t)((mag >> 32) >> (32 - shift));
}

static inline int chiral_score_less(const chiral_score *a, const chiral_score *b) {
    const int64_t radix = INT64_C(1) << 32;
    int64_t carry = 0;
    for (int i = 0; i < 20; ++i) {
        const int64_t diff = carry + a->bin[i] - b->bin[i];
        carry = diff / radix - (diff % radix < 0);
    }
    return carry < 0;
}

// Internal scalar search. weights, when present, are effective score weights.
static inline void chiral_search(int width, const float *x, const float *weights, uint8_t *out) {
    int xm[32], xp[32], wm[32], wp[32];
    uint32_t peak_bits = 0;
    const int group = width == 3 ? 8 : 4, selectors = width == 3 ? 4 : 2;
    const int size = 2 + width * 4, levels = 1 << width;
    const int selector_bits = width == 3 ? 2 : 1;
    for (int j = 0; j < 32; ++j) {
        uint32_t xb, wb = 0x3f800000u;
        memcpy(&xb, x + j, sizeof(xb));
        if (weights) memcpy(&wb, weights + j, sizeof(wb));
        xm[j] = chiral_f32_parts(xb, &xp[j]);
        wm[j] = chiral_f32_parts(wb, &wp[j]);
        const uint32_t mag = xb & 0x7fffffffu;
        if (mag > peak_bits) peak_bits = mag;
    }
    // Inspect float bits so subnormal inputs survive denormals-are-zero mode.
    if (peak_bits == 0 || peak_bits >= 0x7f800000u) {
        memset(out, 0, size);
        return;
    }
    float peak;
    memcpy(&peak, &peak_bits, sizeof(peak));
    int lo = 0, hi = 247;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const float edge = (width == 3 ? 15.5f : 26.0f) *
                           (chiral_e5m3_to_float(mid) + chiral_e5m3_to_float(mid + 1));
        if (peak > edge || (peak == edge && (mid & 1))) lo = mid + 1;
        else hi = mid;
    }
    const int center = lo > 0 ? lo : 1;
    const int first = center > 12 ? center - 12 : 1;
    const int last = center < 243 ? center + 4 : 247;
    chiral_score best = {{0}};
    for (int code = first; code <= last; ++code) {
        const int sm = chiral_scale_mantissa(code), sp = chiral_scale_power(code);
        const float half_scale = 0.5f * chiral_e5m3_to_float(code);
        float edge[4][15];
        for (int h = 0; h < selectors; ++h) {
            for (int k = 0; k < levels - 1; ++k) {
                edge[h][k] = half_scale * (chiral_level(width, code, h, k) +
                                           chiral_level(width, code, h, k + 1));
            }
        }
        uint8_t block[18] = {(uint8_t)code};
        chiral_score total = {{0}};
        for (int g = 0; g < 32 / group; ++g) {
            chiral_score group_best = {{0}};
            int selector = 0;
            uint32_t indices = 0;
            for (int h = 0; h < selectors; ++h) {
                chiral_score score = {{0}};
                uint32_t bits = 0;
                for (int j = 0; j < group; ++j) {
                    const int p = g * group + j;
                    int a = 0, b = levels - 1;
                    while (a < b) {
                        const int mid = (a + b) / 2;
                        if (x[p] > edge[h][mid]) a = mid + 1;
                        else b = mid;
                    }
                    bits |= (uint32_t)a << (width * j);
                    const int y = sm * chiral_level(width, code, h, a);
                    // Drop the constant w*x*x from weighted squared error.
                    chiral_score_add(&score, (int64_t)wm[p] * y * y, wp[p] + 2 * sp);
                    chiral_score_add(&score, -(int64_t)wm[p] * xm[p] * y, wp[p] + xp[p] + sp + 1);
                }
                // Equal scores keep the first selector (and below, the first scale).
                if (h == 0 || chiral_score_less(&score, &group_best)) {
                    group_best = score;
                    selector = h;
                    indices = bits;
                }
            }
            for (int i = 0; i < 20; ++i) total.bin[i] += group_best.bin[i];
            const int bytes = group * width / 8;
            block[1] |= (uint8_t)(selector << (selector_bits * g));
            for (int b = 0; b < bytes; ++b) block[2 + g * bytes + b] = (uint8_t)(indices >> (8 * b));
        }
        if (code == first || chiral_score_less(&total, &best)) {
            best = total;
            memcpy(out, block, size);
        }
    }
}

// One-block imatrix preprocessing. Widen finite binary32 values from their
// bits to retain subnormals even when the host flushes float inputs to zero.
static inline const float *chiral_importance(const float *x, const float *imatrix, float *weights) {
    if (!imatrix) return NULL;
    double values[32], importance[32], sum_sq = 0.0, sum = 0.0;
    int positive = 0;
    for (int j = 0; j < 32; ++j) {
        uint32_t xb, wb;
        memcpy(&xb, x + j, sizeof(xb));
        memcpy(&wb, imatrix + j, sizeof(wb));
        if ((xb & 0x7fffffffu) >= 0x7f800000u ||
            (wb >= 0x7f800000u && wb != 0x80000000u)) return NULL;
        int xp, wp;
        const int xm = chiral_f32_parts(xb, &xp), wm = chiral_f32_parts(wb, &wp);
        values[j] = ldexp((double)xm, xp);
        importance[j] = ldexp((double)wm, wp);
        sum_sq += values[j] * values[j];
        sum += importance[j];
        positive += wm > 0;
    }
    if (positive == 0 || sum_sq == 0.0) return NULL;
    const double floor_w = 0.05 * (sum / positive), sigma2 = 2.0 * sum_sq / 32;
    double peak = 0.0;
    for (int j = 0; j < 32; ++j) {
        importance[j] = (importance[j] + floor_w) * sqrt(sigma2 + values[j] * values[j]);
        if (importance[j] > peak) peak = importance[j];
    }
    for (int j = 0; j < 32; ++j) weights[j] = (float)(importance[j] / peak);
    return weights;
}

// imatrix is NULL or 32 per-weight importance values for this block.
static inline void chiral_quantize_block_35(const float *x, chiral_block_35 *out, const float *imatrix) {
    float weights[32];
    chiral_search(3, x, chiral_importance(x, imatrix, weights), (uint8_t *)out);
}

static inline void chiral_quantize_block_45(const float *x, chiral_block_45 *out, const float *imatrix) {
    float weights[32];
    chiral_search(4, x, chiral_importance(x, imatrix, weights), (uint8_t *)out);
}
#endif
