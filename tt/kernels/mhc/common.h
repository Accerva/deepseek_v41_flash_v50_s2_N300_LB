// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Fill two BF16 col-broadcast tiles (hi, lo) from packed uint32_t ((bf16_hi << 16) | bf16_lo) words.
inline void fill_coef_pair_packed(uint32_t ptr_hi, uint32_t ptr_lo, const uint32_t *__restrict__ src, uint32_t stride,
                                  uint32_t col_off, uint32_t n_rows) {
    auto *__restrict__ thi = reinterpret_cast<uint16_t *>(ptr_hi);
    auto *__restrict__ tlo = reinterpret_cast<uint16_t *>(ptr_lo);
    const uint32_t *__restrict__ p = src + col_off;
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint32_t w = *p;
        p += stride;
        uint32_t off = ((r >> 4) << 9) | ((r & 15u) << 4);
        thi[off] = static_cast<uint16_t>(w >> 16);
        tlo[off] = static_cast<uint16_t>(w & 0xFFFFu);
    }
    asm volatile("" ::: "memory");
}

// Target broadcasts two compact 32 x 24 BF16 planes. Adjacent columns
// occupy the two halfwords of a word in each of the 12 column pairs.
inline void fill_mix_columns(uint32_t hi, uint32_t lo, const uint32_t *planes, uint32_t column) {
    auto *h = reinterpret_cast<uint16_t *>(hi);
    auto *l = reinterpret_cast<uint16_t *>(lo);
    const auto *v = reinterpret_cast<const uint16_t *>(planes) + (column / 2) * 64 + (column & 1);
#pragma GCC unroll 8
    for (unsigned r = 0; r < 16; ++r) {
        h[16 * r] = v[2 * r];
        l[16 * r] = v[768 + 2 * r];
        h[512 + 16 * r] = v[32 + 2 * r];
        l[512 + 16 * r] = v[800 + 2 * r];
    }
    asm volatile("" ::: "memory");
}
