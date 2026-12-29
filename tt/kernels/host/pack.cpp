// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <vector>
#include "impl/data_format/bfp_simd.hpp"

void calibrate(uint16_t*, int, int, float*);

namespace {
constexpr int hidden = 5120;
constexpr int intermediate = 2304;
constexpr int columns = 96;
constexpr int slots = 99;
constexpr int page_size = 576;
constexpr uint16_t levels[] = {0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0,
                               0, 0xbf00, 0xbf80, 0xbfc0, 0xc000, 0xc040, 0xc080, 0xc0c0};

// Each E8M0 scale covers 32 E2M1 nibbles, low nibble first.
void unpack(const uint8_t* src, uint8_t scale, uint16_t* out) {
    const auto pairs = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    const auto packed = _mm256_or_si256(_mm256_and_si256(pairs, _mm256_set1_epi16(15)),
                                        _mm256_slli_epi16(_mm256_srli_epi16(pairs, 4), 8));
    const auto table = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(levels)));
    const auto bits = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(packed), table);
    const auto bias = _mm512_set1_epi16((int(scale) - 127) * 128);
    _mm512_storeu_si512(
        out, _mm512_mask_add_epi16(bits, _mm512_cmpneq_epi16_mask(bits, _mm512_setzero_si512()), bits, bias));
}

uint16_t rescale(uint16_t value, float gain) {
    float x = std::bit_cast<float>(uint32_t(value) << 16);
    auto bits = std::bit_cast<uint32_t>(x * gain);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// TP8 stripes are independent. Work on one 96-column slice at a time to
// avoid constructing the 128-expert unquantized model on every host.
void expand(const uint8_t* const* weights, const uint16_t* shared, int stripe, uint16_t* out, const float* gain) {
    const int row_stride = gain ? intermediate : hidden;
    for (int k = 0; k < hidden; k += 32) {
        for (int n = 0; n < columns; n += 32) {
            alignas(64) uint16_t tile[32][32];
            for (int i = 0; i < 32; ++i) {
                const int ix = gain ? (k + i) * row_stride + stripe + n : (stripe + n + i) * row_stride + k;
                if (shared) {
                    std::copy_n(shared + ix, 32, tile[i]);
                } else {
                    unpack(weights[0] + ix / 2, weights[1][ix / 32], tile[i]);
                }
            }
            for (int j = 0; j < 32; ++j) {
                if (gain) {
                    auto* dest = out + (n + j) * hidden + k;
                    for (int i = 0; i < 32; ++i)
                        dest[i] = rescale(tile[i][j], gain[n + j]);
                } else {
                    auto* dest = out + (k + j) * columns + n;
                    for (int i = 0; i < 32; ++i)
                        dest[i] = tile[i][j];
                }
            }
        }
    }
}

void encode(const uint16_t* x, uint8_t* dest, int stride) {
    for (int t = 0; t < 480; ++t) {
        auto* p = dest + t * page_size;
        int tile_cols = stride / 32;
        int base = (t / tile_cols) * stride * 32 + (t % tile_cols) * 32;
        for (int r = 0; r < 64; ++r) {
            int row = r / 32 * 16 + r % 16;
            int col = r / 16 % 2 * 16;
            tt::tt_metal::bfp_simd::row_avx512<3, uint16_t>(x + base + row * stride + col, p + r, p + 64 + 8 * r);
        }
    }
}
} // namespace

extern "C" void pack_mtp(const uint8_t* const* routed, const uint16_t* const* shared, uint8_t* w13, uint8_t* w2) {
#pragma omp parallel
    {
        std::vector<uint16_t> scratch(hidden * columns);
#pragma omp for schedule(static)
        for (int id = 0; id < 8 * slots; ++id) {
            const int chip = id / slots;
            const int expert = id % slots / 3;
            const int stripe = (id % slots % 3 * 8 + chip) * columns;
            float gains[columns];
            std::fill_n(gains, columns, 1.0f);
            // Gate/up are calibrated separately. Their product corrects W2.
            for (int k = 0; k < 3; ++k) {
                float fit[2 * columns] = {};
                const bool down = k == 2;
                const auto* pointers = expert == 32 ? nullptr : routed + 6 * expert + 2 * k;
                expand(pointers, expert == 32 ? shared[k] : nullptr, stripe, scratch.data(), down ? gains : nullptr);
                calibrate(scratch.data(), scratch.size(), columns, down ? nullptr : fit);
                if (!down) {
                    for (int i = 0; i < columns; ++i) {
                        float ratio = fit[i] / std::max(fit[columns + i], 1.e-30f);
                        gains[i] *= std::clamp(ratio, .9f, 1.15f);
                    }
                }
                auto* dest = down ? w2 + id * 480 * page_size : w13 + (id * 960 + k * 480) * page_size;
                encode(scratch.data(), dest, down ? hidden : columns);
            }
        }
    }
}
