// SPDX-License-Identifier: Apache-2.0
#include <bit>
#include <cstdint>
#include <immintrin.h>

// Choose the lower squared-error BFP4 exponent per 16-lane face. For W13
// accumulate the two terms of the column-wise least squares correction.
void calibrate(uint16_t* p, int count, int columns, float* fit) {
    for (int j = 0; j < count; j += 16) {
        const auto src = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
        const auto sign = _mm256_and_si256(src, _mm256_set1_epi16(-32768));
        const auto mag = _mm256_and_si256(src, _mm256_set1_epi16(32767));
        const auto v = _mm512_slli_epi32(_mm512_cvtepu16_epi32(mag), 16);
        const int e = _mm512_reduce_max_epi32(v) >> 23;
        if (e < 4)
            continue;
        const auto scale = _mm512_castsi512_ps(_mm512_set1_epi32((256 - e) << 23));
        const auto x = _mm512_mul_ps(_mm512_castsi512_ps(v), scale);
        const auto z = _mm512_add_ps(x, x);
        const auto limit = _mm512_set1_ps(7);
        const auto a = _mm512_sub_ps(x, _mm512_min_ps(limit, _mm512_roundscale_ps(x, 0)));
        const auto b = _mm512_sub_ps(z, _mm512_min_ps(limit, _mm512_roundscale_ps(z, 0)));
        const float u = _mm512_reduce_add_ps(_mm512_mul_ps(a, a));
        const float w = .25f * _mm512_reduce_add_ps(_mm512_mul_ps(b, b));
        if (fit) {
            const float unit = std::bit_cast<float>(uint32_t(e - 2) << 23);
            const auto q = _mm512_sub_ps(x, w < u ? _mm512_mul_ps(b, _mm512_set1_ps(.5f)) : a);
            const auto weight = _mm512_mul_ps(q, _mm512_set1_ps(unit * unit));
            auto* dots = fit + j % columns;
            auto* norms = dots + columns;
            _mm512_storeu_ps(dots, _mm512_fmadd_ps(x, weight, _mm512_loadu_ps(dots)));
            _mm512_storeu_ps(norms, _mm512_fmadd_ps(q, weight, _mm512_loadu_ps(norms)));
        }
        if (w < u) {
            const auto maxmag = _mm256_set1_epi16((e - 1) * 128 + 96);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + j),
                                _mm256_or_si256(sign, _mm256_min_epu16(mag, maxmag)));
        }
    }
}

extern "C" void clip_shared(uint16_t* p) {
#pragma omp parallel for schedule(static)
    for (int chip = 0; chip < 8; ++chip) {
        constexpr int per_chip = 288 * 5120;
        calibrate(p + chip * per_chip, per_chip, 0, nullptr);
    }
}
