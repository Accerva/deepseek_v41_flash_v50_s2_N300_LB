// SPDX-License-Identifier: Apache-2.0
// One BRISC per logical row. The three ties and the BF16 RNE conversion

#include "api/dataflow/dataflow_api.h"
static inline uint32_t score_order(uint32_t x) { return x & 0x80000000u ? ~x : x | 0x80000000u; }
static inline float score_value(uint32_t x) {
    float v;
    __builtin_memcpy(&v, &x, 4);
    return v;
}
static inline uint16_t round_bf16(float f) {
    uint32_t w;
    __builtin_memcpy(&w, &f, 4);
    return (w + 0x7fffu + ((w >> 16) & 1u)) >> 16;
}
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto sc = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096);
    const auto key = TensorAccessor(a, get_arg_val<uint32_t>(1), 4096);
    const auto ctl = TensorAccessor(a, get_arg_val<uint32_t>(2), 128);
    const auto hdr = TensorAccessor(a, get_arg_val<uint32_t>(3), 1024);
    const unsigned row = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    const unsigned p = get_write_ptr(0);
    if (row < 20) {
        const unsigned off = (row / 16) * 2048 + (row % 16) * 64;
        noc_async_read(get_noc_addr(0, ctl), p + 1024, 32);
        for (unsigned j = 0; j < 4; ++j) {
            auto s = get_noc_addr(j, sc) + off;
            auto k = get_noc_addr(j, key) + off;
            for (unsigned f = 0; f < 2; ++f) {
                noc_async_read(s + 1024 * f, p + j * 128 + f * 64, 64);
                noc_async_read(k + 1024 * f, p + 512 + j * 128 + f * 64, 64);
            }
        }
        noc_async_read_barrier();
    }
    auto scores = (volatile tt_l1_ptr uint32_t *)p;
    auto keys = (volatile tt_l1_ptr uint32_t *)(p + 512);
    auto ids = (volatile tt_l1_ptr int32_t *)(p + 1024);
    auto out = (volatile tt_l1_ptr uint16_t *)(p + 1056);
    for (unsigned j = 0; j < 16; ++j)
        out[j] = 0;
    if (row >= 20 || ids[row / 5] < 0) {
        out[0] = 0xffff;
        out[1] = 0xffff;
        out[2] = 0xffff;
    } else {
        unsigned a0 = 0, a1 = 0, a2 = 0, v0 = 0, v1 = 0, v2 = 0;
        for (unsigned j = 0; j < 128; ++j) {
            unsigned v = score_order(keys[j]);
            if (v > v2) {
                if (v > v0) {
                    v2 = v1;
                    a2 = a1;
                    v1 = v0;
                    a1 = a0;
                    v0 = v;
                    a0 = j;
                } else if (v > v1) {
                    v2 = v1;
                    a2 = a1;
                    v1 = v;
                    a1 = j;
                } else {
                    v2 = v;
                    a2 = j;
                }
            }
        }
        float x = score_value(scores[a0]), y = score_value(scores[a1]), z = score_value(scores[a2]);
        float sum = x + y + z;
        float inv = sum > 0.f ? 1.5f / sum : 0.f;
        out[0] = a0;
        out[1] = a1;
        out[2] = a2;
        out[3] = round_bf16(x * inv);
        out[4] = round_bf16(y * inv);
        out[5] = round_bf16(z * inv);
    }
    noc_async_write(p + 1056, get_noc_addr(0, hdr) + row * 32, 32);
    noc_async_write_barrier();
}
