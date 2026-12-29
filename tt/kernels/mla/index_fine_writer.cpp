// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// The old writer stored row 0 from faces 0 and 1. Compare *packed* BF16
// words, including signed zero, before releasing the TRISC output tile.
static inline uint32_t score_order(uint32_t x) { return x ^ ((x & 0x8000u) ? 65535u : 32768u); }
void kernel_main() {
    constexpr unsigned B = get_compile_time_arg_val(0), G = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), B * G * 2);
    unsigned c = get_arg_val<uint32_t>(1), off = (c % G) * B * 2;
    cb_reserve_back(2, 1);
    auto p = get_write_ptr(2) + (off & 31);
    auto out = (volatile tt_l1_ptr uint16_t *)p;
    for (unsigned b = 0; b < B; ++b) {
        cb_wait_front(16, 1);
        auto s = (const volatile tt_l1_ptr uint16_t *)get_read_ptr(16);
        unsigned lo = 0, hi = 0;
#pragma GCC unroll 8
        for (unsigned j = 0; j < 16; ++j) {
            unsigned l = score_order(s[j]), h = score_order(s[256 + j]);
            lo = l > lo ? l : lo;
            hi = h > hi ? h : hi;
        }
        unsigned k = lo > hi ? lo : hi;
        out[b] = k ^ ((k & 32768) ? 32768 : 65535);
        cb_pop_front(16, 1);
    }
    noc_async_write(p, get_noc_addr(c / G, dst) + off, B * 2);
    noc_async_write_barrier();
}
