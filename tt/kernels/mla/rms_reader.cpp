// SPDX-License-Identifier: Apache-2.0
// Weight broadcast and the ones-column read overlap the K-split projection.
// The only reads of the raw all-gather result are from the eight receiver L1s.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr unsigned M = get_compile_time_arg_val(0);
    constexpr unsigned G = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto ones = TensorAccessor(b, get_arg_val<uint32_t>(1), 1088);
    const unsigned j = get_arg_val<uint32_t>(2);
    const unsigned pool = get_arg_val<uint32_t>(3);
    cb_reserve_back(6, 1);
    cb_reserve_back(1, M);
    noc_async_read(get_noc_addr(0, ones), get_write_ptr(6), 1088);
    for (unsigned t = 0; t < M; ++t)
        noc_async_read(get_noc_addr(j * M + t, w), get_write_ptr(1) + t * 2048, 2048);
    noc_async_read_barrier();
    cb_push_back(6, 1);
    for (unsigned t = 0; t < M; ++t) {
        auto row = (uint32_t *)(get_write_ptr(1) + 2048 * t);
        for (unsigned f = 0; f < 2; f++) {
            auto p = row + 128 * f;
            for (unsigned r = 1; r < 16; r++) {
#pragma GCC unroll 8
                for (unsigned c = 0; c < 8; c++)
                    p[r * 8 + c] = p[c];
            }
            for (unsigned r = 0; r < 16; r++) {
#pragma GCC unroll 8
                for (unsigned c = 0; c < 8; c++)
                    p[256 + r * 8 + c] = p[c];
            }
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(1, M);
    auto ready = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(4);
    unsigned n = get_arg_val<uint32_t>(5);
    noc_semaphore_wait(ready, n);
    noc_semaphore_set(ready, 0);
    cb_reserve_back(0, M);
    for (unsigned l = 0; l < n; l++) {
        auto xy = get_arg_val<uint32_t>(7 + 4 * l);
        auto src = get_arg_val<uint32_t>(8 + 4 * l);
        auto dst = get_arg_val<uint32_t>(9 + 4 * l);
        auto bytes = get_arg_val<uint32_t>(10 + 4 * l);
        noc_async_read(get_noc_addr(xy & 255, xy >> 8, pool + src), get_write_ptr(0) + dst, bytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, M);
    if (j == 0) {
        auto sp = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(6);
        noc_semaphore_wait(sp, G);
        noc_semaphore_set(sp, 0);
        for (unsigned k = 0; k < G; k += 4) {
            cb_reserve_back(2, 4);
            for (unsigned t = 0; t < 4; t++)
                noc_async_read(get_noc_addr(pool + 16384 + (k + t) * 4096), get_write_ptr(2) + t * 4096, 4096);
            noc_async_read_barrier();
            cb_push_back(2, 4);
        }
    }
}
