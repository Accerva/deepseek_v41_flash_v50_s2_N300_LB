// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Two groups of 32 columns consume complementary halves of K. The first
// eight workers in each group deliver eight 16 KiB blocks to the other
// rectangle. Producer buffers and retired outputs never alias.
void kernel_main() {
    constexpr bool owner = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const unsigned col = get_arg_val<uint32_t>(2), pool = get_arg_val<uint32_t>(3);
    const unsigned part = get_arg_val<uint32_t>(4);
    if (col < 8) {
        const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
        const auto lo = get_arg_val<uint32_t>(13), hi = get_arg_val<uint32_t>(44);
        cb_reserve_back(5, 8);
        auto p = get_write_ptr(5);
        for (unsigned j = 0; j < 8; j++)
            noc_async_read(get_noc_addr((owner ? 0 : 64) + 8 * col + j, src), p + 2048 * j, 2048);
        noc_async_read_barrier();
        for (unsigned t = 0; t < 2; t++) {
            auto addr = pool + 16384 * col + 8192 * t;
            auto dst = noc_index == 0 ? get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, addr)
                                      : get_noc_multicast_addr(hi & 255, hi >> 8, lo & 255, lo >> 8, addr);
            noc_async_write_multicast(p + 8192 * t, dst, 8192, 32);
        }
        noc_async_write_barrier();
        for (unsigned j = 0; j < 32; j++) {
            unsigned xy = get_arg_val<uint32_t>(13 + j);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_arg_val<uint32_t>(5 + col)), 1);
        }
    }
    for (unsigned t = 0; t < 8; t++) {
        cb_reserve_back(0, 8);
        auto sem = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(5 + t);
        noc_semaphore_wait(sem, 1);
        noc_semaphore_set(sem, 0);
        cb_push_back(0, 8);
    }
    if constexpr (owner) {
        auto sem = (volatile tt_l1_ptr uint32_t *)part;
        noc_semaphore_wait(sem, 1);
        noc_semaphore_set(sem, 0);
        cb_reserve_back(2, 1);
        noc_async_read(get_noc_addr(pool + 131072), get_write_ptr(2), 4096);
        noc_async_read_barrier();
        cb_push_back(2, 1);
        cb_wait_front(16, 1);
        const auto result = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
        noc_async_write(get_read_ptr(16), get_noc_addr(col, result), 2048);
        noc_async_write_barrier();
    } else {
        cb_wait_front(16, 1);
        auto xy = get_arg_val<uint32_t>(13 + col);
        noc_async_write(get_read_ptr(16), get_noc_addr(xy & 255, xy >> 8, pool + 131072), 4096);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, part), 1);
    }
    cb_pop_front(16, 1);
    noc_async_atomic_barrier();
}
