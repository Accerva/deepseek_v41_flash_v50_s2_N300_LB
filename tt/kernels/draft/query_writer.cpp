// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One worker owns four columns within a head. Transpose the plain prefix
// straight to the eight live rows of the FlashAttention input tile.
// Each head's last two columns go once to the sixteen RoPE workers.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto target = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const unsigned core = get_arg_val<uint32_t>(1), head = core / 4, col = 4 * (core % 4);
    for (unsigned b = 0; b < 5; b++) {
        cb_reserve_back(0, 8);
        auto flag = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(2 + b);
        noc_semaphore_wait(flag, 1);
        noc_semaphore_set(flag, 0);
        cb_push_back(0, 8);
    }
    cb_wait_front(16, 4);
    const auto src = get_read_ptr(16);
    if (col == 12) {
        unsigned lo = get_arg_val<uint32_t>(9), hi = get_arg_val<uint32_t>(24);
        unsigned addr = get_arg_val<uint32_t>(7) + 4096 * head;
        auto dst = noc_index == 0 ? get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, addr)
                                  : get_noc_multicast_addr(hi & 255, hi >> 8, lo & 255, lo >> 8, addr);
        noc_async_write_multicast(src + 4096, dst, 4096, 16);
        noc_async_write_barrier();
        for (unsigned j = 0; j < 16; j++) {
            auto xy = get_arg_val<uint32_t>(9 + j);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_arg_val<uint32_t>(8)), 1);
        }
    }
    for (unsigned t = 0; t < (col == 12 ? 2u : 4u); t++) {
        for (unsigned q = 0; q < 20; q++) {
            auto from = src + t * 2048 + (q / 16) * 1024 + (q % 16) * 32;
            unsigned tile = (q / 5 * 2 + (q % 5) / 4) * 16 + col + t;
            unsigned offset = (q % 5 / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            auto to = get_noc_addr(tile, target) + offset + 32 * head;
            noc_async_write(from, to, 32);
            noc_async_write(from + 512, to + 512, 32);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    cb_pop_front(16, 4);
}
