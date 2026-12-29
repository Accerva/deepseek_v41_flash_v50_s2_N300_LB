// SPDX-License-Identifier: Apache-2.0
// Runs on ONLY 4 cores (seq = 0,1,2,3 -> 512 KB total DRAM, 8x less than 32 cores!):

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t RING = get_compile_time_arg_val(0);
    constexpr auto a_meta = TensorAccessorArgs<1>();
    constexpr auto a_win = TensorAccessorArgs<a_meta.next_compile_time_args_offset()>();

    const auto meta_acc = TensorAccessor(a_meta, get_arg_val<uint32_t>(0), 32);
    const auto win_acc = TensorAccessor(a_win, get_arg_val<uint32_t>(1), 1024);
    const uint32_t seq = get_arg_val<uint32_t>(2); // 0..3

    cb_reserve_back(2, 1);
    const uint32_t sc = get_write_ptr(2);
    const uint32_t zero_l1 = sc + 64u;
    // Root slot 0 of sequence `seq` is at q = seq!
    noc_async_read(get_noc_addr(seq, meta_acc), sc, 32);
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    const auto *__restrict__ meta = reinterpret_cast<const uint32_t *>(sc);
    const uint32_t hist_len = meta[0];
    const uint32_t n_tree = meta[1];
    const uint32_t base_pos = meta[7];

    if (hist_len + n_tree < 128u) {
        auto *zp = reinterpret_cast<uint32_t *>(zero_l1);
        for (uint32_t z = 0; z < 256u; ++z)
            zp[z] = 0u;
    }
    const uint64_t zero_noc = get_noc_addr(zero_l1);

    for (uint32_t b = 0; b < 4u; ++b) {
        cb_reserve_back(0, 16);
        const uint32_t dst = get_write_ptr(0);
        const uint32_t lo = b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t k = lo + j;
            uint64_t addr;
            if (k < hist_len) {
                addr = get_noc_addr(seq * RING + ((base_pos - hist_len + k) % RING), win_acc);
            } else if (k < hist_len + n_tree) {
                addr = get_noc_addr(seq * RING + ((base_pos + k - hist_len) % RING), win_acc);
            } else {
                addr = zero_noc;
            }
            noc_async_read(addr, dst + j * 1024u, 1024);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }

    cb_push_back(2, 1);
    cb_pop_front(2, 1);
}
