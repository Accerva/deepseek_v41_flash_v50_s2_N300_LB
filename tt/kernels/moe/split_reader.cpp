// SPDX-License-Identifier: Apache-2.0
// Preserve ten 8-tile groups and their original skew. The 24-tile CB holds
// one group in computation and two outstanding reads, on both NoCs.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr unsigned cb = get_compile_time_arg_val(0);
    constexpr unsigned K = get_compile_time_arg_val(1);
    constexpr bool skew = get_compile_time_arg_val(2);
    static_assert(K == 80 && get_compile_time_arg_val(3) == 0);
    constexpr auto a = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const unsigned worker = get_arg_val<uint32_t>(1), col = worker % 12;
    const unsigned ring = get_write_ptr(cb);
    unsigned k = skew ? (8 * col) % K : 0;
    for (unsigned group = 0; group < K / 8; group++) {
        cb_reserve_back(cb, group ? 16 : 8);
        unsigned tile = worker / 12 * K + k;
        unsigned dst = ring + 16384 * (group % 3);
        noc_async_read_set_trid(1 + group % 3);
        for (unsigned j = 0; j < 8; j++) {
            unsigned t = cb ? (tile + j) * 12 + col : tile + j;
            noc_async_read(get_noc_addr(t, src), dst + 2048 * j, 2048);
        }
        k += 8;
        if (k == K)
            k = 0;
        if (group) {
            noc_async_read_barrier_with_trid(1 + (group - 1) % 3);
            cb_push_back(cb, 8);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(cb, 8);
    if constexpr (cb == 0) {
        constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
        const auto dst = TensorAccessor(b, get_arg_val<uint32_t>(2), 4096);
        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), get_noc_addr(worker, dst), 4096);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
