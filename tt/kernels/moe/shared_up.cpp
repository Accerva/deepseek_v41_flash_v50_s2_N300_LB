// SPDX-License-Identifier: Apache-2.0
// 36 shared W1/W3 workers. Preserve skew and dense weight placement,
// and overlap reads in neighboring 8-K groups via independent NoC IDs.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr unsigned W = get_compile_time_arg_val(0);
    constexpr bool skew = get_compile_time_arg_val(1);
    static_assert(W == 576 && get_compile_time_arg_val(2) == 0);
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto w1 = TensorAccessor(b, get_arg_val<uint32_t>(1), W);
    const auto w3 = TensorAccessor(b, get_arg_val<uint32_t>(2), W);
    const unsigned worker = get_arg_val<uint32_t>(3), col = worker % 9;
    const unsigned acts = get_write_ptr(0), weights = get_write_ptr(1);
    for (unsigned g = 0; g < 5; g++) {
        const unsigned k = worker / 9 * 40 + (skew ? (g + col) % 5 : g) * 8;
        cb_reserve_back(0, g ? 16 : 8);
        cb_reserve_back(1, g ? 32 : 16);
        const auto ax = acts + (g % 3) * 8 * 2048, wt = weights + (g % 3) * 16 * W;
        noc_async_read_set_trid(1 + g % 3);
        for (unsigned j = 0; j < 8; j++) {
            unsigned t = (k + j) * 9 + col;
            noc_async_read(get_noc_addr(k + j, x), ax + j * 2048, 2048);
            noc_async_read(get_noc_addr(t, w1), wt + 2 * j * W, W);
            noc_async_read(get_noc_addr(t, w3), wt + (2 * j + 1) * W, W);
        }
        if (g) {
            noc_async_read_barrier_with_trid(1 + (g - 1) % 3);
            cb_push_back(0, 8);
            cb_push_back(1, 16);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(0, 8);
    cb_push_back(1, 16);
}
