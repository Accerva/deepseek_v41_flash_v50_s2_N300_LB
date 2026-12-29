// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t W = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
    const auto w1 = TensorAccessor(args, get_arg_val<uint32_t>(1), W);
    const auto w3 = TensorAccessor(args, get_arg_val<uint32_t>(2), W);
    const auto col = get_arg_val<uint32_t>(3);
    for (uint32_t k = 0; k < 160; k += 8) {
        cb_reserve_back(0, 8);
        cb_reserve_back(1, 16);
        auto a = get_write_ptr(0), b = get_write_ptr(1);
        for (uint32_t j = 0; j < 8; j++) {
            uint32_t tile = (k + j) * 9 + col;
            noc_async_read(get_noc_addr(k + j, x), a + j * 2048, 2048);
            noc_async_read(get_noc_addr(tile, w1), b + 2 * j * W, W);
            noc_async_read(get_noc_addr(tile, w3), b + (2 * j + 1) * W, W);
        }
        noc_async_read_barrier();
        cb_push_back(0, 8);
        cb_push_back(1, 16);
    }
}
