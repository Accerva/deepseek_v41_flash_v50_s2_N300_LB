// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t W = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
    const auto w = TensorAccessor(args, get_arg_val<uint32_t>(1), W);
    uint32_t col = get_arg_val<uint32_t>(2) * 4;
    for (uint32_t k = 0; k < 9; k++) {
        cb_reserve_back(0, 1);
        cb_reserve_back(1, 4);
        noc_async_read(get_noc_addr(k, x), get_write_ptr(0), 2048);
        for (uint32_t j = 0; j < 4; j++)
            noc_async_read(get_noc_addr(k * 160 + col + j, w),
                           get_write_ptr(1) + j * W, W);
        noc_async_read_barrier();
        cb_push_back(0, 1);
        cb_push_back(1, 4);
    }
}
