// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<4>();
    constexpr uint32_t rows = get_compile_time_arg_val(a.next_compile_time_args_offset());
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    uint32_t col = get_arg_val<uint32_t>(2);
    for (uint32_t begin = 0; begin < K; begin += 8) {
        cb_reserve_back(0, 8);
        for (uint32_t j = 0; j < 8; j++)
            noc_async_read(get_noc_addr(begin + j, x), get_write_ptr(0) + j * 2048, rows * 64);
        noc_async_read_barrier();
        cb_push_back(0, 8);
    }
    cb_wait_front(16, width);
    for (uint32_t j = 0; j < width; j++)
        noc_async_write(get_read_ptr(16) + j * 2048, get_noc_addr(col + j, y), rows * 64);
    noc_async_write_barrier();
    cb_pop_front(16, width);
}
