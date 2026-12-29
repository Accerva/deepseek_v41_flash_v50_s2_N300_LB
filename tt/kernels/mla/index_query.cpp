// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// The index query consumes the same QR tile stream as Q_B. Its output is
// still consumed by the ordinary DRAM index path.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto y = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    uint32_t col = get_arg_val<uint32_t>(2);
    for (uint32_t begin = 0; begin < 40; begin += 8) {
        cb_reserve_back(0, 8);
        for (uint32_t j = 0; j < 8; j++)
            noc_async_read(get_noc_addr(begin + j, x), get_write_ptr(0) + j * 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(0, 8);
    }
    cb_wait_front(16, 1);
    noc_async_write(get_read_ptr(16), get_noc_addr(col, y), 2048);
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
