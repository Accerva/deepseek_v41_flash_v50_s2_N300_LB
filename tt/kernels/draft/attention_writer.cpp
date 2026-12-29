// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    auto mask = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096);
    auto out = TensorAccessor(b, get_arg_val<uint32_t>(1), 4096);
    unsigned first = get_arg_val<uint32_t>(2) * 5;
    cb_reserve_back(2, 1);
    auto p = get_write_ptr(2);
    noc_async_read(get_noc_addr(first + 4, mask), p, 4096);
    cb_wait_front(17, 4);
    for (unsigned j = 0; j < 4; j++)
        noc_async_write(get_read_ptr(17) + j * 4096, get_noc_addr(first + j, out), 4096);
    noc_async_read_barrier();
    noc_async_write_barrier();
    cb_pop_front(17, 4);
    cb_wait_front(17, 1);
    // Columns 133..159 have zero K. Copy the first five scores into the
    // immutable sink and padding mask so both are bitwise preserved.
    auto z = (volatile tt_l1_ptr uint32_t *)p;
    auto x = (volatile tt_l1_ptr uint32_t *)get_read_ptr(17);
    for (unsigned r = 0; r < 32; r++) {
        unsigned off = r / 16 * 512 + r % 16 * 16;
#pragma GCC unroll 5
        for (unsigned c = 0; c < 5; c++)
            z[off + c] = x[off + c];
    }
    noc_async_write(p, get_noc_addr(first + 4, out), 4096);
    noc_async_write_barrier();
    cb_pop_front(17, 1);
}
