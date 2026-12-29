// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr unsigned B = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    for (unsigned i = 0; i < 32; i += 16) {
        cb_reserve_back(0, 16);
        for (unsigned j = 0; j < 16; j++)
            noc_async_read(get_noc_addr(i + j, x), get_write_ptr(0) + j * 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }
    for (unsigned t = 0; t < 2; t++) {
        cb_wait_front(16, 2);
        unsigned xy = get_arg_val<uint32_t>(1 + 4 * t);
        noc_async_write(get_read_ptr(16), get_noc_addr(xy & 255, xy >> 8, get_arg_val<uint32_t>(2 + 4 * t)), B);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_arg_val<uint32_t>(3 + 4 * t)),
                          get_arg_val<uint32_t>(4 + 4 * t));
        cb_pop_front(16, 2);
    }
    noc_async_atomic_barrier();
}
