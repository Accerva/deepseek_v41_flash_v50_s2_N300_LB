// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr bool test = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    unsigned pool = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    cb_wait_front(22, 2);
    auto p = get_read_ptr(22);
    if constexpr (test) {
        auto y = TensorAccessor(a, get_arg_val<uint32_t>(2), 2560);
        for (unsigned t = 0; t < 2; t++)
            for (unsigned i = 0; i < 32; i++) {
                auto src = p + 4096 * t + (i / 16) * 2048 + (i % 16) * 64;
                auto dst = get_noc_addr(i, y) + j * 256 + t * 128;
                noc_async_write(src, dst, 64);
                noc_async_write(src + 1024, dst + 64, 64);
            }
    } else
        noc_async_write(p, get_noc_addr(pool + 256 * 1024), 8192);
    noc_async_write_barrier();
    cb_pop_front(22, 2);
}
