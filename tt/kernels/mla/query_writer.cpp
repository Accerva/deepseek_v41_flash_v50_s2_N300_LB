// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Only eight logical rows per worker are consumed. Leave padding untouched.
void kernel_main() {
    constexpr bool inv = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    uint32_t q = get_arg_val<uint32_t>(1);
    const uint32_t row = (q % 32) / 16 * 1024 + (q % 16) * 32;
    const uint32_t base = q / 32 * 128;
    cb_wait_front(16, 2);
    for (uint32_t j = 14; j < 16; ++j) {
        auto src = get_read_ptr(16) + 2048 * (j - 14);
        if constexpr (inv) {
            for (uint32_t h = 0; h < 8; ++h) {
                auto dst = get_noc_addr(base + h * 16 + j, y) + row;
                noc_async_write(src + 32 * h, dst, 32);
                noc_async_write(src + 512 + 32 * h, dst + 512, 32);
            }
        } else {
            const auto dst =
                get_noc_addr((q / 5 * 2 + (q % 5) / 4) * 16 + j, y) + ((q % 5) / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            noc_async_write(src, dst, 256);
            noc_async_write(src + 512, dst + 512, 256);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(16, 2);
}
