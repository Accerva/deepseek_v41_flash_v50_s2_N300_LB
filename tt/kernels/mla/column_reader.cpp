// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t waves = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();
    constexpr uint32_t bytes = 1088;
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), bytes);
    for (uint32_t t = 0; t < waves; t++) {
        const auto col = get_arg_val<uint32_t>(1 + t);
        for (uint32_t k = 0; k < K; k += 8) {
            cb_reserve_back(1, 8 * width);
            auto dst = get_write_ptr(1);
            for (uint32_t j = 0; j < 8 * width; j++) {
                noc_async_read(get_noc_addr((k + j / width) * N + col + j % width, w),
                               dst + j * bytes, bytes);
            }
            noc_async_read_barrier();
            cb_push_back(1, 8 * width);
        }
    }
}
