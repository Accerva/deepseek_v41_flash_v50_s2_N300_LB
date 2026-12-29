// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t waves = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();
    constexpr uint32_t bytes = 1088u;
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), bytes);
    for (uint32_t t = 0; t < waves; ++t) {
        const uint32_t col = get_arg_val<uint32_t>(1u + t);
        uint32_t row_phys = col;
        for (uint32_t k = 0; k < K; k += 8u) {
            cb_reserve_back(1, 8u * width);
            const uint32_t dst = get_write_ptr(1);
            uint32_t out_idx = 0;
            for (uint32_t dk = 0; dk < 8u; ++dk) {
                uint32_t p = row_phys;
                for (uint32_t j = 0; j < width; ++j) {
                    noc_async_read(get_noc_addr(p, w), dst + out_idx * bytes, bytes);
                    ++out_idx;
                    ++p;
                }
                row_phys += N;
            }
            noc_async_read_barrier();
            cb_push_back(1, 8u * width);
        }
    }
}
