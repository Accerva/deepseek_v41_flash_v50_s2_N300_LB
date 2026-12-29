// SPDX-License-Identifier: Apache-2.0
// Split-K projection. Consecutive K rows are N pages apart.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t K_SUB = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);     // 7
    static_assert(get_compile_time_arg_val(2) == 0);
    constexpr auto a_w = TensorAccessorArgs<3>();
    constexpr uint32_t bytes = 1088u;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1);     // 0..6
    const uint32_t k_start = get_arg_val<uint32_t>(2); // 0, 40, 80, 120

    const auto w = TensorAccessor(a_w, w_addr, bytes);
    uint32_t phys = k_start * N + col;

    static_assert(K_SUB == 64);
    const auto ring = get_write_ptr(1);
    for (unsigned g = 0; g < K_SUB / 8; g++) {
        cb_reserve_back(1, g ? 16 : 8);
        const auto dst = ring + 8 * bytes * (g % 3);
        noc_async_read_set_trid(1 + g % 3);
        for (uint32_t dk = 0; dk < 8u; ++dk) {
            noc_async_read(get_noc_addr(phys, w), dst + dk * bytes, bytes);
            phys += N;
        }
        if (g) {
            noc_async_read_barrier_with_trid(1 + (g - 1) % 3);
            cb_push_back(1, 8);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(1, 8);
}
