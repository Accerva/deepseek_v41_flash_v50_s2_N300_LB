// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr uint32_t groups = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), groups * blocks * 64);
    const uint32_t core = get_arg_val<uint32_t>(1);
    cb_reserve_back(2, 1);
    auto p = get_write_ptr(2);
    auto row = (volatile tt_l1_ptr uint32_t *)p;
    for (uint32_t i = 0; i < blocks; ++i) {
        cb_wait_front(16, 1);
        auto src = (volatile tt_l1_ptr uint32_t *)get_read_ptr(16);
        for (uint32_t j = 0; j < 8; ++j) {
            row[16 * i + j] = src[j];
            row[16 * i + 8 + j] = src[128 + j];
        }
        cb_pop_front(16, 1);
    }
    noc_async_write(p, get_noc_addr(core / groups, dst) + (core % groups) * blocks * 64, blocks * 64);
    noc_async_write_barrier();
}
