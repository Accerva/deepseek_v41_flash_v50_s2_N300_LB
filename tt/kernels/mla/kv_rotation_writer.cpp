// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t D = get_compile_time_arg_val(0), H = get_compile_time_arg_val(1),
                       cap = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(0), H == 32 ? 2048 : 2 * D);
    const uint32_t q = get_arg_val<uint32_t>(1);
    cb_wait_front(2, 1);
    const uint32_t slot = *(volatile tt_l1_ptr uint32_t *)get_read_ptr(2);
    cb_wait_front(16, 2);
    for (uint32_t j = 0; j < 2; j++) {
        auto src = get_read_ptr(16) + 2048 * j;
        if constexpr (H == 32) {
            noc_async_write(src, get_noc_addr(q * 4 + 2 + j, y), 2048);
        } else if (slot != 0xffffffff) {
            auto dst = get_noc_addr(q % 8 * cap + slot, y) + 2 * D - 128 + j * 64;
            noc_async_write(src, dst, 32);
            noc_async_write(src + 512, dst + 32, 32);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(16, 2);
    cb_pop_front(2, 1);
}
