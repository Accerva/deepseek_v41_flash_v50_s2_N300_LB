// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t D = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t cap = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(0), H == 32 ? 2048 : 2 * D);
    const uint32_t q = get_arg_val<uint32_t>(1);

    cb_wait_front(2, 1);
    const auto *hdr = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(get_read_ptr(2));
    const uint32_t slot = hdr[0];
    const uint32_t seq = hdr[1];
    cb_wait_front(16, 2);
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t src = get_read_ptr(16) + 2048u * j;
        if constexpr (H == 32u) {
            noc_async_write(src, get_noc_addr(q * 4u + 2u + j, y), 2048);
        } else if (slot != 0xffffffffu) {
            const uint64_t dst = get_noc_addr(seq * cap + slot, y) + 2u * D - 128u + j * 64u;
            noc_async_write(src, dst, 32);
            noc_async_write(src + 512u, dst + 32u, 32);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(16, 2);
    cb_pop_front(2, 1);
}
