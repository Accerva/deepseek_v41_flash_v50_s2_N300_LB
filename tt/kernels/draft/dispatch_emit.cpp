// SPDX-License-Identifier: Apache-2.0
// Each chip handles two full rows and half of a third. Aggregate across
// 8 chips = exactly 20 BF16 hidden rows. The last 2 KiB are zero padding.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    const unsigned chip = get_arg_val<uint32_t>(2), j = get_arg_val<uint32_t>(3);
    cb_reserve_back(1, 1);
    const unsigned p = get_write_ptr(1);
    if (j < 25) {
        unsigned row = j < 20 ? 8 * (j / 10) + chip : 16 + chip / 2;
        unsigned col = j < 20 ? 16 * (j % 10) : 16 * (j - 20) + 80 * (chip % 2);
        unsigned off = row / 16 * 1024 + row % 16 * 32;
        for (unsigned u = 0; u < 16; u++) {
            auto addr = get_noc_addr(col + u, src) + off;
            noc_async_read(addr, p + 64 * u, 32);
            noc_async_read(addr + 512, p + 64 * u + 32, 32);
        }
        noc_async_read_barrier();
    } else {
        auto z = (volatile tt_l1_ptr uint32_t *)p;
        for (unsigned k = 0; k < 256; k++)
            z[k] = 0;
    }
    noc_async_write(p, get_noc_addr(j + 1, dst), 1024);
    noc_async_write_barrier();
}
