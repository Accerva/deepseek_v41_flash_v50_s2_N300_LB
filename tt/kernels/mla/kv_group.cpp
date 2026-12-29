// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// For attention, gather only the 128 committed keys from the owning
// request plus its five temporary draft positions. For a history update,
// commit only the rows identified by the target's accepted prefix.
void kernel_main() {
    constexpr bool commit = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto ctl = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    const auto cur = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    const auto ring = TensorAccessor(a, get_arg_val<uint32_t>(2), 1024);
    const auto buf = TensorAccessor(a, get_arg_val<uint32_t>(3), 1024);
    const uint32_t core = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    auto idx = (volatile tt_l1_ptr uint32_t *)p;
    noc_async_read(get_noc_addr(0, ctl), p, 128);
    noc_async_read_barrier();
    if constexpr (commit) {
        if (core >= 32 || idx[core] >= 1024)
            return;
        const uint32_t q = (core % 8) * 4 + core / 8;
        noc_async_read(get_noc_addr(q, cur), p + 128, 1024);
        noc_async_read_barrier();
        noc_async_write(p + 128, get_noc_addr(idx[core], ring), 1024);
        noc_async_write_barrier();
    } else {
        const uint32_t row = core / 8, lane = core % 8;
        if (row >= 6)
            return;
        for (uint32_t r = 0; r < 128; r += 64) {
            for (uint32_t j = 0; j < 8; ++j)
                noc_async_read(get_noc_addr((idx[row] % 8) * 128 + r + lane + j * 8, ring), p + 128 + 1024 * j, 1024);
            noc_async_read_barrier();
            for (uint32_t j = 0; j < 8; ++j)
                noc_async_write(p + 128 + 1024 * j, get_noc_addr(row * 160 + r + lane + j * 8, buf), 1024);
            noc_async_write_barrier();
        }
        if (lane < 5) {
            const uint32_t q = row * 5 + lane;
            noc_async_read(get_noc_addr((q % 8) * 4 + q / 8, cur), p + 128, 1024);
            noc_async_read_barrier();
            noc_async_write(p + 128, get_noc_addr(row * 160 + 128 + lane, buf), 1024);
            noc_async_write_barrier();
        }
    }
}
