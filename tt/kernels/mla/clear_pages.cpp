// SPDX-License-Identifier: Apache-2.0
// Zeroes any interleaved DRAM tensor (`page_bytes` = 1088 for BFP8 tiles or 9216 for BFP4 KV pages) in ~1-2 ms!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t PAGE_BYTES = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();

    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), PAGE_BYTES);
    const uint32_t p_start = get_arg_val<uint32_t>(1);
    const uint32_t p_end = get_arg_val<uint32_t>(2);

    cb_reserve_back(0, 1);
    const uint32_t zbuf = get_write_ptr(0);
    auto *zp = reinterpret_cast<uint32_t *>(zbuf);
    for (uint32_t i = 0; i < (PAGE_BYTES >> 2); ++i)
        zp[i] = 0u;
    asm volatile("" ::: "memory");

    for (uint32_t p = p_start; p < p_end; ++p) {
        noc_async_write(zbuf, get_noc_addr(p, dst), PAGE_BYTES);
        if ((p & 15u) == 15u)
            noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    cb_push_back(0, 1);
    cb_pop_front(0, 1);
}
