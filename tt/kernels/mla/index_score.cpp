// SPDX-License-Identifier: Apache-2.0
// Extracts row 0 (32 BF16 scores = 64 bytes) from each tile in CB 16 and writes contiguous slice to DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t BLOCKS = get_compile_time_arg_val(0); // tiles produced by this core
    constexpr uint32_t GROUPS = get_compile_time_arg_val(1);
    constexpr auto a_dst = TensorAccessorArgs<2>();

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t core = get_arg_val<uint32_t>(1);
    const auto dst = TensorAccessor(a_dst, dst_addr, GROUPS * BLOCKS * 64u);

    cb_reserve_back(2, 1);
    const uint32_t p = get_write_ptr(2);
    auto *__restrict__ row = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p);

    for (uint32_t i = 0; i < BLOCKS; ++i) {
        cb_wait_front(16, 1);
        const auto *__restrict__ src = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(get_read_ptr(16));
        for (uint32_t j = 0; j < 8u; ++j) {
            row[16u * i + j] = src[j];
            row[16u * i + 8u + j] = src[128u + j];
        }
        cb_pop_front(16, 1);
    }
    noc_async_write(p, get_noc_addr(core / GROUPS, dst) + (core % GROUPS) * BLOCKS * 64u, BLOCKS * 64u);
    noc_async_write_barrier();
    cb_push_back(2, 1);
    cb_pop_front(2, 1);
}
