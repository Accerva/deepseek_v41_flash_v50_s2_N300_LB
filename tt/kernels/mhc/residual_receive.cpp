// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Col-AllGather Receiver Writer (Cores 49..56, BRISC / NOC 1, launched only when WRITE_RM == 1):
// Pops hardware-untilized (32, 640) BF16 rows from CB 16 and writes them to the shared DRAM input.
void kernel_main() {
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(0);
    static_assert(N_ROWS == 32);
    constexpr auto a_rm = TensorAccessorArgs<1>();

    const uint32_t src_chip = get_arg_val<uint32_t>(0);
    const uint32_t rm_addr = get_arg_val<uint32_t>(1);

    const auto rm_acc = TensorAccessor(a_rm, rm_addr, 1024);

    const uint32_t byte_start = src_chip * 1280u;
    const uint32_t p0 = byte_start / 1024u;
    const uint32_t o0 = byte_start % 1024u;
    const uint32_t len0 = (1024u - o0 < 1280u) ? (1024u - o0) : 1280u;
    const uint32_t rem1 = 1280u - len0;

    cb_wait_front(16, 20);
    const uint32_t rm_base = get_read_ptr(16);
    for (uint32_t r = 0; r < N_ROWS; ++r) {
        uint32_t src_row = rm_base + r * 1280u;
        uint32_t row_page_base = r * 10u;
        noc_async_write(src_row, get_noc_addr(row_page_base + p0, rm_acc) + o0, len0);
        noc_async_write(src_row + len0, get_noc_addr(row_page_base + p0 + 1u, rm_acc), rem1);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 20);
}
