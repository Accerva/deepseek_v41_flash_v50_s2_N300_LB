// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Two 1 KiB checked pages form one tile per rank. Each core writes a
// disjoint 2 KiB slice across 1280-byte output rows.
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const uint32_t output = get_arg_val<uint32_t>(0);
    const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(4), 1280);
    const uint32_t worker = get_arg_val<uint32_t>(5);
    const uint32_t i = worker % 5, lane = worker / 5;
    cb_reserve_back(0, 4);
    const auto p = get_write_ptr(0);
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < 2; ++j) {
            const unsigned w = r * 10 + i * 2 + j;
            noc_async_read(get_noc_addr(18 + w % 8, 18 + w / 8, output + lane * 1024), p + r * 2048 + j * 1024, 1024);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, 4);
    cb_wait_front(16, 1);
    const auto q = get_read_ptr(16);
    // Two pages each contain two columns of tiles, with 8-row half faces.
    for (uint32_t row = 0; row < 8; row++) {
        const auto at = get_noc_addr(lane * 8 + row, dst) + 256 * i;
        for (uint32_t f = 0; f < 8; f++)
            noc_async_write(q + 256 * f + 32 * row, at + 32 * f, 32);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
