// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Column-gather consumer, C8: one block of 20 tiles per peer.
void kernel_main() {
    // The control Draft always receives 20 BF16 tiles, with no row-major mirror.
    static_assert(get_compile_time_arg_val(0) == 32 && get_compile_time_arg_val(1) == 1 &&
                  get_compile_time_arg_val(2) == 0);
    constexpr auto a_tile = TensorAccessorArgs<3>();

    const uint32_t chip = get_arg_val<uint32_t>(0);
    const uint32_t src_chip = get_arg_val<uint32_t>(1);
    const uint32_t pool_base = get_arg_val<uint32_t>(2);
    const uint32_t sem_ag_recv = get_arg_val<uint32_t>(3);
    const uint32_t tile_addr = get_arg_val<uint32_t>(4);

    const auto tile_acc = TensorAccessor(a_tile, tile_addr, 2048);

    // The final remote BF16 fragment signals the whole 20-tile column.
    auto *sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_ag_recv);
    noc_semaphore_wait(sem, (src_chip == chip) ? 20u : 1u);
    noc_semaphore_set(sem, 0);

    for (uint32_t col = 0; col < 20; col++)
        noc_async_write(pool_base + col * 2048, get_noc_addr(src_chip * 20 + col, tile_acc), 2048);
    noc_async_write_barrier();
}
