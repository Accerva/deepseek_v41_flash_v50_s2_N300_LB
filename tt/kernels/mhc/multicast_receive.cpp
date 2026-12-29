// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// BFP8_B hardware multicast lands directly on the receiver for each origin.
// Source and remote peers consume the same compressed tiles.
void kernel_main() {
    static_assert(get_compile_time_arg_val(0) == 32 && get_compile_time_arg_val(1) == 1);
    constexpr auto a = TensorAccessorArgs<3>();
    auto arg = [](unsigned k) { return get_arg_val<uint32_t>(k); };
    unsigned chip = arg(0), origin = arg(1), pool = arg(2);
    auto *sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(arg(3));
    // Local tiles are produced individually. Each remote column is announced
    // by the flushed atomic increment on its final Fabric fragment.
    noc_semaphore_wait(sem, chip == origin ? 20u : 1u);
    noc_semaphore_set(sem, 0);
    cb_reserve_back(2, 20);
    if (get_write_ptr(2) != pool) {
        noc_async_read(get_noc_addr(pool), get_write_ptr(2), 21760);
        noc_async_read_barrier();
    }
    cb_push_back(2, 20);
    auto out = TensorAccessor(a, arg(4), 2048);
    for (unsigned block = 0; block < 5; ++block) {
        cb_wait_front(17, 4);
        unsigned from = get_read_ptr(17);
        for (unsigned j = 0; j < 4; ++j) {
            unsigned tile = origin * 20 + block * 4 + j;
            noc_async_write(from + 2048 * j, get_noc_addr(tile, out), 2048);
        }
        // CB17 holds the whole 20-tile column, so there is no overwrite
        // during these writes.
        cb_pop_front(17, 4);
    }
    noc_async_write_barrier();
}
