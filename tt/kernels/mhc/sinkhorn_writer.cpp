// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "common.h"

// Helper for k=2,3 of the residual projection. It uses no pool space.
// Read the already-rounded x_new and published hi/lo controls directly
// from the partner's live buffers. Write only the upper two X tiles.
void kernel_main() {
    auto arg = [](unsigned k) { return get_arg_val<uint32_t>(k); };
    const uint32_t xy = arg(0);
    auto dest = [&](uint32_t off) { return get_noc_addr(xy & 255u, xy >> 8, off); };
    auto *ready = (volatile tt_l1_ptr uint32_t *)arg(1);
    auto *mix = (volatile tt_l1_ptr uint32_t *)arg(2);

    cb_reserve_back(0, 4);
    noc_semaphore_wait_min(ready, 1);
    uint32_t src = *ready;
    noc_semaphore_set(ready, 0);
    noc_async_read(dest(src), get_write_ptr(0), 8192);
    noc_async_read_barrier();
    cb_push_back(0, 4);

    cb_reserve_back(4, 1);
    const uint32_t local = get_write_ptr(4);
    noc_semaphore_wait(mix, 1);
    noc_semaphore_set(mix, 0);
    noc_async_read(dest(arg(3) + 128), local, 3072);
    noc_async_read_barrier();
    const auto *controls = reinterpret_cast<const uint32_t *>(local);
    for (unsigned k = 2; k < 4; ++k) {
        for (unsigned t = 0; t < 4; ++t) {
            cb_reserve_back(7, 2);
            uint32_t p = get_write_ptr(7);
            if constexpr (get_compile_time_arg_val(0)) {
                fill_mix_columns(p, p + 2048u, controls, 8u + 4u * t + k);
            } else {
                fill_coef_pair_packed(p, p + 2048u, controls, 24u, 8u + 4u * t + k, 32u);
            }
            cb_push_back(7, 2);
        }
    }
    cb_wait_front(16, 2);
    noc_async_write(get_read_ptr(16), dest(arg(4) + 8192), 8192);
    noc_async_write_barrier();
    cb_pop_front(16, 2);
    noc_semaphore_inc(dest(arg(5)), 1);
    noc_async_atomic_barrier();
}
