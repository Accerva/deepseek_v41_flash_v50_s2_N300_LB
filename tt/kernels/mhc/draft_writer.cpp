// SPDX-License-Identifier: Apache-2.0
// The control Draft exchanges BF16 shards and keeps all four residuals in local L1.
#include "api/dataflow/dataflow_api.h"
#include "common.h"

void kernel_main() {
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(0);
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(4);
    static_assert(get_compile_time_arg_val(1) == DO_CONTROLS && get_compile_time_arg_val(2) == 0 &&
                  get_compile_time_arg_val(3) == 0 && N_ROWS == 32 && get_compile_time_arg_val(5) == 1 &&
                  get_compile_time_arg_val(6) == 0);
    constexpr uint32_t TILE_BYTES = 2048;

    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x_l1_addr = get_arg_val<uint32_t>(2);
    const uint32_t pool_base = get_arg_val<uint32_t>(5);
    const uint32_t bcast_l1 = get_arg_val<uint32_t>(6);
    const uint32_t red_xy = get_arg_val<uint32_t>(7);
    const uint32_t sem_local_20 = get_arg_val<uint32_t>(8);
    const uint32_t sem_sync = get_arg_val<uint32_t>(9);
    const uint32_t sem_mix_ready = get_arg_val<uint32_t>(10);
    const uint32_t sem_ag_send = get_arg_val<uint32_t>(11);
    const uint32_t sem_ag_recv = get_arg_val<uint32_t>(12);
    const uint32_t local_ag_xy = get_arg_val<uint32_t>(13);
    const uint32_t n_senders = get_arg_val<uint32_t>(14);
    const uint32_t local_ag_base = get_arg_val<uint32_t>(15u + n_senders);

    // Ship partial_tile (CB 19) to Reducer Core
    cb_wait_front(19, 1);
    const uint32_t part_l1 = get_read_ptr(19);
    const uint32_t rx = red_xy & 255u, ry = red_xy >> 8;
    // CB0 follows both 32 KiB AR banks on the reducer.
    noc_async_write(part_l1, get_noc_addr(rx, ry, pool_base + 65536u + col * 4096u), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, sem_local_20), 1);
    cb_pop_front(19, 1);

    // Start normalization as soon as the 32 inverse RMS values arrive.
    auto *sync_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_sync);
    noc_semaphore_wait(sync_sem, 1);
    noc_semaphore_set(sync_sem, 0);

    asm volatile("" ::: "memory");
    const auto *__restrict__ inv_ptr = reinterpret_cast<const uint32_t *>(bcast_l1);

    // Push inv_rms_v into CB 7 for normalization
    cb_reserve_back(7, 2);
    {
        uint32_t p = get_write_ptr(7);
        fill_coef_pair_packed(p, p + 2048u, inv_ptr, 1u, 0u, N_ROWS);
    }
    cb_push_back(7, 2);

    // Wait for h_shard (CB 20) and ship to fabric senders + local AG receiver
    cb_wait_front(20, 1);
    uint32_t h_src = get_read_ptr(20);
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(15u + s);
        noc_async_write(h_src, get_noc_addr(xy & 255u, xy >> 8, pool_base + 4096u + col * TILE_BYTES), TILE_BYTES);
    }
    noc_async_write(h_src, get_noc_addr(local_ag_xy & 255u, local_ag_xy >> 8, local_ag_base + col * TILE_BYTES),
                    TILE_BYTES);
    noc_async_write_barrier();
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(15u + s);
        noc_semaphore_inc(get_noc_addr(xy & 255u, xy >> 8, sem_ag_send), 1);
    }
    noc_semaphore_inc(get_noc_addr(local_ag_xy & 255u, local_ag_xy >> 8, sem_ag_recv), 1);
    cb_pop_front(20, 1);

    // Wait for the Sinkhorn coefficients after sending the column.
    if constexpr (DO_CONTROLS) {
        auto *mix_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_mix_ready);
        noc_semaphore_wait(mix_sem, 1);
        noc_semaphore_set(mix_sem, 0);
        asm volatile("" ::: "memory");
        const auto *__restrict__ mix_ptr = reinterpret_cast<const uint32_t *>(bcast_l1 + 128u);
        for (uint32_t k = 0; k < 4u; ++k) {
            for (uint32_t t = 0; t < 4u; ++t) {
                cb_reserve_back(7, 2);
                uint32_t p = get_write_ptr(7);
                fill_coef_pair_packed(p, p + 2048u, mix_ptr, 24u, 8u + 4u * t + k, N_ROWS);
                cb_push_back(7, 2);
            }
        }
    }

    // Persist the four FP32 tiles.
    cb_wait_front(21, 4);
    const uint32_t x_out_l1 = get_read_ptr(21);
    noc_async_write(x_out_l1, get_noc_addr(x_l1_addr), 16384u);
    noc_async_write_barrier();
    cb_pop_front(21, 4);
    noc_async_atomic_barrier();
}
