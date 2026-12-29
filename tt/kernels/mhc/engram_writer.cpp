// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "common.h"

// Engram Merge Worker Writer (Cores 0..19, BRISC):
// Ships partial_tile (CB 19, 4096 B) -> Core 48 pool_base + 32768 + col*4096, signals sem_local_20.
// Waits sem_sync for Core 48's multicast of gate_hilo[N_ROWS][4] (512 B) in bcast_l1.
// Feeds gate[0..3] hi/lo pairs into CB 7.
// Writes updated x_state (CB 21, 4 FP32 tiles) back to DRAM.
void kernel_main() {
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(0);
    static_assert(N_ROWS == 32);
    constexpr auto a_x = TensorAccessorArgs<1>();

    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t pool_base = get_arg_val<uint32_t>(2);
    const uint32_t bcast_l1 = get_arg_val<uint32_t>(3);
    const uint32_t red_xy = get_arg_val<uint32_t>(4);
    const uint32_t sem_local_20 = get_arg_val<uint32_t>(5);
    const uint32_t sem_sync = get_arg_val<uint32_t>(6);

    const auto x_acc = TensorAccessor(a_x, x_addr, 4096);

    // Send partial_tile -> Core 48
    cb_wait_front(19, 1);
    const uint32_t part_l1 = get_read_ptr(19);
    const uint32_t rx = red_xy & 255u, ry = red_xy >> 8;
    noc_async_write(part_l1, get_noc_addr(rx, ry, pool_base + 32768u + col * 4096u), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, sem_local_20), 1);
    cb_pop_front(19, 1);

    // Wait for Core 48 multicast of gate_hilo[N_ROWS][4]
    auto *sync_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_sync);
    noc_semaphore_wait(sync_sem, 1);
    noc_semaphore_set(sync_sem, 0);
    asm volatile("" ::: "memory");

    const auto *__restrict__ gate_ptr = reinterpret_cast<const uint32_t *>(bcast_l1);
    for (uint32_t h = 0; h < 4u; ++h) {
        cb_reserve_back(7, 2);
        uint32_t p = get_write_ptr(7);
        fill_coef_pair_packed(p, p + 2048u, gate_ptr, 4u, h, N_ROWS);
        cb_push_back(7, 2);
    }

    // Write updated x_state (4 FP32 tiles) back to DRAM
    cb_wait_front(21, 4);
    const uint32_t x_out_l1 = get_read_ptr(21);
    for (uint32_t k = 0; k < 4u; ++k) {
        noc_async_write(x_out_l1 + k * 4096u, get_noc_addr(k * 20u + col, x_acc), 4096);
    }
    noc_async_write_barrier();
    cb_pop_front(21, 4);
    noc_async_atomic_barrier();
}
