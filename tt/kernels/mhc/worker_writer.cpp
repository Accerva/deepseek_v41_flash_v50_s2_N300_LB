// SPDX-License-Identifier: Apache-2.0
// Preserve BF16 rounding before BFP8_B conversion, including after MoE row permutation.
#include "api/dataflow/dataflow_api.h"
#include "common.h"

void kernel_main() {
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(0);
    constexpr uint32_t PROJECT_RES = get_compile_time_arg_val(1);
    constexpr uint32_t TO_MOE = get_compile_time_arg_val(2);
    constexpr uint32_t SAVE_TAP = get_compile_time_arg_val(3);
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(4);
    static_assert(N_ROWS == 32);
    constexpr uint32_t USE_L1_X = get_compile_time_arg_val(5);
    constexpr uint32_t SYNC_X_DRAM = get_compile_time_arg_val(6);
    constexpr uint32_t TILE_BYTES = 1088u;

    constexpr bool SPLIT = get_compile_time_arg_val(7);
    static_assert(USE_L1_X == 1 && SPLIT == PROJECT_RES);
    static_assert(!SYNC_X_DRAM || (TO_MOE && !SPLIT));
    constexpr unsigned COUNT = SPLIT ? 2 : 4;
    constexpr auto a_x = TensorAccessorArgs<8>();
    constexpr auto a_tap = TensorAccessorArgs<a_x.next_compile_time_args_offset()>();
    constexpr auto a_perm = TensorAccessorArgs<a_tap.next_compile_time_args_offset()>();

    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x_dram_addr = get_arg_val<uint32_t>(1);
    const uint32_t x_l1_addr = get_arg_val<uint32_t>(2);
    const uint32_t tap_addr = get_arg_val<uint32_t>(3);
    const uint32_t perm_addr = get_arg_val<uint32_t>(4);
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
    const uint32_t local_ag_base = get_arg_val<uint32_t>(15u + n_senders + (SPLIT ? 2u : 0u));

    const uint32_t helper = SPLIT ? get_arg_val<uint32_t>(15u + n_senders) : 0;
    auto partner = [&](uint32_t off) { return get_noc_addr(helper & 255u, helper >> 8, off); };
    const auto x_acc = TensorAccessor(a_x, x_dram_addr, 4096);
    const auto tap_acc = TensorAccessor(a_tap, tap_addr, 1280);
    const auto perm_acc = TensorAccessor(a_perm, perm_addr, 256);

    uint32_t perm_l1 = 0;
    if constexpr (TO_MOE) {
        cb_reserve_back(9, 1);
        perm_l1 = get_write_ptr(9);
        noc_async_read(get_noc_addr(0, perm_acc), perm_l1, 256);
    }

    // Ship partial_tile (CB 19) to Reducer Core
    cb_wait_front(19, 1);
    const uint32_t part_l1 = get_read_ptr(19);
    const uint32_t rx = red_xy & 255u, ry = red_xy >> 8;
    // CB0 follows both 32 KiB AR banks on the reducer.
    noc_async_write(part_l1, get_noc_addr(rx, ry, pool_base + 65536u + col * 4096u), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, sem_local_20), 1);
    cb_pop_front(19, 1);
    if constexpr (SPLIT) {
        // CB16 contains x_new throughout the entire projection. CB19 is
        // produced after x_new and before the helper needs to start.
        cb_wait_front(16, 4);
        noc_inline_dw_write(partner(get_arg_val<uint32_t>(16u + n_senders)), get_read_ptr(16));
        noc_async_write_barrier();
    }

    if constexpr (TO_MOE) {
        noc_async_read_barrier();
    }

    // Wait for the 32 packed inv_rms_v coefficients.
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
    if constexpr (TO_MOE) {
        asm volatile("" ::: "memory");
        const auto *__restrict__ order = reinterpret_cast<const uint32_t *>(perm_l1);
        cb_reserve_back(10, 1);
        uint32_t shuf = get_write_ptr(10);
        const auto *__restrict__ src_w = reinterpret_cast<const uint32_t *>(h_src);
        auto *__restrict__ dst_w = reinterpret_cast<uint32_t *>(shuf);
        for (uint32_t p = 0; p < N_ROWS; ++p) {
            uint32_t r = order[p];
            uint32_t s_f0 = ((r >> 4) << 8) | ((r & 15u) << 3);
            uint32_t d_f0 = ((p >> 4) << 8) | ((p & 15u) << 3);
            for (uint32_t w = 0; w < 8u; ++w) {
                dst_w[d_f0 + w] = src_w[s_f0 + w];
                dst_w[d_f0 + 128u + w] = src_w[s_f0 + 128u + w];
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(10, 1);
    }

    cb_wait_front(24, 1);
    h_src = get_read_ptr(24);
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
    cb_pop_front(24, 1);
    cb_pop_front(20, 1);

    if constexpr (TO_MOE) {
        cb_push_back(9, 1);
        cb_pop_front(9, 1);
    }

    // Save the Draft tap while Sinkhorn runs.
    if constexpr (SAVE_TAP) {
        cb_wait_front(22, 1);
        const uint32_t tap_l1 = get_read_ptr(22);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint64_t dst = get_noc_addr(r, tap_acc) + col * 64u;
            uint32_t src_off = ((r >> 4) << 10) + ((r & 15u) << 5);
            noc_async_write(tap_l1 + src_off, dst, 32);
            noc_async_write(tap_l1 + src_off + 512u, dst + 32u, 32);
        }
        noc_async_write_barrier();
        cb_pop_front(22, 1);
    }

    // Acknowledge the control multicast once per boundary.
    if constexpr (DO_CONTROLS) {
        auto *mix_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_mix_ready);
        noc_semaphore_wait(mix_sem, 1);
        noc_semaphore_set(mix_sem, 0);
        asm volatile("" ::: "memory");
        if constexpr (SPLIT) {
            noc_semaphore_inc(partner(sem_mix_ready), 1);
            const auto *__restrict__ mix_ptr = reinterpret_cast<const uint32_t *>(bcast_l1 + 128u);
            for (uint32_t k = 0; k < COUNT; ++k) {
                for (uint32_t t = 0; t < 4u; ++t) {
                    cb_reserve_back(7, 2);
                    uint32_t p = get_write_ptr(7);
                    if constexpr (get_compile_time_arg_val(14)) {
                        fill_mix_columns(p, p + 2048u, mix_ptr, 8u + 4u * t + k);
                    } else {
                        fill_coef_pair_packed(p, p + 2048u, mix_ptr, 24u, 8u + 4u * t + k, N_ROWS);
                    }
                    cb_push_back(7, 2);
                }
            }
        }
    }

    // Persist the assigned two or four updated X tiles.
    cb_wait_front(21, COUNT);
    const uint32_t x_out_l1 = get_read_ptr(21);
    noc_async_write(x_out_l1, get_noc_addr(x_l1_addr), COUNT * 4096u);
    if constexpr (SYNC_X_DRAM) {
        for (uint32_t k = 0; k < COUNT; ++k) {
            noc_async_write(x_out_l1 + k * 4096u, get_noc_addr(k * 20u + col, x_acc), 4096);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(21, COUNT);
    if constexpr (SPLIT) {
        // Include the helper tail in this worker's completion timestamp.
        auto *done = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_ag_recv);
        noc_semaphore_wait(done, 1);
        noc_semaphore_set(done, 0);
    }
    noc_async_atomic_barrier();
}
