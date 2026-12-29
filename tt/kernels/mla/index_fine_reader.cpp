// SPDX-License-Identifier: Apache-2.0
// Reads ONLY the K_hot active physical pages (skipping 75% cold blocks from Stage-1!)
// via page indirection list `hot_pages`, reading 4 native 1088-byte BFP8_B tiles per 32-token page!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t GROUPS = get_compile_time_arg_val(0);    // cores per query (e.g. 16)
    constexpr uint32_t BLKS_PART = get_compile_time_arg_val(1); // hot blocks per core (multiple of 4)
    constexpr uint32_t K_HOT = get_compile_time_arg_val(2);     // total hot blocks per query
    static_assert(get_compile_time_arg_val(3) == 0);

    constexpr auto a_q = TensorAccessorArgs<4>();
    constexpr auto a_k = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();
    constexpr auto a_w = TensorAccessorArgs<a_k.next_compile_time_args_offset()>();
    constexpr auto a_hot = TensorAccessorArgs<a_w.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t hot_addr = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);

    const auto q_acc = TensorAccessor(a_q, q_addr, 2048);
    const auto k_acc = TensorAccessor(a_k, k_addr, 1088);
    const auto w_acc = TensorAccessor(a_w, w_addr, 64);
    const auto hot_acc = TensorAccessor(a_hot, hot_addr, K_HOT * 4u);

    const uint32_t query = core / GROUPS;
    const uint32_t lane = core % GROUPS;

    // Read hot page indices into CB 3 scratch
    cb_reserve_back(3, 1);
    const uint32_t hot_l1 = get_write_ptr(3);
    noc_async_read(get_noc_addr(query, hot_acc), hot_l1, K_HOT * 4u);

    // Read Q (4 tiles) + w (1 tile) into CB 0
    cb_reserve_back(0, 5);
    const uint32_t p0 = get_write_ptr(0);
    for (uint32_t k = 0; k < 4u; ++k) {
        noc_async_read(get_noc_addr(query * 4u + k, q_acc), p0 + 2048u * k, 2048u);
    }
    noc_async_read(get_noc_addr(query, w_acc), p0 + 8192u, 64u);
    noc_async_read_barrier();

    auto *__restrict__ v = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p0 + 8192u);
    for (int col = 0; col < 8; ++col) {
        uint32_t x = v[col], y = v[col + 8];
        for (int j = 0; j < 32; ++j) {
            v[256 * (j / 16) + 8 * (j % 16) + 128 + col] = y;
            v[256 * (j / 16) + 8 * (j % 16) + col] = x;
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(0, 5);

    const auto *__restrict__ hot = reinterpret_cast<const uint32_t *>(hot_l1);
    const uint32_t b_start = lane * BLKS_PART;

    // Stream 4 hot blocks (16 BFP8_B tiles = 17,408 B) at a time for 4-tile DEST compute batching!
    for (uint32_t i = 0; i < BLKS_PART; i += 4u) {
        cb_reserve_back(1, 16);
        const uint32_t dst = get_write_ptr(1);
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t phys_blk = hot[b_start + i + b];
            const uint32_t t_base = phys_blk * 4u;
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t dp = t_base + k;
                noc_async_read(get_noc_addr(dp, k_acc), dst + 1088u * (b * 4u + k), 1088u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, 16);
    }

    cb_push_back(3, 1);
    cb_pop_front(3, 1);
}
