// SPDX-License-Identifier: Apache-2.0
// Reads ONLY the `K_L0` surviving Level-0 Super-Blocks (1024 tok = 32 blocks each) selected by Stage 0!
// At 1M context (1024 Super-Blocks -> Top 128 Super-Blocks = 87.5% pruned at L0!), reads 8x less DRAM
// than dense Stage-1, locking 512K-1M 8-layer Index Scan inside 2-4 ms / 40L!
#include "api/dataflow/dataflow_api.h"

static inline uint16_t bf16_abs_pow2_shift(uint16_t bits, uint32_t exp_sub) {
    uint32_t a = bits & 0x7FFFu;
    return (a > (exp_sub << 7)) ? static_cast<uint16_t>(a - (exp_sub << 7)) : 0u;
}

void kernel_main() {
    constexpr uint32_t GROUPS = get_compile_time_arg_val(0);     // cores per query
    constexpr uint32_t SB_PART = get_compile_time_arg_val(1);    // surviving super-blocks per core
    constexpr uint32_t K_L0 = get_compile_time_arg_val(2);       // total surviving super-blocks per query
    constexpr uint32_t ALPHA_BITS = get_compile_time_arg_val(3); // exp_sub: 0=1.0, 1=0.5, 2=0.25

    constexpr auto a_q = TensorAccessorArgs<4>();
    constexpr auto a_c = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();
    constexpr auto a_r = TensorAccessorArgs<a_c.next_compile_time_args_offset()>();
    constexpr auto a_w = TensorAccessorArgs<a_r.next_compile_time_args_offset()>();
    constexpr auto a_hot = TensorAccessorArgs<a_w.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    const uint32_t hot_addr = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);

    const auto q_acc = TensorAccessor(a_q, q_addr, 2048);
    const auto c_acc = TensorAccessor(a_c, c_addr, 1088);
    const auto r_acc = TensorAccessor(a_r, r_addr, 1088);
    const auto w_acc = TensorAccessor(a_w, w_addr, 64);
    const auto hot_acc = TensorAccessor(a_hot, hot_addr, K_L0 * 4u);

    const uint32_t query = core / GROUPS;
    const uint32_t lane = core % GROUPS;

    // Read surviving L0 super-block indices into CB 3
    cb_reserve_back(3, 1);
    const uint32_t hot_l1 = get_write_ptr(3);
    noc_async_read(get_noc_addr(query, hot_acc), hot_l1, K_L0 * 4u);

    // CB 0: [Q (4 tiles), alpha*|Q| (4 tiles), w_tile (1 tile)] = 9 BF16 tiles
    cb_reserve_back(0, 9);
    const uint32_t p0 = get_write_ptr(0);
    for (uint32_t k = 0; k < 4u; ++k) {
        noc_async_read(get_noc_addr(query * 4u + k, q_acc), p0 + 2048u * k, 2048u);
    }
    noc_async_read(get_noc_addr(query, w_acc), p0 + 16384u, 64u);
    noc_async_read_barrier();

    constexpr uint32_t EXP_SUB = ALPHA_BITS;
    const auto *__restrict__ q_bf = reinterpret_cast<const uint16_t *>(p0);
    auto *__restrict__ aq_bf = reinterpret_cast<uint16_t *>(p0 + 8192u);
    for (uint32_t i = 0; i < 4096u; ++i) {
        aq_bf[i] = bf16_abs_pow2_shift(q_bf[i], EXP_SUB);
    }

    auto *__restrict__ v = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p0 + 16384u);
    for (int col = 0; col < 8; ++col) {
        uint32_t x = v[col], y = v[col + 8];
        for (int j = 0; j < 32; ++j) {
            v[256 * (j / 16) + 8 * (j % 16) + 128 + col] = y;
            v[256 * (j / 16) + 8 * (j % 16) + col] = x;
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(0, 9);

    const auto *__restrict__ hot_sb = reinterpret_cast<const uint32_t *>(hot_l1);
    const uint32_t sb_start = lane * SB_PART;

    // Stream ONLY surviving L0 super-blocks' (center_L1[4 tiles], radius_L1[4 tiles]) BFP8_B!
    for (uint32_t i = 0; i < SB_PART; ++i) {
        const uint32_t sb_id = hot_sb[sb_start + i];
        const uint32_t t0 = sb_id * 4u;
        cb_reserve_back(1, 8);
        const uint32_t dst = get_write_ptr(1);
        for (uint32_t k = 0; k < 4u; ++k) {
            noc_async_read(get_noc_addr(t0 + k, c_acc), dst + 1088u * k, 1088u);
            noc_async_read(get_noc_addr(t0 + k, r_acc), dst + 1088u * (4u + k), 1088u);
        }
        noc_async_read_barrier();
        cb_push_back(1, 8);
    }

    cb_push_back(3, 1);
    cb_pop_front(3, 1);
}
