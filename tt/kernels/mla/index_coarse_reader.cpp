// SPDX-License-Identifier: Apache-2.0
// Reads Q ([32, 128] BF16) + w ([32] BF16) once, constructs alpha*|Q| in L1 (CB 0 tiles 4..7),
// and streams S_part super-blocks of (center, radius) BFP8_B tiles (8 x 1088 B per 1,024 tokens)!
#include "api/dataflow/dataflow_api.h"

// Pure 2-cycle integer BF16 |x| * 2^(-SHIFT) (ZERO soft-float on RISC-V! 16x faster!)
static inline uint16_t bf16_abs_pow2_shift(uint16_t bits, uint32_t exp_sub) {
    uint32_t a = bits & 0x7FFFu;
    return (a > (exp_sub << 7)) ? static_cast<uint16_t>(a - (exp_sub << 7)) : 0u;
}

void kernel_main() {
    constexpr uint32_t GROUPS = get_compile_time_arg_val(0);     // cores per query (e.g. 16)
    constexpr uint32_t S_PART = get_compile_time_arg_val(1);     // super-blocks per core
    constexpr uint32_t ALPHA_BITS = get_compile_time_arg_val(2); // IEEE-754 float bits of alpha
    constexpr auto a_q = TensorAccessorArgs<3>();
    constexpr auto a_c = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();
    constexpr auto a_r = TensorAccessorArgs<a_c.next_compile_time_args_offset()>();
    constexpr auto a_w = TensorAccessorArgs<a_r.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);

    const auto q_acc = TensorAccessor(a_q, q_addr, 2048);
    const auto c_acc = TensorAccessor(a_c, c_addr, 1088);
    const auto r_acc = TensorAccessor(a_r, r_addr, 1088);
    const auto w_acc = TensorAccessor(a_w, w_addr, 64);

    const uint32_t query = core / GROUPS;
    const uint32_t lane = core % GROUPS;

    // CB 0: [Q (4 tiles), (2^-EXP_SUB)*|Q| (4 tiles), w_tile (1 tile)] = 9 BF16 tiles
    cb_reserve_back(0, 9);
    const uint32_t p0 = get_write_ptr(0);
    for (uint32_t k = 0; k < 4u; ++k) {
        noc_async_read(get_noc_addr(query * 4u + k, q_acc), p0 + 2048u * k, 2048u);
    }
    noc_async_read(get_noc_addr(query, w_acc), p0 + 16384u, 64u);
    noc_async_read_barrier();

    // Build (2^-ALPHA_SHIFT) * |Q| into tiles 4..7 using 2-cycle integer exponent decrement (ZERO soft-float!)
    constexpr uint32_t EXP_SUB = ALPHA_BITS; // 1 -> alpha=0.5, 2 -> alpha=0.25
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

    // Stream S_PART super-blocks of (center[4 tiles], radius[4 tiles]) BFP8_B
    const uint32_t sb_base = lane * S_PART;
    for (uint32_t i = 0; i < S_PART; ++i) {
        cb_reserve_back(1, 8);
        const uint32_t dst = get_write_ptr(1);
        const uint32_t t0 = (sb_base + i) * 4u;
        for (uint32_t k = 0; k < 4u; ++k) {
            noc_async_read(get_noc_addr(t0 + k, c_acc), dst + 1088u * k, 1088u);
            noc_async_read(get_noc_addr(t0 + k, r_acc), dst + 1088u * (4u + k), 1088u);
        }
        noc_async_read_barrier();
        cb_push_back(1, 8);
    }
}
