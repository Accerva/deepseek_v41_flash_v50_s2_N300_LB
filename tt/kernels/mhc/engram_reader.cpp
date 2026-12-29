// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "common.h"

// Engram Merge Worker Reader (Cores 0..19, NCRISC):
// Reads x_state (4 FP32 tiles -> CB 0), mix_prev + perm_buf + qk_w (CB 8 scratch),
// y_moe (unpermuted by inv_perm -> CB 3), fills h_post + h_res pairs into CB 4,
// reads key[0..3] (CB 5), ones_eng (12 tiles -> CB 6), builds qk_w FP32 tiles (CB 2),
// and prefetches v_tile -> CB 3 (after y_moe is consumed).
void kernel_main() {
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(0);
    static_assert(N_ROWS == 32);

    constexpr auto a_x = TensorAccessorArgs<1>();
    constexpr auto a_y = TensorAccessorArgs<a_x.next_compile_time_args_offset()>();
    constexpr auto a_mix = TensorAccessorArgs<a_y.next_compile_time_args_offset()>();
    constexpr auto a_perm = TensorAccessorArgs<a_mix.next_compile_time_args_offset()>();
    constexpr auto a_kv = TensorAccessorArgs<a_perm.next_compile_time_args_offset()>();
    constexpr auto a_qk = TensorAccessorArgs<a_kv.next_compile_time_args_offset()>();
    constexpr auto a_ones = TensorAccessorArgs<a_qk.next_compile_time_args_offset()>();

    const uint32_t col = get_arg_val<uint32_t>(0); // 0..19
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t y_addr = get_arg_val<uint32_t>(2);
    const uint32_t mix_addr = get_arg_val<uint32_t>(3);
    const uint32_t perm_addr = get_arg_val<uint32_t>(4);
    const uint32_t kv_addr = get_arg_val<uint32_t>(5);
    const uint32_t qk_addr = get_arg_val<uint32_t>(6);
    const uint32_t ones_addr = get_arg_val<uint32_t>(7);

    const auto x_acc = TensorAccessor(a_x, x_addr, 4096);
    const auto y_acc = TensorAccessor(a_y, y_addr, 1280);
    const auto mix_acc = TensorAccessor(a_mix, mix_addr, 4096);
    const auto perm_acc = TensorAccessor(a_perm, perm_addr, 256);
    const auto kv_acc = TensorAccessor(a_kv, kv_addr, 2048);
    const auto qk_acc = TensorAccessor(a_qk, qk_addr, 2560);
    const auto ones_acc = TensorAccessor(a_ones, ones_addr, 2048);

    // Read mix_prev (4096 B), perm_buf (256 B), qk_w[0..3] (4 x 128 B = 512 B) into CB 8 scratch (4864 B)
    cb_reserve_back(8, 1);
    const uint32_t scratch = get_write_ptr(8);
    const uint32_t mix_l1 = scratch;
    const uint32_t perm_l1 = scratch + 4096u;
    const uint32_t qk_tmp = scratch + 4352u;
    noc_async_read(get_noc_addr(0, mix_acc), mix_l1, 4096);
    noc_async_read(get_noc_addr(0, perm_acc), perm_l1, 256);
    for (uint32_t h = 0; h < 4u; ++h) {
        noc_async_read(get_noc_addr(h, qk_acc) + col * 128u, qk_tmp + h * 128u, 128);
    }

    // Read x_state (4 FP32 tiles -> CB 0)
    cb_reserve_back(0, 4);
    const uint32_t x_l1 = get_write_ptr(0);
    for (uint32_t k = 0; k < 4u; ++k) {
        noc_async_read(get_noc_addr(k * 20u + col, x_acc), x_l1 + k * 4096u, 4096);
    }
    noc_async_read_barrier();
    cb_push_back(0, 4);

    // Read y_moe (BF16 RM, physical MoE order -> unpermute by inv_perm -> CB 3)
    asm volatile("" ::: "memory");
    const auto *__restrict__ inv_perm = reinterpret_cast<const uint32_t *>(perm_l1 + 128u);
    cb_reserve_back(3, 1);
    const uint32_t y_l1 = get_write_ptr(3);
    for (uint32_t r = 0; r < N_ROWS; ++r) {
        uint32_t phys = inv_perm[r];
        uint64_t src = get_noc_addr(phys, y_acc) + col * 64u;
        uint32_t dst_off = ((r >> 4) << 10) + ((r & 15u) << 5);
        noc_async_read(src, y_l1 + dst_off, 32);
        noc_async_read(src + 32u, y_l1 + dst_off + 512u, 32);
    }
    noc_async_read_barrier();
    cb_push_back(3, 1);

    //    For each output stream k = 0..3: h_post[k], then h_res[t, k] for t = 0..3.
    const auto *__restrict__ mix_ptr = reinterpret_cast<const uint32_t *>(mix_l1);
    for (uint32_t k = 0; k < 4u; ++k) {
        cb_reserve_back(4, 2);
        uint32_t p = get_write_ptr(4);
        fill_coef_pair_packed(p, p + 2048u, mix_ptr, 32u, 4u + k, N_ROWS);
        cb_push_back(4, 2);
        for (uint32_t t = 0; t < 4u; ++t) {
            cb_reserve_back(4, 2);
            uint32_t pr = get_write_ptr(4);
            fill_coef_pair_packed(pr, pr + 2048u, mix_ptr, 32u, 8u + 4u * t + k, N_ROWS);
            cb_push_back(4, 2);
        }
    }

    // Prefetch key[0..3] (kv_tile pages h*20 + col -> CB 5) and ones_eng (12 tiles -> CB 6)
    cb_reserve_back(5, 4);
    const uint32_t key_l1 = get_write_ptr(5);
    for (uint32_t h = 0; h < 4u; ++h) {
        noc_async_read(get_noc_addr(h * 20u + col, kv_acc), key_l1 + h * 2048u, 2048);
    }
    cb_reserve_back(6, 12);
    const uint32_t ones_l1 = get_write_ptr(6);
    for (uint32_t c = 0; c < 12u; ++c) {
        noc_async_read(get_noc_addr(c, ones_acc), ones_l1 + c * 2048u, 2048);
    }

    // Build 4 FP32 qk_w tiles into CB 2 (overlapped with key & ones DRAM reads)
    cb_reserve_back(2, 4);
    const uint32_t qk_cb_base = get_write_ptr(2);
    for (uint32_t h = 0; h < 4u; ++h) {
        const auto *__restrict__ qs = reinterpret_cast<const uint32_t *>(qk_tmp + h * 128u);
        auto *__restrict__ qd = reinterpret_cast<uint32_t *>(qk_cb_base + h * 4096u);
        for (uint32_t c = 0; c < 16u; ++c) {
            uint32_t v0 = qs[c];
            uint32_t v1 = qs[16u + c];
            for (uint32_t r = 0; r < 16u; ++r) {
                uint32_t off = r * 16u + c;
                qd[off] = v0;
                qd[256u + off] = v1;
                qd[512u + off] = v0;
                qd[768u + off] = v1;
            }
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(2, 4);

    noc_async_read_barrier();
    cb_push_back(5, 4);
    cb_push_back(6, 12);

    // Prefetch v_tile (kv_tile page 80 + col -> CB 3, reused once compute pops y_moe)
    cb_reserve_back(3, 1);
    const uint32_t v_l1 = get_write_ptr(3);
    noc_async_read(get_noc_addr(80u + col, kv_acc), v_l1, 2048);
    noc_async_read_barrier();
    cb_push_back(3, 1);

    cb_push_back(8, 1);
    cb_pop_front(8, 1);
}
