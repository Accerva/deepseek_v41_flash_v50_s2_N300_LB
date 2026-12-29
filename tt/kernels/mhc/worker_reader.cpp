// SPDX-License-Identifier: Apache-2.0
// CB0 aliases the persistent FP32 residual state when it is local.
#include "api/dataflow/dataflow_api.h"
#include "common.h"
#ifdef DSV_EARLY
// For B16C8 exactly 32 rows are live in the target. Pack both row faces
// in the same loop. Draft keeps its own selected path.
static inline void dsv_coef(uint32_t hi, uint32_t lo, const uint32_t *src, unsigned stride, unsigned k, unsigned rows) {
    auto *h = reinterpret_cast<uint16_t *>(hi);
    auto *l = reinterpret_cast<uint16_t *>(lo);
#pragma GCC unroll 8
    for (unsigned r = 0; r < 16; ++r) {
        uint32_t a = src[r * stride + k], b = src[(r + 16) * stride + k];
        h[16 * r] = a >> 16;
        l[16 * r] = a;
        h[512 + 16 * r] = b >> 16;
        l[512 + 16 * r] = b;
    }
    asm volatile("" ::: "memory");
}
#define fill_coef_pair_packed dsv_coef
#endif

void kernel_main() {
    constexpr uint32_t HAS_Y = get_compile_time_arg_val(0);
    constexpr uint32_t FROM_MOE = get_compile_time_arg_val(1);
    constexpr uint32_t INIT_EMBED = get_compile_time_arg_val(2);
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(3);
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(4);
    static_assert(N_ROWS == 32);
    constexpr uint32_t AVOID_BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t USE_L1_X = get_compile_time_arg_val(6);
    constexpr uint32_t USE_L1_MIX = get_compile_time_arg_val(7);
    constexpr uint32_t USE_L1_Y = get_compile_time_arg_val(8);
    constexpr uint32_t FUSE_MODE = get_compile_time_arg_val(9);
    static_assert(AVOID_BANKS == 0 && USE_L1_MIX == HAS_Y);
    static_assert(USE_L1_Y == (HAS_Y && !FROM_MOE));
    static_assert((FUSE_MODE == 0 && !USE_L1_Y) || (FUSE_MODE == 1 && USE_L1_Y) || (FUSE_MODE == 3 && FROM_MOE));
    static_assert(!FROM_MOE || HAS_Y);

    constexpr auto a_x = TensorAccessorArgs<10>();
    constexpr auto a_y = TensorAccessorArgs<a_x.next_compile_time_args_offset()>();
    constexpr auto a_mix = TensorAccessorArgs<a_y.next_compile_time_args_offset()>();
    constexpr auto a_norm = TensorAccessorArgs<a_mix.next_compile_time_args_offset()>();
    constexpr auto a_fn = TensorAccessorArgs<a_norm.next_compile_time_args_offset()>();
    constexpr auto a_perm = TensorAccessorArgs<a_fn.next_compile_time_args_offset()>();
    constexpr auto a_emb = TensorAccessorArgs<a_perm.next_compile_time_args_offset()>();
    constexpr auto a_ones = TensorAccessorArgs<a_emb.next_compile_time_args_offset()>();

    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t y_addr = get_arg_val<uint32_t>(2); // DRAM y, y_l1, or moe_fold_l1 addr
    const uint32_t mix_addr = get_arg_val<uint32_t>(3);
    const uint32_t norm_addr = get_arg_val<uint32_t>(4);
    const uint32_t fn_addr = get_arg_val<uint32_t>(5);
    const uint32_t perm_addr = get_arg_val<uint32_t>(6);
    const uint32_t emb_addr = get_arg_val<uint32_t>(7);
    const uint32_t ones_addr = get_arg_val<uint32_t>(8);
    const uint32_t fn_tile_base = get_arg_val<uint32_t>(9);
    const uint32_t norm_row = get_arg_val<uint32_t>(10);
    const uint32_t sem_y_ready = get_arg_val<uint32_t>(11);
    // The striped MoE layout supplies ten physical core coordinates in slots 12..21.

    const auto norm_acc = TensorAccessor(a_norm, norm_addr, 2560);
    const auto fn_acc = TensorAccessor(a_fn, fn_addr, 1088);
    const auto perm_acc = TensorAccessor(a_perm, perm_addr, 256);
    const auto emb_acc = TensorAccessor(a_emb, emb_addr, 1280);
    const auto ones_acc = TensorAccessor(a_ones, ones_addr, 1088);

    // Overlap parameter reads with the expert reduction.
    cb_reserve_back(8, 1);
    const uint32_t scratch = get_write_ptr(8);
    const uint32_t mix_l1 = scratch;
    const uint32_t perm_l1 = scratch + 4096u;
    const uint32_t norm_tmp = scratch + 4352u;

    cb_reserve_back(6, 2);
    const uint32_t ones_l1 = get_write_ptr(6);
    noc_async_read(get_noc_addr(0, ones_acc), ones_l1, 1088);
    noc_async_read(get_noc_addr(1, ones_acc), ones_l1 + 1088, 1088);
    noc_async_read(get_noc_addr(norm_row, norm_acc) + col * 128u, norm_tmp, 128);

    if constexpr (!INIT_EMBED && !USE_L1_MIX) {
        const auto mix_acc = TensorAccessor(a_mix, mix_addr, 4096);
        noc_async_read(get_noc_addr(0, mix_acc), mix_l1, 4096);
    }
    if constexpr (FROM_MOE) {
        noc_async_read(get_noc_addr(0, perm_acc), perm_l1, 256);
    }

    if constexpr (DO_CONTROLS) {
        cb_reserve_back(5, 8);
        const uint32_t fn_l1 = get_write_ptr(5);
        for (uint32_t k = 0; k < 4u; ++k) {
            uint32_t t0 = fn_tile_base + (k * 20u + col) * 2u;
            uint32_t t1 = t0 + 1u;
            noc_async_read(get_noc_addr(t0, fn_acc), fn_l1 + (2u * k) * 1088u, 1088);
            noc_async_read(get_noc_addr(t1, fn_acc), fn_l1 + (2u * k + 1u) * 1088u, 1088);
        }
    }

    // Load x_state (L1 or DRAM) or embed_shard
    if constexpr (INIT_EMBED) {
        cb_reserve_back(3, 1);
        const uint32_t emb_l1 = get_write_ptr(3);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint64_t src = get_noc_addr(r, emb_acc) + col * 64u;
            uint32_t dst_off = ((r >> 4) << 10) + ((r & 15u) << 5);
            noc_async_read(src, emb_l1 + dst_off, 32);
            noc_async_read(src + 32u, emb_l1 + dst_off + 512u, 32);
        }
    } else if constexpr (USE_L1_X) {
        cb_reserve_back(0, 4);
        // The previous boundary already deposited all four FP32 tiles.
    } else {
        const auto x_acc = TensorAccessor(a_x, x_addr, 4096);
        cb_reserve_back(0, 4);
        const uint32_t x_l1 = get_write_ptr(0);
        for (uint32_t k = 0; k < 4u; ++k) {
            noc_async_read(get_noc_addr(k * 20u + col, x_acc), x_l1 + k * 4096u, 4096);
        }
    }

    noc_async_read_barrier();
    cb_push_back(6, 2);
    if constexpr (DO_CONTROLS) {
        cb_push_back(5, 8);
    }
    if constexpr (INIT_EMBED) {
        cb_push_back(3, 1);
    } else {
        cb_push_back(0, 4);
    }

    // Deliver h_post before the incoming residual.
    const uint32_t *__restrict__ mix_ptr =
        USE_L1_MIX ? reinterpret_cast<const uint32_t *>(mix_addr) : reinterpret_cast<const uint32_t *>(mix_l1);
    constexpr uint32_t MIX_STRIDE = USE_L1_MIX ? 24u : 32u;

    if constexpr (HAS_Y) {
        for (uint32_t k = 0; k < 4u; ++k) {
            cb_reserve_back(4, 2);
            uint32_t p = get_write_ptr(4);
            if constexpr (USE_L1_MIX && get_compile_time_arg_val(26)) {
                fill_mix_columns(p, p + 2048u, mix_ptr, 4u + k);
            } else {
                fill_coef_pair_packed(p, p + 2048u, mix_ptr, MIX_STRIDE, 4u + k, N_ROWS);
            }
            cb_push_back(4, 2);
        }
    }

    // Gather the striped expert output, the local attention residual or the Draft rows.
    if constexpr (HAS_Y) {
        if constexpr (FUSE_MODE == 3) {
            auto *y_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_y_ready);
            noc_semaphore_wait(y_sem, 10);
            noc_semaphore_set(y_sem, 0);
            asm volatile("" ::: "memory");

            uint32_t fold_xy[10];
            for (uint32_t f = 0; f < 10u; ++f) {
                fold_xy[f] = get_arg_val<uint32_t>(12u + f);
            }
            const auto *inv_perm = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(perm_l1 + 128u);
            cb_reserve_back(3, 1);
            const uint32_t y_l1 = get_write_ptr(3);
            for (uint32_t r = 0; r < N_ROWS; ++r) {
                const uint32_t phys = inv_perm[r];
                const uint32_t lane = phys >> 3;
                const uint32_t sub = phys & 7u;
                const uint32_t dst_off = ((r >> 4) << 10) + ((r & 15u) << 5);
                // Each tile carries eight pairs of 32-byte half-faces.
                const uint32_t i = col >> 2;
                const uint32_t c_in_i = col & 3u;
                const uint32_t w = lane * 5u + i;
                const uint32_t f = w >> 1;
                const uint32_t t_base = (w & 1u) << 11;
                const uint32_t fxy = fold_xy[f];
                const uint32_t off0 = t_base + c_in_i * 512u + sub * 32u;
                noc_async_read(get_noc_addr(fxy & 255u, fxy >> 8, y_addr + off0), y_l1 + dst_off, 32);
                noc_async_read(get_noc_addr(fxy & 255u, fxy >> 8, y_addr + off0 + 256u), y_l1 + dst_off + 512u, 32);
            }
            noc_async_read_barrier();
            cb_push_back(3, 1);
        } else if constexpr (USE_L1_Y) {
            auto *y_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_y_ready);
            noc_semaphore_wait(y_sem, 1);
            noc_semaphore_set(y_sem, 0);
            cb_reserve_back(1, 1);
            noc_async_read(get_noc_addr(y_addr), get_write_ptr(1), 4096u);
            noc_async_read_barrier();
            cb_push_back(1, 1);
        } else {
            const auto y_acc = TensorAccessor(a_y, y_addr, 1280);
            const auto *inv_perm = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(perm_l1 + 128u);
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
        }
    }

    // Publish h_pre as the compute kernel consumes h_post.
    if constexpr (!INIT_EMBED) {
        for (uint32_t k = 0; k < 4u; ++k) {
            cb_reserve_back(4, 2);
            uint32_t p = get_write_ptr(4);
            if constexpr (USE_L1_MIX && get_compile_time_arg_val(26)) {
                fill_mix_columns(p, p + 2048u, mix_ptr, k);
            } else {
                fill_coef_pair_packed(p, p + 2048u, mix_ptr, MIX_STRIDE, k, N_ROWS);
            }
            cb_push_back(4, 2);
        }
    }

    // The FPU needs these values after the local and TP8 reductions.
    cb_reserve_back(2, 1);
    const auto *__restrict__ nw_src = reinterpret_cast<const uint32_t *>(norm_tmp);
    auto *__restrict__ nw_dst = reinterpret_cast<uint32_t *>(get_write_ptr(2));
    for (uint32_t c = 0; c < 16u; ++c) {
        uint32_t v0 = nw_src[c];
        uint32_t v1 = nw_src[16u + c];
#pragma GCC unroll 8
        for (uint32_t r = 0; r < 16u; ++r) {
            uint32_t off = r * 16u + c;
            nw_dst[off] = v0;
            nw_dst[256u + off] = v1;
            nw_dst[512u + off] = v0;
            nw_dst[768u + off] = v1;
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(2, 1);

    cb_push_back(8, 1);
    cb_pop_front(8, 1);
}
