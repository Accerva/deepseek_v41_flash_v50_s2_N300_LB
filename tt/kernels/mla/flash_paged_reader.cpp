// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t IS_PRIMARY = get_compile_time_arg_val(0);   // 1 (0..31) or 0 (32..63)
    constexpr uint32_t N_WIN = get_compile_time_arg_val(1);        // 4 on Primary, 0 on Partner
    constexpr uint32_t N_COMP = get_compile_time_arg_val(2);       // 0 (local), 4 (Primary), 12 (Partner)
    constexpr uint32_t LOAD_COMP = get_compile_time_arg_val(3);    // 1 (INDEX DRAM), 0 (FOLLOWER zero-copy L1!)
    constexpr uint32_t RATIO = get_compile_time_arg_val(4);        // 0, 1, or 2
    static_assert(get_compile_time_arg_val(5) == 0);
    constexpr uint32_t COMP_BLK_OFF = get_compile_time_arg_val(6); // 0 (Primary) or 4 (Partner)
    constexpr uint32_t USE_PT = get_compile_time_arg_val(7);
    constexpr uint32_t MAX_LOG_BLKS = get_compile_time_arg_val(8);

    constexpr auto a_q = TensorAccessorArgs<9>();
    constexpr auto a_ones = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();
    constexpr auto a_meta = TensorAccessorArgs<a_ones.next_compile_time_args_offset()>();
    constexpr auto a_win = TensorAccessorArgs<a_meta.next_compile_time_args_offset()>();
    constexpr auto a_comp = TensorAccessorArgs<a_win.next_compile_time_args_offset()>();
    constexpr auto a_ids = TensorAccessorArgs<a_comp.next_compile_time_args_offset()>();
    constexpr auto a_pt = TensorAccessorArgs<a_ids.next_compile_time_args_offset()>();

    const auto q_acc = TensorAccessor(a_q, get_arg_val<uint32_t>(0), 2048);
    const auto ones_acc = TensorAccessor(a_ones, get_arg_val<uint32_t>(1), 1088);
    const auto meta_acc = TensorAccessor(a_meta, get_arg_val<uint32_t>(2), 32);
    // Pre-tilized sliding-window blocks: [4 seqs, 4 blocks, 16 tiles] = 2048 B/tile (or 32,768 B/block)!
    const auto win_acc = TensorAccessor(a_win, get_arg_val<uint32_t>(3), 2048);
    const auto comp_acc = TensorAccessor(a_comp, get_arg_val<uint32_t>(4), 9216);
    const auto ids_acc = TensorAccessor(a_ids, get_arg_val<uint32_t>(5), 64);
    const auto pt_acc = TensorAccessor(a_pt, get_arg_val<uint32_t>(6), USE_PT ? (MAX_LOG_BLKS * 4u) : 32u);
    const uint32_t q_idx = get_arg_val<uint32_t>(7);

    cb_reserve_back(7, 1);
    const uint32_t sc = get_write_ptr(7);
    const uint32_t meta_l1 = sc;
    const uint32_t ids_l1 = sc + 32u;
    const uint32_t pt_l1 = sc + 128u;

    // 1. Read Q (16 tiles, bank-staggered!), ones_col0, tree_meta, and 64B ids ALL IN PARALLEL!
    cb_reserve_back(0, 16);
    const uint32_t q_l1 = get_write_ptr(0);
    const uint32_t q_rot = q_idx & 15u;
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t u = (i + q_rot) & 15u;
        noc_async_read(get_noc_addr(q_idx * 16u + u, q_acc), q_l1 + u * 2048u, 2048);
    }
    cb_reserve_back(6, 1);
    noc_async_read(get_noc_addr(0, ones_acc), get_write_ptr(6), 1088);
    noc_async_read(get_noc_addr(q_idx, meta_acc), meta_l1, 32);
    if constexpr (N_COMP > 0u && LOAD_COMP == 1u) {
        noc_async_read(get_noc_addr(q_idx, ids_acc), ids_l1, 64);
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    cb_push_back(0, 16);
    cb_push_back(6, 1);

    const auto *__restrict__ meta = reinterpret_cast<const uint32_t *>(meta_l1);
    const uint32_t seq = meta[5] & 0xFFFFu;
    const uint32_t base_pos = meta[7];
    uint32_t comp_visible = 0u;
    if constexpr (RATIO > 0u) {
        uint32_t c_raw = base_pos / RATIO;
        comp_visible = (c_raw < 512u) ? c_raw : 512u;
    }

    // 2. Primary: Read 64 pre-tilized BF16 window tiles straight into CB 1 (bank-staggered across 64 L1 banks!)
    if constexpr (IS_PRIMARY == 1u && N_WIN > 0u) {
        const uint32_t dst = get_write_ptr(1);
        const uint32_t tile_base = seq * 64u;
        const uint32_t rot = (q_idx * 2u) & 15u;
        for (uint32_t b = 0; b < 4; ++b) {
            cb_reserve_back(1, b ? 32 : 16);
            noc_async_read_set_trid(1 + b);
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t t = b * 16u + ((i + rot) & 15u);
                noc_async_read(get_noc_addr(tile_base + t, win_acc), dst + t * 2048u, 2048);
            }
            if (b) {
                noc_async_read_barrier_with_trid(b);
                cb_push_back(1, 16);
            }
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
        cb_push_back(1, 16);
    }

    // 3. Compressed BFP4_B KV blocks (sharded persistent `bfp4_pool` CB 4 on BOTH Primary & Partner!)
    if constexpr (N_COMP > 0u) {
        const uint32_t comp_start_tok = COMP_BLK_OFF * 32u;
        if constexpr (IS_PRIMARY == 0u) {
            if (comp_visible <= comp_start_tok) {
                cb_push_back(7, 1);
                cb_pop_front(7, 1);
                return;
            }
        }

        uint32_t xy = 0, mirror = 0;
        if constexpr (IS_PRIMARY == 0u) {
            xy = get_arg_val<uint32_t>(8);
            mirror = get_arg_val<uint32_t>(9);
        }
        if constexpr (LOAD_COMP == 1u) {
            if constexpr (USE_PT == 1u) {
                noc_async_read(get_noc_addr(seq, pt_acc), pt_l1, MAX_LOG_BLKS * 4u);
                noc_async_read_barrier();
            }
            const auto *__restrict__ ids = reinterpret_cast<const uint32_t *>(ids_l1);
            const auto *__restrict__ pt = reinterpret_cast<const uint32_t *>(pt_l1);
            for (uint32_t b0 = 0; b0 < N_COMP; b0 += 4u) {
                const uint32_t grp = (b0 + 4u <= N_COMP) ? 4u : (N_COMP - b0);
                cb_reserve_back(4, grp * 16u);
                const uint32_t dst_base = get_write_ptr(4);
                for (uint32_t k = 0; k < grp; ++k) {
                    const uint32_t b = b0 + k;
                    const uint32_t dst_blk = dst_base + k * 9216u;
                    if ((COMP_BLK_OFF + b) * 32u < comp_visible) {
                        uint32_t blk_id = ids[COMP_BLK_OFF + b];
                        if constexpr (USE_PT == 1u)
                            blk_id = pt[blk_id];
                        uint32_t dram_page = blk_id;
                        noc_async_read(get_noc_addr(dram_page, comp_acc), dst_blk, 9216u);
                    } else {
                        auto *zp = reinterpret_cast<uint32_t *>(dst_blk);
                        for (uint32_t z = 0; z < 2304u; ++z)
                            zp[z] = 0u;
                    }
                }
                noc_async_read_barrier();
                if (xy)
                    noc_async_write(dst_base, get_noc_addr(xy & 255, xy >> 8, mirror + b0 * 9216u), grp * 9216u);
                cb_push_back(4, grp * 16u);
            }
            if (xy)
                noc_async_write_barrier();
        } else {
            // Restore the partner lanes whose pool is used for inter-chip packets.
            cb_reserve_back(4, N_COMP * 16u);
            if (xy) {
                noc_async_read(get_noc_addr(xy & 255, xy >> 8, mirror), get_write_ptr(4), N_COMP * 9216u);
                noc_async_read_barrier();
            }
            cb_push_back(4, N_COMP * 16u);
        }
    }

    cb_push_back(7, 1);
    cb_pop_front(7, 1);
}
