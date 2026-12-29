// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"

static inline int32_t f32_ord(uint32_t u) {
    return static_cast<int32_t>(u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7FFFFFFFu));
}

static inline uint32_t ord_f32(int32_t k) {
    return static_cast<uint32_t>(k) ^ (static_cast<uint32_t>(k >> 31) & 0x7FFFFFFFu);
}

static inline void fill_row_tile(uint32_t *dst, const uint32_t vals[8]) {
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t v = vals[r];
        uint32_t *__restrict__ d0 = dst + r * 16u;
        uint32_t *__restrict__ d1 = dst + 256u + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = v;
            d1[c] = v;
        }
    }
}

static inline void fill_col0_tile(uint32_t *dst, const uint32_t vals[8]) {
    for (uint32_t r = 0; r < 8u; ++r) {
        dst[r * 16u] = vals[r];
    }
}

void kernel_main() {
    constexpr uint32_t IS_PRIMARY = get_compile_time_arg_val(0);
    constexpr uint32_t N_WIN = get_compile_time_arg_val(1);
    constexpr uint32_t N_COMP = get_compile_time_arg_val(2);
    constexpr uint32_t RATIO = get_compile_time_arg_val(3);
    constexpr uint32_t COMP_BLK_OFF = get_compile_time_arg_val(4);
    constexpr uint32_t WIN_ROOT = get_compile_time_arg_val(5);
    constexpr uint32_t N_TOT = N_WIN + N_COMP;

    constexpr auto a_meta = TensorAccessorArgs<6>();
    constexpr auto a_sink = TensorAccessorArgs<a_meta.next_compile_time_args_offset()>();
    constexpr auto a_out = TensorAccessorArgs<a_sink.next_compile_time_args_offset()>();

    const uint32_t meta_addr = get_arg_val<uint32_t>(0);
    const uint32_t sink_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t q_idx = get_arg_val<uint32_t>(3);
    const uint32_t pool_addr = get_arg_val<uint32_t>(4);
    const uint32_t peer_xy = get_arg_val<uint32_t>(5); // Primary: Partner xy; Partner: Primary xy!
    const uint32_t sem_win = get_arg_val<uint32_t>(6);
    const uint32_t sem_ml = get_arg_val<uint32_t>(7);
    const uint32_t sem_sc = get_arg_val<uint32_t>(8);
    const uint32_t sem_o1 = get_arg_val<uint32_t>(9);
    const uint32_t o1_l1_addr = get_arg_val<uint32_t>(10); // Sharded L1 CB 25 (32 KB BF16) on Primary!

    const uint32_t px = peer_xy & 255u;
    const uint32_t py = peer_xy >> 8;

    // Split-KV scalar handoff region inside Primary's b.pool (and Partner's b.pool[0..31] for scale_1!):
    constexpr uint32_t MERGE_ML1_OFF = 286720u + 65536u; // 64 B: m1[8] + l1[8]
    constexpr uint32_t PARTNER_SC1 = 614400u;            // 32 B inside Partner's b.pool!

    const auto meta_acc = TensorAccessor(a_meta, meta_addr, 32);
    const auto sink_acc = TensorAccessor(a_sink, sink_addr, 4096);
    const auto out_acc = TensorAccessor(a_out, out_addr, 2048);

    cb_reserve_back(2, 1);
    const uint32_t scratch = get_write_ptr(2);
    noc_async_read(get_noc_addr(q_idx, meta_acc), scratch, 32);
    if constexpr (IS_PRIMARY == 1u) {
        noc_async_read(get_noc_addr(q_idx, sink_acc), scratch + 32u, 4096);
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    // Root cores (WIN_ROOT=1, q=0..3): forward each tilized 32 KB window block to its 7 sibling slots!
    if constexpr (IS_PRIMARY == 1u && N_WIN > 0u && WIN_ROOT == 1u) {
        uint32_t sib_xy[7];
        for (uint32_t s = 0; s < 7u; ++s)
            sib_xy[s] = get_arg_val<uint32_t>(10u + s);
        for (uint32_t b = 0; b < N_WIN; ++b) {
            cb_wait_front(1, (b + 1u) * 16u);
            const uint32_t off = b * 32768u;
            const uint32_t src = pool_addr + off;
            for (uint32_t s = 0; s < 7u; ++s) {
                const uint32_t sx = sib_xy[s] & 255u, sy = sib_xy[s] >> 8;
                noc_async_write(src, get_noc_addr(sx, sy, pool_addr + off), 32768u);
            }
            noc_async_write_barrier();
            for (uint32_t s = 0; s < 7u; ++s) {
                const uint32_t sx = sib_xy[s] & 255u, sy = sib_xy[s] >> 8;
                noc_semaphore_inc(get_noc_addr(sx, sy, sem_win), 1);
            }
        }
        noc_async_atomic_barrier();
    }

    const auto *__restrict__ meta = reinterpret_cast<const uint32_t *>(scratch);
    const uint32_t hist_len = meta[0];
    const uint32_t n_tree = meta[1];
    const uint32_t ancestor_mask = meta[2];
    const uint32_t base_pos = meta[7];
    uint32_t comp_visible = 0u;
    if constexpr (RATIO > 0u) {
        uint32_t c_raw = base_pos / RATIO;
        comp_visible = (c_raw < 512u) ? c_raw : 512u;
    }

    if constexpr (IS_PRIMARY == 0u) {
        const uint32_t start_tok = COMP_BLK_OFF * 32u;
        const uint32_t active = (comp_visible > start_tok) ? 1u : 0u;
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, active);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, active);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, active);
        if (!active) {
            auto *ml = reinterpret_cast<uint32_t *>(scratch + 64u);
            for (uint32_t r = 0; r < 8u; ++r) {
                ml[r] = 0xf1a00000u;
                ml[8u + r] = 0x00000000u;
            }
            asm volatile("" ::: "memory");
            noc_async_write(scratch + 64u, get_noc_addr(px, py, pool_addr + MERGE_ML1_OFF), 64u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, sem_ml), 1);
            // Wait for Primary's sem_sc acknowledgement and zero O_1!
            auto *sc_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_sc);
            noc_semaphore_wait(sc_sem, 1);
            noc_semaphore_set(sc_sem, 0);
            // Zero 8 KB buffer and write 4 x 8 KB BF16 zero O_1 straight to Primary's CB 25 -> signal sem_o1!
            auto *zp = reinterpret_cast<uint32_t *>(pool_addr + PARTNER_SC1 + 64u);
            for (uint32_t z = 0; z < 2048u; ++z)
                zp[z] = 0u;
            asm volatile("" ::: "memory");
            for (uint32_t j = 0; j < 16u; j += 4u) {
                noc_async_write(pool_addr + PARTNER_SC1 + 64u, get_noc_addr(px, py, o1_l1_addr + j * 2048u), 8192u);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, sem_o1), 1);
            noc_async_atomic_barrier();
            cb_push_back(2, 1);
            cb_pop_front(2, 1);
            return;
        }
    }

    int32_t rmax[8];
    uint32_t sink_val[8];
    if constexpr (IS_PRIMARY == 1u) {
        const auto *__restrict__ sink_raw = reinterpret_cast<const uint32_t *>(scratch + 32u);
        for (uint32_t r = 0; r < 8u; ++r) {
            uint32_t sv = sink_raw[r * 16u];
            sink_val[r] = sv;
            rmax[r] = f32_ord(sv);
        }
    } else {
        for (uint32_t r = 0; r < 8u; ++r) {
            sink_val[r] = 0xce6e6b28u;
            rmax[r] = f32_ord(0xf1a00000u);
        }
    }

    uint32_t t = 0u;
    while (t < N_TOT) {
        const uint32_t grp = (t + 4u <= N_TOT) ? 4u : (N_TOT - t);
        cb_wait_front(17, t + grp);
        asm volatile("" ::: "memory");
        const uint32_t base_ptr = get_read_ptr(17);

        for (uint32_t j = t; j < t + grp; ++j) {
            auto *__restrict__ fp = reinterpret_cast<uint32_t *>(base_ptr + j * 4096u);
            if constexpr (IS_PRIMARY == 1u) {
                if (j < N_WIN) {
                    const uint32_t col_base = j * 32u;
                    if (col_base + 32u > hist_len) {
                        uint32_t k0 = (hist_len > col_base) ? (hist_len - col_base) : 0u;
                        for (uint32_t k = k0; k < 32u; ++k) {
                            uint32_t abs_col = col_base + k;
                            uint32_t rel = abs_col - hist_len;
                            bool keep = (rel < n_tree) && (((ancestor_mask >> rel) & 1u) != 0u);
                            if (!keep) {
                                const uint32_t idx = (k >> 4) * 256u + (k & 15u);
#pragma GCC unroll 8
                                for (uint32_t r = 0; r < 8u; ++r)
                                    fp[idx + 16u * r] = 0xe1000000u;
                            }
                        }
                    }
                } else {
                    const uint32_t comp_j = j - N_WIN;
                    const uint32_t col_base = (COMP_BLK_OFF + comp_j) * 32u;
                    if (col_base + 32u > comp_visible) {
                        uint32_t begin = (comp_visible > col_base) ? (comp_visible - col_base) : 0u;
                        for (uint32_t k = begin; k < 32u; ++k) {
                            const uint32_t idx = (k >> 4) * 256u + (k & 15u);
#pragma GCC unroll 8
                            for (uint32_t r = 0; r < 8u; ++r)
                                fp[idx + 16u * r] = 0xe1000000u;
                        }
                    }
                }
            } else {
                const uint32_t col_base = (COMP_BLK_OFF + j) * 32u;
                if (col_base + 32u > comp_visible) {
                    uint32_t begin = (comp_visible > col_base) ? (comp_visible - col_base) : 0u;
                    for (uint32_t k = begin; k < 32u; ++k) {
                        const uint32_t idx = (k >> 4) * 256u + (k & 15u);
#pragma GCC unroll 8
                        for (uint32_t r = 0; r < 8u; ++r)
                            fp[idx + 16u * r] = 0xe1000000u;
                    }
                }
            }

            for (uint32_t r = 0; r < 8u; ++r) {
                int32_t m = rmax[r];
                const uint32_t *__restrict__ f0 = fp + r * 16u;
                const uint32_t *__restrict__ f1 = fp + 256u + r * 16u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    int32_t v0 = f32_ord(f0[c]);
                    if (v0 > m)
                        m = v0;
                    int32_t v1 = f32_ord(f1[c]);
                    if (v1 > m)
                        m = v1;
                }
                rmax[r] = m;
            }
        }
        t += grp;
    }

    uint32_t my_m[8];
    for (uint32_t r = 0; r < 8u; ++r)
        my_m[r] = ord_f32(rmax[r]);

    cb_reserve_back(20, 2);
    auto *__restrict__ mt = reinterpret_cast<uint32_t *>(get_write_ptr(20));
    auto *__restrict__ st = reinterpret_cast<uint32_t *>(get_write_ptr(20) + 4096u);
    fill_row_tile(mt, my_m);
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t sv = sink_val[r];
        uint32_t *__restrict__ s0 = st + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c)
            s0[c] = (c == 0u) ? sv : 0xce6e6b28u;
    }
    asm volatile("" ::: "memory");
    cb_push_back(20, 2);

    // Wait for CB 23 (local-only: inv_sum_col0; Split-KV: raw l_0 or l_1 col0!)
    cb_wait_front(23, 1);
    asm volatile("" ::: "memory");
    const auto *__restrict__ s23 = reinterpret_cast<const uint32_t *>(get_read_ptr(23));
    uint32_t my_val[8];
    for (uint32_t r = 0; r < 8u; ++r)
        my_val[r] = s23[r * 16u];
    cb_pop_front(23, 1);

    if constexpr (IS_PRIMARY == 1u && N_COMP > 0u) {
        // Pre-AV 64B exchange: wait Partner's (m_1, l_1) -> pack ONLY col 0 into CB 26 -> get (scale_0, scale_1)!
        auto *sp_ml = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_ml);
        noc_semaphore_wait(sp_ml, 1);
        noc_semaphore_set(sp_ml, 0);
        asm volatile("" ::: "memory");

        const auto *__restrict__ ml1 = reinterpret_cast<const uint32_t *>(pool_addr + MERGE_ML1_OFF);
        uint32_t p_m1[8], p_l1[8];
        for (uint32_t r = 0; r < 8u; ++r) {
            p_m1[r] = ml1[r];
            p_l1[r] = ml1[8u + r];
        }

        cb_reserve_back(26, 4);
        const uint32_t cb26 = get_write_ptr(26);
        fill_col0_tile(reinterpret_cast<uint32_t *>(cb26 + 0u * 4096u), my_m);
        fill_col0_tile(reinterpret_cast<uint32_t *>(cb26 + 1u * 4096u), p_m1);
        fill_col0_tile(reinterpret_cast<uint32_t *>(cb26 + 2u * 4096u), my_val);
        fill_col0_tile(reinterpret_cast<uint32_t *>(cb26 + 3u * 4096u), p_l1);
        asm volatile("" ::: "memory");
        cb_push_back(26, 4);

        cb_wait_front(28, 2);
        asm volatile("" ::: "memory");
        const auto *__restrict__ sc0_src = reinterpret_cast<const uint32_t *>(get_read_ptr(28));
        const auto *__restrict__ sc1_src = reinterpret_cast<const uint32_t *>(get_read_ptr(28) + 4096u);
        uint32_t sc0[8];
        auto *__restrict__ sc1_buf = reinterpret_cast<uint32_t *>(scratch + 64u);
        for (uint32_t r = 0; r < 8u; ++r) {
            sc0[r] = sc0_src[r * 16u];
            sc1_buf[r] = sc1_src[r * 16u];
        }
        cb_pop_front(28, 2);

        // Immediately fire 32 B scale_1 to Partner so Partner launches Pass 2B + AV in parallel!
        asm volatile("" ::: "memory");
        noc_async_write(scratch + 64u, get_noc_addr(px, py, pool_addr + PARTNER_SC1), 32u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(px, py, sem_sc), 1);

        // Broadcast scale_0 -> CB 24 for Primary Pass 2B!
        cb_reserve_back(24, 1);
        fill_row_tile(reinterpret_cast<uint32_t *>(get_write_ptr(24)), sc0);
        asm volatile("" ::: "memory");
        cb_push_back(24, 1);
        noc_async_atomic_barrier();

        // Wait for Partner's pre-scaled BF16 O_1 (already landed ZERO-COPY inside Primary's CB 25!)
        auto *sp_o1 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_o1);
        noc_semaphore_wait(sp_o1, 1);
        noc_semaphore_set(sp_o1, 0);
        cb_reserve_back(25, 16);
        cb_push_back(25, 16);

        for (uint32_t j = 0; j < 16u; j += 4u) {
            cb_wait_front(16, 4);
            const uint32_t src = get_read_ptr(16);
            for (uint32_t v = 0; v < 4u; ++v) {
                noc_async_write(src + v * 2048u, get_noc_addr(q_idx * 16u + j + v, out_acc), 2048);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 4);
        }
    } else if constexpr (IS_PRIMARY == 1u) {
        // Local-only (r == 0): broadcast inv_sum -> CB 24, write BF16 O -> DRAM!
        cb_reserve_back(24, 1);
        fill_row_tile(reinterpret_cast<uint32_t *>(get_write_ptr(24)), my_val);
        asm volatile("" ::: "memory");
        cb_push_back(24, 1);

        for (uint32_t j = 0; j < 16u; j += 4u) {
            cb_wait_front(16, 4);
            const uint32_t src = get_read_ptr(16);
            for (uint32_t v = 0; v < 4u; ++v) {
                noc_async_write(src + v * 2048u, get_noc_addr(q_idx * 16u + j + v, out_acc), 2048);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 4);
        }
    } else {
        // Partner: send 64 B (m_1, l_1) -> wait 32 B scale_1 -> broadcast scale_1 -> CB 24 -> stream O_1 -> signal
        // sem_o1!
        auto *ml = reinterpret_cast<uint32_t *>(scratch + 64u);
        for (uint32_t r = 0; r < 8u; ++r) {
            ml[r] = my_m[r];
            ml[8u + r] = my_val[r];
        }
        asm volatile("" ::: "memory");
        noc_async_write(scratch + 64u, get_noc_addr(px, py, pool_addr + MERGE_ML1_OFF), 64u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(px, py, sem_ml), 1);

        auto *sp_sc = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_sc);
        noc_semaphore_wait(sp_sc, 1);
        noc_semaphore_set(sp_sc, 0);
        asm volatile("" ::: "memory");

        const auto *__restrict__ sc1_in = reinterpret_cast<const uint32_t *>(pool_addr + PARTNER_SC1);
        uint32_t sc1[8];
        for (uint32_t r = 0; r < 8u; ++r)
            sc1[r] = sc1_in[r];

        cb_reserve_back(24, 1);
        fill_row_tile(reinterpret_cast<uint32_t *>(get_write_ptr(24)), sc1);
        asm volatile("" ::: "memory");
        cb_push_back(24, 1);

        for (uint32_t j = 0; j < 16u; j += 4u) {
            cb_wait_front(16, 4);
            noc_async_write(get_read_ptr(16), get_noc_addr(px, py, o1_l1_addr + j * 2048u), 8192u);
            noc_async_write_barrier();
            cb_pop_front(16, 4);
        }
        noc_semaphore_inc(get_noc_addr(px, py, sem_o1), 1);
        noc_async_atomic_barrier();
    }

    cb_push_back(2, 1);
    cb_pop_front(2, 1);
}
