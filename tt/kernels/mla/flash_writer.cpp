// SPDX-License-Identifier: Apache-2.0
// Computes `comp_visible = (RATIO == 0) ? 0 : min(512, base_pos / RATIO)` directly from `meta[7] = base_pos`,
// eliminating 2 out of 3 per-step tree_meta H2D transfers (1 single 1 KB H2D shared across all 40 layers!).
#include "api/dataflow/dataflow_api.h"

static inline int32_t f32_ord(uint32_t u) {
    return (u & 0x80000000u) ? static_cast<int32_t>(~u ^ 0x80000000u) : static_cast<int32_t>(u);
}

static inline uint32_t ord_f32(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    return (u & 0x80000000u) ? (~u ^ 0x80000000u) : u;
}

void kernel_main() {
    constexpr uint32_t N_KV = get_compile_time_arg_val(0);  // 4 (local) or 20 (index)
    constexpr uint32_t RATIO = get_compile_time_arg_val(1); // 0 (local), 1 (r=1), or 2 (r=2)
    constexpr auto a_meta = TensorAccessorArgs<2>();
    constexpr auto a_sink = TensorAccessorArgs<a_meta.next_compile_time_args_offset()>();
    constexpr auto a_out = TensorAccessorArgs<a_sink.next_compile_time_args_offset()>();

    const uint32_t meta_addr = get_arg_val<uint32_t>(0);
    const uint32_t sink_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t q = get_arg_val<uint32_t>(3);

    const auto meta_acc = TensorAccessor(a_meta, meta_addr, 32);
    const auto sink_acc = TensorAccessor(a_sink, sink_addr, 4096);
    const auto out_acc = TensorAccessor(a_out, out_addr, 2048);

    cb_reserve_back(2, 1);
    const uint32_t scratch = get_write_ptr(2);
    noc_async_read(get_noc_addr(q, meta_acc), scratch, 32);
    noc_async_read(get_noc_addr(q, sink_acc), scratch + 32u, 4096);
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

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
    const auto *__restrict__ sink_raw = reinterpret_cast<const uint32_t *>(scratch + 32u);

    int32_t rmax[8];
    uint32_t sink_val[8];
    for (uint32_t r = 0; r < 8u; ++r) {
        uint32_t sv = sink_raw[r * 16u];
        sink_val[r] = sv;
        rmax[r] = f32_ord(sv);
    }

    for (uint32_t t = 0; t < N_KV; t += 4u) {
        cb_wait_front(17, t + 4u);
        asm volatile("" ::: "memory");
        const uint32_t base_ptr = get_read_ptr(17);
        for (uint32_t j = t; j < t + 4u; ++j) {
            auto *__restrict__ fp = reinterpret_cast<uint32_t *>(base_ptr + j * 4096u);
            if (t == 0u) {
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
                            for (uint32_t r = 0; r < 8u; ++r) {
                                fp[idx + 16u * r] = 0xe1000000u;
                            }
                        }
                    }
                }
            } else {
                const uint32_t bound = 128u + comp_visible;
                if (32u * (j + 1u) > bound) {
                    uint32_t begin = (bound > 32u * j) ? (bound - 32u * j) : 0u;
                    for (uint32_t k = begin; k < 32u; ++k) {
                        const uint32_t idx = (k >> 4) * 256u + (k & 15u);
#pragma GCC unroll 8
                        for (uint32_t r = 0; r < 8u; ++r) {
                            fp[idx + 16u * r] = 0xe1000000u;
                        }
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
    }

    cb_reserve_back(20, 2);
    auto *__restrict__ mt = reinterpret_cast<uint32_t *>(get_write_ptr(20));
    auto *__restrict__ st = reinterpret_cast<uint32_t *>(get_write_ptr(20) + 4096u);
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t mv = ord_f32(rmax[r]);
        const uint32_t sv = sink_val[r];
        uint32_t *__restrict__ m0 = mt + r * 16u;
        uint32_t *__restrict__ m1 = mt + 256u + r * 16u;
        uint32_t *__restrict__ s0 = st + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            m0[c] = mv;
            m1[c] = mv;
            s0[c] = (c == 0u) ? sv : 0xce6e6b28u;
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(20, 2);

    cb_wait_front(23, 1);
    asm volatile("" ::: "memory");
    const auto *__restrict__ isrc = reinterpret_cast<const uint32_t *>(get_read_ptr(23));
    cb_reserve_back(24, 1);
    auto *__restrict__ idst = reinterpret_cast<uint32_t *>(get_write_ptr(24));
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t iv = isrc[r * 16u];
        uint32_t *__restrict__ d0 = idst + r * 16u;
        uint32_t *__restrict__ d1 = idst + 256u + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            d0[c] = iv;
            d1[c] = iv;
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(24, 1);
    cb_pop_front(23, 1);

    for (uint32_t j = 0; j < 16u; j += 4u) {
        cb_wait_front(16, 4);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t v = 0; v < 4u; ++v) {
            noc_async_write(src + v * 2048u, get_noc_addr(q * 16u + j + v, out_acc), 2048);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 4);
    }

    cb_push_back(2, 1);
    cb_pop_front(2, 1);
}
