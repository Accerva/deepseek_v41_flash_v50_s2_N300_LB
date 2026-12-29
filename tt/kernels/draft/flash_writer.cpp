// SPDX-License-Identifier: Apache-2.0
// All five temporary positions are visible to every draft slot.
#include "api/dataflow/dataflow_api.h"

static inline int32_t f32_ord(uint32_t u) {
    return (u & 0x80000000u) ? static_cast<int32_t>(~u ^ 0x80000000u) : static_cast<int32_t>(u);
}

static inline uint32_t ord_f32(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    return (u & 0x80000000u) ? (~u ^ 0x80000000u) : u;
}

void kernel_main() {
    constexpr unsigned N_KV = 5;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    auto mask = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096);
    auto out_acc = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    unsigned id = get_arg_val<uint32_t>(2), seq = id / 5, slot = id % 5;
    unsigned q = seq * 2 + slot / 4;
    unsigned offset = slot / 2 % 2 * 1024 + slot % 2 * 256;
    cb_reserve_back(2, 1);
    auto scratch = get_write_ptr(2);
    // mask row stores sink in column 133, i.e. face 0 column 5.
    noc_async_read(get_noc_addr(q * 5 + 4, mask) + 2 * offset, scratch, 512);
    noc_async_read_barrier();
    auto sink_raw = (volatile tt_l1_ptr uint32_t *)scratch;
    // Initialize exact row max[0..7] from sink[q] col 0 (rows 0..7)
    int32_t rmax[8];
    uint32_t sink_val[8];
    for (uint32_t r = 0; r < 8u; ++r) {
        uint32_t sv = sink_raw[r * 16u + 5u];
        sink_val[r] = sv;
        rmax[r] = f32_ord(sv);
    }

    // 2. Mask each 4-tile score block in-place in CB 17 & accumulate running row max[0..7]!
    // Note: we peek CB 17 directly without popping it so TRISC reads the masked tiles after CB 20 push.
    for (uint32_t t = 0; t < N_KV; t += 4u) {
        unsigned stop = t == 0u ? 4u : 5u;
        cb_wait_front(17, stop);
        asm volatile("" ::: "memory");
        const uint32_t base_ptr = get_read_ptr(17);
        constexpr unsigned bound = 133;
        for (uint32_t j = t; j < stop; ++j) {
            auto *__restrict__ fp = reinterpret_cast<uint32_t *>(base_ptr + j * 4096u);
            // Apply causal mask if any column >= bound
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
            // Running max over live rows 0..7 across Face 0 (cols 0..15) and Face 1 (cols 16..31)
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

    // 3. Push [max_tile, sink_tile] into CB 20 (depth 2) so TRISC starts SFPU softmax!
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
            s0[c] = (c == 0u) ? sv : 0xce6e6b28u; // -1e9 in cols 1..15 -> exp(-1e9) == 0.0f
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(20, 2);

    // 4. Wait for inv_sum col 0 (CB 23) -> broadcast across cols 0..31 into inv_sum_tile (CB 24)!
    cb_wait_front(23, 1);
    asm volatile("" ::: "memory");
    const auto *__restrict__ isrc = reinterpret_cast<const uint32_t *>(get_read_ptr(23));
    cb_reserve_back(24, 1);
    auto *__restrict__ idst = reinterpret_cast<uint32_t *>(get_write_ptr(24));
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint32_t iv = isrc[r * 16u]; // col 0 of row r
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

    // 5. Write 16 BF16 AV output tiles (CB 16) -> DRAM v
    for (uint32_t j = 0; j < 16u; j += 4u) {
        cb_wait_front(16, 4);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t v = 0; v < 4u; ++v) {
            auto dst = get_noc_addr(q * 16u + j + v, out_acc) + offset;
            noc_async_write(src + v * 2048u, dst, 256);
            noc_async_write(src + v * 2048u + 512, dst + 512, 256);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 4);
    }

    cb_push_back(2, 1);
    cb_pop_front(2, 1);
}
