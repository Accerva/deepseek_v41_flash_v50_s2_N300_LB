// SPDX-License-Identifier: Apache-2.0

//   - STAGE == 0 (L0 -> L1): scans N_IN (512 or 1024) BF16 Super-Block scores -> selects Top K_OUT (96 or 128) SB IDs!
//   - STAGE == 1 (L1 -> L2): scans N_IN (K_L0*32 = 3072 or 4096) BF16 Block scores + `parent_ids` (hot_sb)
//       -> selects Top K_OUT (896 or 1280) global 32-token block IDs!
//   - STAGE == 2 (L2 -> Top-16 Blocks for paged attention): scans K_L1 blocks x 32 fine BF16 token scores,
//       computes per-block max score across its 32 tokens -> selects Top 16 global block IDs -> `blk_ids[q, 0..15]`!
// Uses exact IEEE-754 BF16 monotonic uint16 ordering (`bf16_ord`) + 256-bin coarse radix histogram -> O(N) linear time!
#include "api/dataflow/dataflow_api.h"

static inline uint16_t bf16_ord(uint16_t u) {
    return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

void kernel_main() {
    constexpr uint32_t STAGE = get_compile_time_arg_val(0);     // 0, 1, or 2
    constexpr uint32_t N_IN = get_compile_time_arg_val(1);      // L0: n_sb; L1: k_l0*32; L2: k_l1 (blocks!)
    constexpr uint32_t K_OUT = get_compile_time_arg_val(2);     // L0: k_l0; L1: k_l1;    L2: 16
    constexpr uint32_t SRC_ROW_B = get_compile_time_arg_val(3); // bytes per query row in `src_scores`
    constexpr uint32_t PAR_ROW_B = get_compile_time_arg_val(4); // bytes per query row in `parent_ids`
    constexpr uint32_t DST_ROW_B = get_compile_time_arg_val(5); // K_OUT * 4

    constexpr auto a_src = TensorAccessorArgs<6>();
    constexpr auto a_par = TensorAccessorArgs<a_src.next_compile_time_args_offset()>();
    constexpr auto a_dst = TensorAccessorArgs<a_par.next_compile_time_args_offset()>();

    const auto src_acc = TensorAccessor(a_src, get_arg_val<uint32_t>(0), SRC_ROW_B);
    const auto par_acc = TensorAccessor(a_par, get_arg_val<uint32_t>(1), PAR_ROW_B);
    const auto dst_acc = TensorAccessor(a_dst, get_arg_val<uint32_t>(2), DST_ROW_B);
    const uint32_t q = get_arg_val<uint32_t>(3);

    cb_reserve_back(0, 1);
    const uint32_t base = get_write_ptr(0);

    // Scratch layout inside CB 0:
    //   [0 .. 511]          : 256-bin uint16 coarse histogram (top 8 bits of bf16_ord)
    //   [512 .. 1023]       : 256-bin uint16 fine histogram (low 8 bits inside boundary bin)
    //   [1024 .. 1024+4*K]  : output uint32 IDs (max 1280 * 4 = 5120 B)
    //   [6144 .. 6144+PAR]  : parent_ids (max 5120 B)
    //   [11264 .. +2*N_IN]  : key_vals[N_IN] uint16 (bf16_ord of each item, max 4096 * 2 = 8192 B)
    //   [19456 .. +SRC_B]   : raw scores read buffer (STAGE 0/1: up to 8192 B; STAGE 2: streamed 4096B chunks!)
    auto *hist_hi = reinterpret_cast<uint16_t *>(base + 0u);
    auto *hist_lo = reinterpret_cast<uint16_t *>(base + 512u);
    auto *out_ids = reinterpret_cast<uint32_t *>(base + 1024u);
    auto *par_ids = reinterpret_cast<uint32_t *>(base + 6144u);
    auto *keys = reinterpret_cast<uint16_t *>(base + 11264u);
    const uint32_t raw_buf = base + 19456u;

    const auto meta = TensorAccessor(a_src, get_arg_val<uint32_t>(4), 32);
    const unsigned stride = get_arg_val<uint32_t>(5), ratio = get_arg_val<uint32_t>(6);
    noc_async_read(get_noc_addr(q, meta), base, 32);
    noc_async_read_barrier();
    auto bp = ((volatile tt_l1_ptr uint32_t *)base)[7];
    if (bp < 4096 || bp > 4208)
        bp = 4096;
    unsigned start = q * stride + stride / 2 - 4096 / ratio;
    // The local window already contains every token in the unfinished tail block.
    // Only completed blocks can enter the unmasked compressed attention path.
    unsigned end = start + (bp / ratio / 32) * 32;
    for (uint32_t b = 0; b < 256u; ++b) {
        hist_hi[b] = 0u;
        hist_lo[b] = 0u;
    }

    if constexpr (STAGE > 0u) {
        noc_async_read(get_noc_addr(q, par_acc), reinterpret_cast<uint32_t>(par_ids), PAR_ROW_B);
    }

    if constexpr (STAGE < 2u) {
        noc_async_read(get_noc_addr(q, src_acc), raw_buf, SRC_ROW_B);
        noc_async_read_barrier();
        const auto *raw = reinterpret_cast<const uint16_t *>(raw_buf);
        for (uint32_t i = 0; i < N_IN; ++i) {
            unsigned at = STAGE == 0u ? i * 1024u : par_ids[i / 32] * 1024u + (i % 32) * 32u;
            const uint16_t k = at >= start && at < end ? bf16_ord(raw[i]) : 0;
            keys[i] = k;
            hist_hi[k >> 8]++;
        }
    } else {
        // STAGE 2: reduce each 32-token block's max score across its 32 BF16 tokens (streamed in 64-block = 4096B
        // chunks!)
        const uint64_t row_base = get_noc_addr(q, src_acc);
        constexpr uint32_t CHUNK_BLKS = 64u;
        for (uint32_t b0 = 0; b0 < N_IN; b0 += CHUNK_BLKS) {
            const uint32_t nb = (b0 + CHUNK_BLKS <= N_IN) ? CHUNK_BLKS : (N_IN - b0);
            noc_async_read(row_base + b0 * 64u, raw_buf, nb * 64u);
            noc_async_read_barrier();
            const auto *raw = reinterpret_cast<const uint16_t *>(raw_buf);
            for (uint32_t lb = 0; lb < nb; ++lb) {
                const uint16_t *p = raw + lb * 32u;
                uint16_t mx = 0u;
#pragma GCC unroll 8
                for (uint32_t t = 0; t < 32u; ++t) {
                    uint16_t v = bf16_ord(p[t]);
                    if (v > mx)
                        mx = v;
                }
                unsigned at = par_ids[b0 + lb] * 32u;
                if (at < start || at >= end)
                    mx = 0;
                keys[b0 + lb] = mx;
                hist_hi[mx >> 8]++;
            }
        }
    }

    // 1. Find coarse boundary bin `hi_cut` containing the K_OUT-th largest key
    uint32_t acc = 0u;
    uint32_t hi_cut = 0u;
    for (int32_t b = 255; b >= 0; --b) {
        if (acc + hist_hi[b] >= K_OUT) {
            hi_cut = static_cast<uint32_t>(b);
            break;
        }
        acc += hist_hi[b];
    }

    // 2. Refine inside boundary bin `hi_cut` using low 8 bits
    for (uint32_t i = 0; i < N_IN; ++i) {
        const uint16_t k = keys[i];
        if ((k >> 8) == hi_cut) {
            hist_lo[k & 0xFFu]++;
        }
    }
    uint32_t lo_cut = 0u;
    for (int32_t b = 255; b >= 0; --b) {
        if (acc + hist_lo[b] >= K_OUT) {
            lo_cut = static_cast<uint32_t>(b);
            break;
        }
        acc += hist_lo[b];
    }
    const uint16_t thresh = static_cast<uint16_t>((hi_cut << 8) | lo_cut);

    // 3. Emit exact K_OUT selected IDs (strictly > thresh first, then == thresh up to K_OUT)
    uint32_t out_n = 0u;
    auto emit = [&](uint32_t local_i) {
        uint32_t gid;
        if constexpr (STAGE == 0u) {
            gid = local_i;
        } else if constexpr (STAGE == 1u) {
            gid = par_ids[local_i >> 5] * 32u + (local_i & 31u);
        } else {
            gid = par_ids[local_i];
        }
        out_ids[out_n++] = gid;
    };

    for (uint32_t i = 0; i < N_IN; ++i) {
        if (keys[i] > thresh) {
            emit(i);
            if (out_n == K_OUT)
                break;
        }
    }
    if (out_n < K_OUT) {
        for (uint32_t i = 0; i < N_IN; ++i) {
            if (keys[i] == thresh) {
                emit(i);
                if (out_n == K_OUT)
                    break;
            }
        }
    }

    asm volatile("" ::: "memory");
    noc_async_write(reinterpret_cast<uint32_t>(out_ids), get_noc_addr(q, dst_acc), DST_ROW_B);
    noc_async_write_barrier();
    cb_push_back(0, 1);
    cb_pop_front(0, 1);
}
