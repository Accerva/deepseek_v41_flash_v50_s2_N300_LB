// SPDX-License-Identifier: Apache-2.0
// Reads per-query `tree_meta[q]` (32 B: [hist_len, n_tree, anc_mask, comp_vis, depth, seq, slot, base_pos]).
//   - Sliding-window KV (ratio==0): writes node `slot` (0..7) into `row.win[seq, (base_pos + slot) % cap]`!
//   - Compressed KV (ratio==1,2): writes trunk nodes (`slot == depth`) into `row.comp[seq, (base_pos + depth)/ratio]`!
//   - Index queries (H==32): writes tiled index queries directly to `q_idx`.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t D = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t ratio = get_compile_time_arg_val(2);
    constexpr uint32_t cap = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();

    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(2), H == 32 ? 2048 : 2 * D);
    const auto tmeta = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    const uint32_t q = get_arg_val<uint32_t>(4);
    const uint32_t row = (q % 32u) / 16u * 1024u + (q % 16u) * 32u;

    cb_reserve_back(2, 1);
    const uint32_t p = get_write_ptr(2);
    noc_async_read(get_noc_addr(q, tmeta), p, 32);
    cb_reserve_back(0, 2);
    cb_reserve_back(1, 4);
    for (uint32_t v = 0; v < 4u; ++v) {
        noc_async_read(get_noc_addr(q * 4u + v, w), get_write_ptr(1) + 2048u * v, 2048);
    }
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t off = (q / 32u * H + h) * (D / 32u);
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t dst = get_write_ptr(0) + 2048u * j + (h / 16u) * 1024u + (h % 16u) * 32u;
            const uint64_t src = get_noc_addr(off + D / 32u - 2u + j, x) + row;
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512u, dst + 512u, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1, 4);
    cb_push_back(0, 2);

    const auto *m = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(p);
    const uint32_t depth = m[4];
    const uint32_t seq = m[5] & 0xFFFFu;
    const uint32_t node = m[6];
    const uint32_t base_pos = m[7];

    uint32_t dest_slot = 0xffffffffu;
    bool do_write = false;
    if constexpr (ratio == 0u) {
        // Sliding window: all 8 tree nodes land in 8 distinct consecutive slots (base_pos + node) % cap!
        dest_slot = (base_pos + node) % cap;
        do_write = true;
    } else if constexpr (ratio == 3u) {
        // Key staging buffer: write at [seq, node]
        dest_slot = node;
        do_write = (node < cap);
    } else {
        // Compressed KV (ratio 1 or 2):
        //   - Trunk nodes (`node == depth`): write directly into `row.comp[seq, (base_pos + depth) / ratio]`.
        //   - Non-trunk branch nodes (`node < 8`): stage into reserved tail slots `cap - 8 + node`
        //     so `compact_trace` copies the accepted branch's exact compressed KV into `(base_pos + depth) / ratio`!
        const uint32_t t = base_pos + depth;
        if (node == depth) {
            do_write = (ratio != 2u || (t & 1u));
            dest_slot = t / ratio;
        } else if (node < 8u) {
            do_write = (ratio != 2u || (t & 1u));
            dest_slot = cap - 8u + node;
        }
    }

    auto *hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p);
    hdr[0] = do_write ? dest_slot : 0xffffffffu;
    hdr[1] = seq;

    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t j = 0; j < D / 32u - 2u; ++j) {
            const uint64_t src = get_noc_addr((q / 32u * H + h) * (D / 32u) + j, x) + row;
            const uint32_t dst = p + 32u + (H == 1u ? 64u * j : j * 2048u + (h / 16u) * 1024u + (h % 16u) * 32u);
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512u, dst + (H == 1u ? 32u : 512u), 32);
        }
    }
    noc_async_read_barrier();
    if constexpr (H == 32u) {
        noc_async_write(p + 32u, get_noc_addr(q * 4u, y), 2048);
        noc_async_write(p + 2080u, get_noc_addr(q * 4u + 1u, y), 2048);
    } else if (do_write) {
        noc_async_write(p + 32u, get_noc_addr(seq * cap + dest_slot, y), 2u * D - 128u);
    }
    noc_async_write_barrier();
    cb_push_back(2, 1);
}
