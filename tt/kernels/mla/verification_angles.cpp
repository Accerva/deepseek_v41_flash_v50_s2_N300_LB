// SPDX-License-Identifier: Apache-2.0
// Reads per-query `tree_meta[q]` (32 B: [hist_len, n_tree, anc_mask, comp_vis, depth, seq, slot, base_pos])
// so every tree node q gets EXACT RoPE position `base_pos + depth` (root branches at depth 1 share depth=1 RoPE!).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0); // 32
    constexpr auto a = TensorAccessorArgs<1>();
    const auto tmeta = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    const auto chip = TensorAccessor(a, get_arg_val<uint32_t>(1), 32);
    const auto meta = TensorAccessor(a, get_arg_val<uint32_t>(2), 32);
    const auto pair = TensorAccessor(a, get_arg_val<uint32_t>(11), 2048);
    const uint32_t core = get_arg_val<uint32_t>(12);

    cb_reserve_back(0, 1);
    const uint32_t p = get_write_ptr(0);
    auto *w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p);

    const uint32_t q_id = core % n;
    noc_async_read(get_noc_addr(q_id, tmeta), p, 32);
    if (!core) {
        // Also read chip id + first 4 sequences' base_pos (slots 0..3) to update chip_pos
        noc_async_read(get_noc_addr(0, chip), p + 32u, 32);
        for (uint32_t s = 0; s < 4u; ++s) {
            noc_async_read(get_noc_addr(s, tmeta), p + 64u + s * 32u, 32);
        }
    }
    noc_async_read_barrier();

    const uint32_t depth = w32[4];
    const uint32_t base_pos = w32[7];
    const uint32_t t = (base_pos >= 4096u) ? (base_pos - 4096u + depth) : 128u;

    if (!core) {
        const uint32_t my_chip = w32[8] & 7u;
        const uint32_t my_seq = my_chip & 3u;
        w32[8] = w32[16u + my_seq * 8u + 7u]; // base_pos of sequence (chip % 4)
        noc_async_write(p + 32u, get_noc_addr(0, meta), 32);
        noc_async_write_barrier();
    }

    for (uint32_t q = core; q < n * 4u; q += 64u) {
        const uint32_t v = q / n;
        const uint32_t out = (q % n) * 4u + v;
        for (uint32_t j = 0; j < 4u; ++j) {
            auto src = TensorAccessor(a, get_arg_val<uint32_t>(3u + j), 2048);
            noc_async_read(get_noc_addr(t * 4u + v, src), p + 2048u * j, 2048);
            if (j == 2u) {
                noc_async_read(get_noc_addr((t & ~1u) * 4u + v, src), p + 8192u, 2048);
            }
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < 4u; ++j) {
            auto dst = TensorAccessor(a, get_arg_val<uint32_t>(7u + j), 2048);
            noc_async_write(p + 2048u * j, get_noc_addr(out, dst), 2048);
        }
        noc_async_write(p + 8192u, get_noc_addr(out, pair), 2048);
        noc_async_write_barrier();
    }
}
