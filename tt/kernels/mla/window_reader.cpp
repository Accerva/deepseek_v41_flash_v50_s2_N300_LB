// SPDX-License-Identifier: Apache-2.0
// Feeds exact `[hist_len committed window | n_tree=8 speculative tree nodes | Top-512 comp KV]`

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t B_UNUSED = get_compile_time_arg_val(0);
    constexpr uint32_t ring = get_compile_time_arg_val(1);
    constexpr uint32_t r = get_compile_time_arg_val(2);
    constexpr uint32_t cap = get_compile_time_arg_val(3);
    constexpr uint32_t width = r ? 640u : 128u;
    constexpr auto a = TensorAccessorArgs<4>();
    (void)B_UNUSED;

    const auto tmeta = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    const auto win = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    const auto comp = TensorAccessor(a, get_arg_val<uint32_t>(2), 1024);
    const auto idx = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
    // arg 4 = mask_dummy (unused, flash_attn_tree_w masks in L1!)
    const uint32_t q = get_arg_val<uint32_t>(5);

    cb_reserve_back(2, 1);
    const uint32_t p = get_write_ptr(2);
    noc_async_read(get_noc_addr(q, tmeta), p, 32);
    noc_async_read_barrier();

    const auto *m = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(p);
    const uint32_t hist_len = m[0];      // committed sliding-window length (e.g. 120)
    const uint32_t n_tree = m[1];        // 8 (for B16C8) or 4 (for B32C4)
    const uint32_t comp_vis = m[3];      // valid compressed KV entries (<= 512)
    const uint32_t seq = m[5] & 0xFFFFu; // local sequence index (0..3 for B16C8)
    const uint32_t base_pos = m[7];      // committed position of anchor

    uint32_t num = 0u;
    if constexpr (r > 0u) {
        num = base_pos / r;
    }
    const auto *ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(p + 32u);
    const uint32_t zero = p + 4096u;
    if (cap && num > 512u) {
        noc_async_read(get_noc_addr(q, idx), p + 32u, 2048);
    }
    if (hist_len + n_tree < 128u || (cap && comp_vis < 512u)) {
        for (uint32_t j = 0; j < 256u; ++j) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(zero)[j] = 0;
        }
    }
    if (cap && num > 512u) {
        noc_async_read_barrier();
    }

    for (uint32_t lo = 0; lo < (cap ? width : 128u); lo += 32u) {
        cb_reserve_back(0, 16);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t k = lo + j;
            uint64_t addr;
            if (k < hist_len) {
                // Committed sliding window history: [base_pos - hist_len .. base_pos - 1]
                const uint32_t pos_k = base_pos - hist_len + k;
                addr = get_noc_addr(seq * ring + (pos_k % ring), win);
            } else if (k < hist_len + n_tree) {
                // Speculative tree nodes 0..n_tree-1 at [base_pos + 0 .. base_pos + n_tree - 1]
                const uint32_t u = k - hist_len;
                addr = get_noc_addr(seq * ring + ((base_pos + u) % ring), win);
            } else if (cap && k >= 128u && k < 128u + comp_vis) {
                const uint32_t t = (num > 512u) ? ids[k - 128u] : (k - 128u);
                addr = get_noc_addr(seq * cap + t, comp);
            } else {
                addr = get_noc_addr(zero);
            }
            noc_async_read(addr, dst + j * 1024u, 1024);
        }
        noc_async_read_barrier();
        cb_push_back(0, 16);
    }
}
