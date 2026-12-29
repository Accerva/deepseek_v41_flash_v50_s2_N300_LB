// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One BRISC per chip. Only 8 words leave the chip: a packed slot path
// and the final predicted token per sequence. Other tokens are in the input tree.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto pred = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    auto toks = TensorAccessor(a, get_arg_val<uint32_t>(1), 128);
    auto meta = TensorAccessor(a, get_arg_val<uint32_t>(2), 32);
    auto result = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    auto pos = TensorAccessor(a, get_arg_val<uint32_t>(4), 32);
    auto tap = TensorAccessor(a, get_arg_val<uint32_t>(5), 128);
    auto ids = TensorAccessor(a, get_arg_val<uint32_t>(6), 128);
    auto win = TensorAccessor(a, get_arg_val<uint32_t>(7), 32);
    auto c1 = TensorAccessor(a, get_arg_val<uint32_t>(8), 32);
    auto c2 = TensorAccessor(a, get_arg_val<uint32_t>(9), 32);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    for (unsigned j = 0; j < 4; j++)
        noc_async_read(get_noc_addr(j, pred), p + 32 * j, 32);
    noc_async_read(get_noc_addr(0, toks), p + 128, 128);
    for (unsigned q = 0; q < 32; q++)
        noc_async_read(get_noc_addr(q, meta), p + 256 + 32 * q, 32);
    auto words = (volatile tt_l1_ptr uint32_t *)p;
    auto tokens = words + 32, tree = words + 64, out = words + 320, next = words + 328;
    auto src = words + 336, row = src + 32, angle = row + 32, maps = angle + 32;
    for (unsigned j = 0; j < 96; j++) {
        src[j] = ~0u;
        maps[j] = 0;
    }
    noc_async_read_barrier();
    unsigned idx = 0;
    for (unsigned s = 0; s < 4; s++) {
        const auto start = tree[8 * s + 7];
        unsigned path = 0, slot = 0, n = 0, bonus = 0;
        auto pair = [&](unsigned kind, unsigned x, unsigned y) {
            auto v = maps + kind * 32 + s * 8;
            unsigned k = v[0];
            if (k < 3) {
                v[1 + 2 * k] = x;
                v[2 + 2 * k] = y;
            }
            v[0] = k + 1;
        };
        for (; n < 8;) {
            unsigned q = slot * 4 + s;
            path |= slot << (3 * n);
            src[idx] = q;
            row[idx] = s * 128 + (start + n) % 128;
            angle[idx++] = (start >= 3968 ? start - 3968 : 0) + n;
            if (slot != n) {
                pair(0, (start + slot) % 136, (start + n) % 136);
                {
                    pair(1, 4224 - 8 + slot, start + n);
                    if ((start + n) & 1u)
                        pair(2, 2112 - 8 + slot, (start + n) / 2);
                }
            }
            n++;
            bonus = words[q];
            unsigned child = slot + 1;
            for (; child < 8; child++) {
                unsigned v = 4 * child + s;
                if ((tree[v * 8 + 5] >> 16) == q && tokens[v] == bonus)
                    break;
            }
            if (child >= 8)
                break;
            slot = child;
        }
        next[s] = start + n;
        next[4 + s] = start + n;
        out[2 * s] = path | (n << 24);
        out[2 * s + 1] = bonus;
    }
    noc_async_write(p + 1280, get_noc_addr(0, result), 32);
    noc_async_write(p + 1312, get_noc_addr(0, pos), 32);
    noc_async_write(p + 1344, get_noc_addr(0, tap), 128);
    noc_async_write(p + 1472, get_noc_addr(0, ids), 128);
    noc_async_write(p + 1600, get_noc_addr(1, ids), 128);
    for (unsigned s = 0; s < 4; s++) {
        noc_async_write(p + 1728 + s * 32, get_noc_addr(s, win), 32);
        noc_async_write(p + 1856 + s * 32, get_noc_addr(s, c1), 32);
        noc_async_write(p + 1984 + s * 32, get_noc_addr(s, c2), 32);
    }
    noc_async_write_barrier();
}
