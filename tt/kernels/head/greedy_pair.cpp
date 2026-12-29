// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Two RISCs divide the eight live rows in each panel. Contiguous 256 B
// reads skip padded rows. Only the argmax leaves the worker.
static inline uint32_t order(uint32_t x) {
    if ((x << 1) == 0)
        x = 0;
    return x & 0x80000000u ? ~x : x ^ 0x80000000u;
}
void kernel_main() {
    constexpr uint32_t stage = get_compile_time_arg_val(0);
    constexpr uint32_t panels = get_compile_time_arg_val(1);
    constexpr uint32_t side = get_compile_time_arg_val(2);
    constexpr auto a = TensorAccessorArgs<3>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), stage == 0 ? 4096 : 64);
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(1), stage == 2 ? 32 : 64);
    const auto core = get_arg_val<uint32_t>(2);
    if (stage != 0 && core >= panels)
        return;
    cb_reserve_back(side, 1);
    const auto p = get_write_ptr(side);
    auto x = (volatile tt_l1_ptr uint32_t *)p;
    auto win = (volatile tt_l1_ptr uint32_t *)(p + 4096);
    if constexpr (stage == 0) {
        auto load = [&](uint32_t t, uint32_t bank) {
            const auto tile = get_noc_addr(t, src);
            for (uint32_t j = 0; j < panels; j++) {
                const auto at = tile + 2048 * (j / 2) + 512 * (j % 2) + 256 * side;
                const auto part = p + 2048 * bank + j * 512;
                noc_async_read(at, part, 256);
                noc_async_read(at + 1024, part + 256, 256);
            }
        };
        load(core, 0);
        for (uint32_t k = 0; k < 8 * panels; k++)
            win[k] = 0;
        uint32_t bank = 0;
        for (uint32_t t = core; t < 505; t += 64) {
            noc_async_read_barrier();
            if (t + 64 < 505)
                load(t + 64, bank ^ 1);
            for (uint32_t b = 0; b < 4 * panels; b++) {
                const auto row = x + 512 * bank + 128 * (b / 4) + 16 * (b % 4);
                const auto slot = 8 * (b / 4) + b % 4;
                auto best = win[slot], index = win[slot + 4];
                for (uint32_t half = 0; half < 2; half++) {
#pragma GCC unroll 4
                    for (uint32_t j = 0; j < 16; j++) {
                        const auto v = order(row[64 * half + j]);
                        if (v > best) {
                            best = v;
                            index = t * 32 + 16 * half + j;
                        }
                    }
                }
                win[slot] = best;
                win[slot + 4] = index;
            }
            bank ^= 1;
        }
        for (uint32_t j = 0; j < panels; j++)
            noc_async_write(p + 4096 + j * 32, get_noc_addr(core * panels + j, dst) + 32 * side, 32);
    } else {
        constexpr uint32_t count = stage == 1 ? 64 : 8;
        constexpr uint32_t width = stage == 1 ? 4 : 8;
        for (uint32_t i = 0; i < count; i++) {
            const auto at = get_noc_addr(i * panels + core, src);
            if constexpr (stage == 1)
                noc_async_read(at + side * 32, p + 32 * i, 32);
            else
                noc_async_read(at, p + 64 * i, 64);
        }
        noc_async_read_barrier();
        for (uint32_t b = 0; b < width; b++) {
            uint32_t best = 0, index = 0;
            for (uint32_t i = 0; i < count; i++) {
                const uint32_t offset = i * 2 * width + b % 4 + 8 * (b / 4);
                const uint32_t v = x[offset], id = x[offset + 4] + (stage == 2 ? i * 16160 : 0);
                if (v > best || (v == best && id < index)) {
                    best = v;
                    index = id;
                }
            }
            if constexpr (stage == 1) {
                win[b] = best;
                win[b + 4] = index;
            } else
                win[b] = index;
        }
        noc_async_write(p + 4096, get_noc_addr(core, dst) + side * 32, 32);
    }
    noc_async_write_barrier();
}
