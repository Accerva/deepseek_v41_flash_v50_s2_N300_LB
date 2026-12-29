// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// The remote input is already expanded on cores 4 * source + lane.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<decltype(a)::next_compile_time_args_offset()>();
    auto arg = [](unsigned k) { return get_arg_val<uint32_t>(k); };
    auto own = TensorAccessor(a, arg(0), 1024);
    auto dst = TensorAccessor(b, arg(1), 2048);
    const unsigned local = arg(2), core = arg(3), base = arg(4);
    for (unsigned t = 0; t <= 5; ++t) {
        if (t < 5) {
            const unsigned id = 2 * (core + t * 64), tile = id % 160, lane = id / 160;
            cb_reserve_back(1, 2);
            const unsigned p = get_write_ptr(1);
            for (unsigned rank = 0; rank < 4; ++rank) {
                const unsigned start = p + rank * 1024;
                if (rank == local) {
                    for (unsigned chip = 0; chip < 8; ++chip) {
                        const auto addr = get_noc_addr(80 * lane + 10 * chip + tile / 16, own);
                        noc_async_read(addr + (tile % 16) * 64, start + chip * 128, 128);
                    }
                } else {
                    const unsigned ptr = base + (rank - (rank > local)) * 10240 + tile * 64;
                    for (unsigned chip = 0; chip < 8; ++chip) {
                        const unsigned xy = arg(5 + 4 * chip + lane);
                        noc_async_read(get_noc_addr(xy & 255, xy >> 8, ptr), start + chip * 128, 128);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(1, 2);
        }
        if (t) {
            const unsigned id = 2 * (core + (t - 1) * 64);
            cb_wait_front(16, 2);
            const unsigned p = get_read_ptr(16);
            noc_async_write(p, get_noc_addr(id, dst), 2048);
            noc_async_write(p + 2048, get_noc_addr(id + 1, dst), 2048);
            noc_async_write_barrier();
            cb_pop_front(16, 2);
        }
    }
}
