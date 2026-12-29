// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "bfp8_code.hpp"

// CB22 contains 2 BFP8_B tiles. Preserve lane mapping and rank ordering.
// Each of the four destinations receives 8 face rows from each tile half.
void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    const auto chip = get_arg_val<uint32_t>(2);
    const auto j = get_arg_val<uint32_t>(3);
    static_assert(C == 4);
    // Four absolute destinations, packed eight bits per worker. The
    // addresses already include the j slice and the second queue offset.
    const auto workers = get_arg_val<uint32_t>(0);
    const unsigned tx[] = {get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9),
                           get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11)};
    cb_reserve_back(9, 1);
    const auto p = get_write_ptr(9);
    for (uint32_t t = 0; t < C; t++) {
        const auto lane = (t + 5 * chip + j / 2) % C;
        cb_wait_front(22, 2);
        auto src = get_read_ptr(22);
        for (uint32_t q = 0; q < 4; q++) {
            auto dst = p + q * 608;
            for (uint32_t k = 0; k < 4; k++) {
                const auto tile = src + 1088 * (k / 2);
                const auto group = (q / 2) * 32 + (k % 2) * 16 + (q % 2) * 8;
                // Eight consecutive exponents precede the 128-byte payload.
                auto from = (volatile tt_l1_ptr uint32_t *)(tile + group);
                auto to = (volatile tt_l1_ptr uint32_t *)(dst + 8 * k);
                to[0] = from[0];
                to[1] = from[1];
                noc_async_read(get_noc_addr(tile + 64 + 16 * group), dst + 32 + 128 * k, 128);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(22, 2);
        for (uint32_t q = 0; q < 4; q++) {
            const unsigned worker = (workers >> (8 * q)) & 255;
            const auto addr = get_noc_addr(18 + worker % 8, 18 + worker / 8, tx[q] + lane * 608);
            auto packet = p + q * 608;
            bfp8_page_code((volatile tt_l1_ptr uint32_t *)packet, (volatile tt_l1_ptr uint32_t *)(packet + 544));
            noc_async_write(packet, addr, 608);
        }
        noc_async_write_barrier();
    }
}
