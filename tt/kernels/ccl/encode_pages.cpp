// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "page_code.h"

// An output tile pair gives one 1024-byte page per DP rank. Generate all
// four codes locally, using the same single-error correction as narrow.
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
            auto dst = p + q * 1024;
            const auto part = src + 1024 * (q / 2) + 256 * (q % 2);
            for (uint32_t k = 0; k < 4; k++) {
                const auto off = part + 2048 * (k / 2) + 512 * (k % 2);
                noc_async_read(get_noc_addr(off), dst + k * 256, 256);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(22, 2);
        for (uint32_t q = 0; q < 4; q++) {
            const unsigned worker = (workers >> (8 * q)) & 255;
            const auto addr = get_noc_addr(18 + worker % 8, 18 + worker / 8, tx[q] + lane * 1088);
            auto packet = p + q * 1024, code = p + 4096 + q * 64;
            noc_async_write(packet, addr, 1024);
            page_code((volatile tt_l1_ptr uint32_t *)packet, (volatile tt_l1_ptr uint32_t *)code);
            noc_async_write(code, addr + 1024, 64);
        }
        noc_async_write_barrier();
    }
}
