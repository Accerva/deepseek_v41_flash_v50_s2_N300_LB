// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "page_code.h"

void kernel_main() {
    constexpr bool inject = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto worker = get_arg_val<uint32_t>(5);
    const auto source = get_arg_val<uint32_t>(0);
    const auto remote = get_arg_val<uint32_t>(1);
    const auto input = get_noc_addr(18 + remote % 8, 18 + remote / 8, source);
    const auto output = get_arg_val<uint32_t>(2);
    const auto events = TensorAccessor(args, get_arg_val<uint32_t>(4), 32);
    cb_reserve_back(0, 1);
    const auto p = get_write_ptr(0);
    auto computed = (volatile tt_l1_ptr uint32_t *)p;
    auto status = computed + 16;
    noc_async_read(get_noc_addr(worker, events), p + 64, 32);
    // Preserve all transmitted bytes, including the original check symbols.
    // Correct only the expanded output consumed by both folding paths.
    for (uint32_t lane = 0; lane < 4; ++lane) {
        noc_async_read(input + lane * 1088, output + lane * 1024, 1024);
        noc_async_read(input + lane * 1088 + 1024, p + 96 + lane * 64, 64);
    }
    noc_async_read_barrier();
    uint32_t changed = 0;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        auto data = (volatile tt_l1_ptr uint32_t *)(output + lane * 1024);
        auto sent = (const volatile tt_l1_ptr uint32_t *)(p + 96 + lane * 64);
        if constexpr (inject) {
            // Flip one bit only in this test's local receive copy.
            uint32_t idx = (worker * 37 + status[0]) & 255;
            data[idx] = data[idx] ^ (1u << ((worker + status[0]) & 31));
        }
        page_code(data, computed);
        uint32_t diff[11], syndrome = 0, odd = 0;
        for (uint32_t b = 0; b < 11; b++) {
            diff[b] = computed[b] ^ sent[b];
            syndrome |= diff[b];
            odd ^= diff[b];
        }
        if (syndrome) {
            // Correct only an unambiguous single data bit. A parity-only error
            // changes one check, with no change to the original payload.
            bool single = (syndrome & (syndrome - 1)) == 0 && odd == syndrome;
            uint32_t index = 0, checks = 0;
            for (uint32_t b = 0; b < 11; b++)
                if (diff[b]) {
                    checks++;
                    if (b < 8)
                        index |= 1u << b;
                }
            if (single && diff[8] && diff[9]) {
                data[index] = data[index] ^ syndrome;
                status[0] = status[0] + 1;
                status[3] = index;
                status[4] = syndrome;
            } else if (single && checks == 1)
                status[1] = status[1] + 1;
            else
                status[2] = status[2] + 1;
        }
        // Diagnostic only. Do not mask, clip or drop any non-finite/outlier.
        uint32_t big = 0;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t x = data[i];
            big |= x & (x >> 1) & 0x20002000;
        }
        if (big) {
            status[5] = status[5] + 1;
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t x = data[i];
                if (x & (x >> 1) & 0x20002000) {
                    status[6] = i;
                    status[7] = x;
                    break;
                }
            }
        }
        changed |= syndrome | big;
    }
    if (changed) {
        noc_async_write(p + 64, get_noc_addr(worker, events), 32);
        noc_async_write_barrier();
    }
}
