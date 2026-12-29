// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "bfp8_code.hpp"

// Each worker owns four lanes of one packet, including its event record.
// Check the transmitted bytes before unpack, then restore original BF16
// pages in separate local storage for either ep_unstripe or the following fused mHC.
void kernel_main() {
    constexpr bool inject = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto worker = get_arg_val<uint32_t>(5);
    const auto source = get_arg_val<uint32_t>(0);
    const auto remote = get_arg_val<uint32_t>(1);
    const auto input = get_noc_addr(18 + remote % 8, 18 + remote / 8, source);
    const auto output = get_arg_val<uint32_t>(2);
    auto events = TensorAccessor(args, get_arg_val<uint32_t>(4), 32);
    cb_reserve_back(9, 1);
    const auto p = get_write_ptr(9);
    auto computed = (volatile tt_l1_ptr uint32_t *)(p + 1216);
    auto status = (volatile tt_l1_ptr uint32_t *)(p + 1280);
    noc_async_read(get_noc_addr(worker, events), p + 1280, 32);
    uint32_t changed = 0;
    for (uint32_t lane = 0; lane < 4; lane += 2) {
        cb_reserve_back(0, 1);
        auto tile = get_write_ptr(0);
        noc_async_read(input + lane * 608, p, 1216);
        noc_async_read_barrier();
        for (unsigned j = 0; j < 2; j++) {
            auto data = (volatile tt_l1_ptr uint32_t *)(p + 608 * j);
            auto sent = data + 136;
            if constexpr (inject) {
                uint32_t idx = (worker * 37 + status[0]) % 136;
                data[idx] = data[idx] ^ (1u << ((worker + status[0]) & 31));
            }
            bfp8_page_code(data, computed);
            uint32_t diff[11], syndrome = 0, odd = 0;
            for (uint32_t b = 0; b < 11; b++) {
                diff[b] = computed[b] ^ sent[b];
                syndrome |= diff[b];
                odd ^= diff[b];
            }
            if (syndrome) {
                changed = 1;
                bool single = (syndrome & (syndrome - 1)) == 0 && odd == syndrome;
                uint32_t index = 0, checks = 0;
                for (uint32_t b = 0; b < 11; b++)
                    if (diff[b]) {
                        checks++;
                        if (b < 8)
                            index |= 1u << b;
                    }
                if (single && diff[8] && diff[9] && index < 136) {
                    data[index] = data[index] ^ syndrome;
                    status[0] = status[0] + 1;
                    status[3] = index;
                    status[4] = syndrome;
                } else if (single && checks == 1)
                    status[1] = status[1] + 1;
                else
                    status[2] = status[2] + 1;
            }
            noc_async_read(get_noc_addr(p + 608 * j), tile + 32 * j, 32);
            noc_async_read(get_noc_addr(p + 608 * j + 32), tile + 64 + 512 * j, 512);
        }
        noc_async_read_barrier();
        cb_push_back(0, 1);
        cb_wait_front(16, 1);
        auto src = get_read_ptr(16);
        for (unsigned j = 0; j < 2; j++) {
            auto data = (volatile tt_l1_ptr uint32_t *)(src + j * 1024);
            uint32_t big = 0;
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t x = data[i];
                big |= x & (x >> 1) & 0x20002000;
            }
            if (big) {
                changed = 1;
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
        }
        noc_async_write(src, get_noc_addr(output + lane * 1024), 2048);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
    if (changed) {
        noc_async_write(p + 1280, get_noc_addr(worker, events), 32);
        noc_async_write_barrier();
    }
}
