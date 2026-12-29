// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Read the previous global winner and then four local embedding rows.
void kernel_main() {
    constexpr unsigned slot = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto token = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    const auto aux = TensorAccessor(a, get_arg_val<uint32_t>(4), 512);
    const auto bias = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    const auto logits = TensorAccessor(c, get_arg_val<uint32_t>(2), 4096);
    const unsigned core = get_arg_val<uint32_t>(3);
    cb_reserve_back(4, 1);
    const unsigned ids = get_write_ptr(4);
    noc_async_read(get_noc_addr(slot ? slot - 1 : 0, token), ids, 32);
    noc_async_read_barrier();
    cb_reserve_back(0, 8);
    unsigned p = get_write_ptr(0);
    for (unsigned j = 0; j < 4; j++) {
        const unsigned id = ((volatile tt_l1_ptr uint32_t *)ids)[j];
        const auto src = get_noc_addr(id < 129280 ? id : 0, aux);
        for (unsigned k = 0; k < 8; k++) {
            noc_async_read(src + k * 64, p + k * 2048 + j * 32, 32);
            noc_async_read(src + k * 64 + 32, p + k * 2048 + j * 32 + 512, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, 8);
    for (unsigned t = core; t < 505; t += 64) {
        cb_reserve_back(1, 8);
        cb_reserve_back(2, 1);
        unsigned w = get_write_ptr(1), y = get_write_ptr(2);
        // CB1 aliases the persistent scratch base, with one W tile per
        // physical slot. Each generic op starts at slot zero.
        if constexpr (slot == 0) {
            for (unsigned k = 0; k < 8; k++)
                noc_async_read(get_noc_addr(k * 505 + t, bias), w + 2048 * k, 2048);
        }
        const auto src = get_noc_addr(t, logits);
        for (unsigned j = 0; j < 4; j++) {
            unsigned row = j * 5 + slot;
            unsigned off = (row / 16) * 2048 + (row % 16) * 64;
            noc_async_read(src + off, y + 64 * j, 64);
            noc_async_read(src + off + 1024, y + 64 * j + 1024, 64);
        }
        noc_async_read_barrier();
        cb_push_back(1, 8);
        cb_push_back(2, 1);
    }
}
