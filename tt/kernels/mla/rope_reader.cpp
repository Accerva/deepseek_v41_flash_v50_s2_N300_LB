// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// K work overlaps Q_B. A plane uses two tile pairs for two independent
// rows. Reuse CB1 for both Q and K rotations without refetching angles.
void kernel_main() {
    constexpr unsigned cap = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto kr = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto freq = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    const auto meta = TensorAccessor(b, get_arg_val<uint32_t>(2), 32);
    unsigned base = get_arg_val<uint32_t>(3), pool = get_arg_val<uint32_t>(4);
    for (unsigned j = 0; j < 2; j++) {
        unsigned q = base + j, row = (q / 16) * 1024 + (q % 16) * 32;
        cb_reserve_back(0, 2);
        cb_reserve_back(1, 4);
        cb_reserve_back(2, 1);
        unsigned hdr = get_write_ptr(2);
        noc_async_read(get_noc_addr(q, meta), hdr, 32);
        for (unsigned k = 0; k < 4; k++)
            noc_async_read(get_noc_addr(q * 4 + k, freq), get_write_ptr(1) + 2048 * k, 2048);
        for (unsigned k = 0; k < 16; k++) {
            auto src = get_noc_addr(k, kr) + row;
            auto dst = k < 14 ? hdr + 32 + 64 * k : get_write_ptr(0) + (k - 14) * 2048;
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512, dst + (k < 14 ? 32 : 512), 32);
        }
        noc_async_read_barrier();
        cb_push_back(0, 2);
        cb_push_back(1, 4);
        auto m = (volatile tt_l1_ptr uint32_t *)hdr;
        m[0] = ((m[5] & 65535) * cap) + (m[7] + m[6]) % cap;
        cb_push_back(2, 1);
    }
    auto sem = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(5);
    noc_semaphore_wait(sem, 8);
    noc_semaphore_set(sem, 0);
    for (unsigned j = 0; j < 2; j++) {
        unsigned q = base + j, row = (q / 16) * 1024 + (q % 16) * 32;
        cb_reserve_back(0, 2);
        for (unsigned t = 0; t < 2; t++)
            for (unsigned h = 0; h < 8; h++) {
                unsigned src = pool + h * 4096 + t * 2048 + row;
                unsigned dst = get_write_ptr(0) + 2048 * t + 32 * h;
                noc_async_read(get_noc_addr(src), dst, 32);
                noc_async_read(get_noc_addr(src + 512), dst + 512, 32);
            }
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}
