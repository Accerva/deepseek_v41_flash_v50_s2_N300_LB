// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Lanes 0..7 receive seven QKV tiles each. Keep the two multicast banks
// intact. Forward the squares into independent contiguous Q and K FIFOs.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const unsigned chip = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1);
    const unsigned base = get_arg_val<uint32_t>(2);
    auto rx = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(3);
    const unsigned pool = get_arg_val<uint32_t>(4), signal = get_arg_val<uint32_t>(5);
    const auto q = TensorAccessor(a, get_arg_val<uint32_t>(6), 2048);
    const auto k = TensorAccessor(a, get_arg_val<uint32_t>(7), 2048);
    const auto qxy = get_arg_val<uint32_t>(8), kxy = get_arg_val<uint32_t>(9);

    cb_reserve_back(0, 7);
    noc_semaphore_wait(rx, lane == chip ? 7 : 1);
    noc_semaphore_set(rx, 0);
    for (unsigned j = 0; j < 7; ++j)
        noc_async_read(get_noc_addr(base + j * 2048), get_write_ptr(0) + j * 2048, 2048);
    noc_async_read_barrier();
    cb_push_back(0, 7);
    cb_wait_front(17, 7);
    for (unsigned j = 0; j < 7; ++j) {
        const unsigned t = 7 * lane + j;
        const unsigned xy = t < 40 ? qxy : kxy;
        const unsigned tile = t < 40 ? t : t - 40;
        noc_async_write(get_read_ptr(17) + j * 4096, get_noc_addr(xy & 255, xy >> 8, pool + tile * 4096), 4096);
    }
    noc_async_write_barrier();
    cb_pop_front(17, 7);
    if (lane <= 5)
        noc_semaphore_inc(get_noc_addr(qxy & 255, qxy >> 8, signal), 1);
    if (lane >= 5)
        noc_semaphore_inc(get_noc_addr(kxy & 255, kxy >> 8, signal), 1);
    noc_async_atomic_barrier();

    // Each reducer publishes the inverse after the entire row has retired.
    auto inverse = (volatile tt_l1_ptr uint32_t *)signal;
    noc_semaphore_wait(inverse, lane == 5 ? 2 : 1);
    noc_semaphore_set(inverse, 0);
    cb_reserve_back(2, 2);
    if (lane <= 5)
        noc_async_read(get_noc_addr(qxy & 255, qxy >> 8, pool + 160 * 1024), get_write_ptr(2), 4096);
    if (lane >= 5)
        noc_async_read(get_noc_addr(kxy & 255, kxy >> 8, pool + 160 * 1024), get_write_ptr(2) + 4096, 4096);
    noc_async_read_barrier();
    cb_push_back(2, 2);

    cb_wait_front(16, 7);
    for (unsigned j = 0; j < 7; ++j) {
        const unsigned t = 7 * lane + j;
        const auto dst = t < 40 ? get_noc_addr(t, q) : get_noc_addr(t - 40, k);
        noc_async_write(get_read_ptr(16) + j * 2048, dst, 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 7);
}
