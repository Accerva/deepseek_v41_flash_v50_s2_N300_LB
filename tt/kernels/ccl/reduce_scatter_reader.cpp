// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "rs_receive.hpp"
// One receiver per pair of columns. Incoming vertical slots 4..7, outer
// slots 8..10, central slots 11..12. No source or wave can reuse a live slot.
void kernel_main() {
    constexpr unsigned C = get_compile_time_arg_val(0), B = 2 * get_compile_time_arg_val(1);
    static_assert(B == 4096);
    constexpr unsigned X = get_compile_time_arg_val(2);
    constexpr bool edge = X == 0 || X == 3;
    constexpr unsigned far = X < 2 ? 3 : 0, near = 3 - far, inner = near ^ 1;
    const unsigned pool = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const unsigned mode = get_arg_val<uint32_t>(4 + C * 9), storage = get_arg_val<uint32_t>(5 + C * 9);
    // Only one temporary reduction is live at a time. Later 4K waves use
    // their old slot 13 for incoming packets, so keep the sum in wave 0.
    const unsigned scratch = pool + 13 * B;
    for (unsigned t = 0; t < C; t++) {
        const unsigned base = pool + t * 16 * B;
        auto flag = [&](unsigned k) { return get_arg_val<uint32_t>(4 + t * 9 + k); };
        auto wait = [&](unsigned k, unsigned n) {
            auto p = (volatile tt_l1_ptr uint32_t *)flag(k);
            noc_semaphore_wait(p, n);
            noc_semaphore_set(p, 0);
        };
        auto source = [&](unsigned slot) -> uint64_t {
            if (slot < 4)
                return get_noc_addr(base + slot * B);
            if (slot == 13)
                return get_noc_addr(scratch);
            const unsigned addr = pool + rs_receive_offset<C>(mode, t, slot);
            return get_noc_addr(storage & 255, storage >> 8, addr);
        };
        auto add = [&](unsigned a, unsigned b) {
            cb_reserve_back(6, 4);
            noc_async_read(source(a), get_write_ptr(6), B);
            noc_async_read(source(b), get_write_ptr(6) + B, B);
            noc_async_read_barrier();
            cb_push_back(6, 4);
        };
        auto save = [&](unsigned slot) {
            cb_wait_front(23, 2);
            noc_async_read(get_noc_addr(get_read_ptr(23)), slot == 13 ? scratch : base + slot * B, B);
            noc_async_read_barrier();
            cb_pop_front(23, 2);
        };
        auto send = [&](unsigned dest, unsigned k, unsigned n) {
            cb_wait_front(23, 2);
            unsigned xy = get_arg_val<uint32_t>(dest);
            unsigned off = ((t * n + k) * 10 + j) * B;
            if (off >= 384 * 1024)
                off += 160 * 1024;
            noc_async_write(get_read_ptr(23), get_noc_addr(xy & 255, xy >> 8, pool + off), B);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, flag(k)), 1u << j);
            cb_pop_front(23, 2);
        };
        // Finish the two crossing destinations first on both sides.
        for (unsigned k = 0; k < 4; k++) {
            unsigned col = k == 0 ? far : k == 1 ? (far ^ 1) : k == 2 ? inner : near;
            wait(col, 2);
            add(col, 4 + col);
            if (edge && k < 3)
                send(2, k, 3);
            else {
                save(col);
                if constexpr (!edge && get_compile_time_arg_val(3)) {
                    if (k < 2) {
                        wait(4 + k, 1);
                        add(8 + k, col);
                        send(3, k, 2);
                    }
                }
            }
        }
        if constexpr (edge) {
            wait(4, 1);
            add(8, near);
        } else {
            if constexpr (!get_compile_time_arg_val(3))
                for (unsigned k = 0; k < 2; k++) {
                    wait(4 + k, 1);
                    add(8 + k, far ^ k);
                    send(3, k, 2);
                }
            // The outside destination still lacks its own vertical pair.
            wait(7, 1);
            add(11, near);
            send(2, 0, 1);
            wait(6, 1);
            wait(8, 1);
            // Preserve ep_fold's two distinct interior orders.
            if constexpr (X == 1) {
                add(10, inner);
                save(13);
                add(13, 12);
            } else {
                add(12, inner);
                save(13);
                add(13, 10);
            }
        }
    }
    noc_async_atomic_barrier();
}
