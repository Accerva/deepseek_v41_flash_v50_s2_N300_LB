// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "rs_receive.hpp"
// Each direct pair receives in both directions. The peer must have left
// layer i before its packet from i+1 allows us to enter i+2.
void kernel_main() {
    constexpr unsigned C = get_compile_time_arg_val(0), B = 2 * get_compile_time_arg_val(1);
    constexpr unsigned header_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert((C == 1 || C == 4) && B == 4096 && header_bytes <= 256 && header_bytes % 4 == 0);
    const unsigned base = get_arg_val<uint32_t>(0), mode = get_arg_val<uint32_t>(1);
    const unsigned n = get_arg_val<uint32_t>(3);
    unsigned extra = get_arg_val<uint32_t>(4), first = get_arg_val<uint32_t>(5);
    const bool striped = get_arg_val<uint32_t>(9) == 2;
    auto flag = [&](unsigned t, unsigned k) { return get_arg_val<uint32_t>(20 + t * 9 + k); };
    size_t index = 20 + C * 9;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    // Only the six qualified inter-card neighbors have a second sender.
    auto second = striped ? tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index)
                          : tt::tt_fabric::WorkerToFabricEdmSender{};
    link.open();
    if (striped)
        second.open();
    cb_reserve_back(5, 1);
    // CB5 has (1 + 40*C) immutable 256-byte slots including the route template.
    // Dedicated Writer NoC for both EDM connections. Packet destinations below
    // use canonical NoC-0 coordinates, independent of the worker's injection NoC.
    const unsigned head = get_write_ptr(5);
    const unsigned device = get_arg_val<uint32_t>(6), mesh = get_arg_val<uint32_t>(7);
    fabric_set_unicast_route((volatile tt_l1_ptr PACKET_HEADER_TYPE *)head, device, mesh);
    const auto *route = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(head);
    unsigned headers = head + 256;
    // Each 4096 B slot is consumed independently. Do not join the four
    // vertical or the three edge dependencies into a single completion.
    for (unsigned t = 0; t < C; t++) {
        // Vertical W2 stages waves 2 and 3 over the source addresses of
        // waves 0 and 1. Drain both senders on the common Writer NoC first.
        if constexpr (C == 4) {
            if (n == 4 && t == 2)
                noc_async_write_barrier();
        }
        for (unsigned a = 0; a < n; a++) {
            unsigned k = (n == 4 && get_compile_time_arg_val(3) && get_compile_time_arg_val(2) < 2) ? 3 - a : a;
            auto word = (volatile tt_l1_ptr uint32_t *)flag(t, k);
            const unsigned slot = first + k;
            const unsigned target = base + rs_receive_offset<C>(mode, t, slot);
            const unsigned signal = flag(t, slot - 4);
            auto prepare = [&](unsigned j) {
                // Both senders have the same direct unicast route.
                const unsigned addr = headers + 256 * j;
                auto *out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
#pragma GCC unroll 16
                for (unsigned w = 0; w < header_bytes / 4; ++w)
                    out[w] = route[w];
                const unsigned xy = get_arg_val<uint32_t>(10 + j);
                // The receiver's flushed atomic follows the write ACK, also
                // when the data lands on a different worker in odd W2 layers.
                const auto dst = get_noc_addr((xy >> 16) & 255, xy >> 24, target, 0);
                const auto sem = get_noc_addr(xy & 255, (xy >> 8) & 255, signal, 0);
                auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(addr);
                h->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, B);
            };
            // Fill one unsent header per empty producer poll.
            unsigned built = 0;
            unsigned pending = 1023;
            while (pending) {
                const unsigned mask = (*word) & pending;
                if (!mask) {
                    if (built < 10) {
                        // An out-of-order send may already own this header.
                        if (pending & (1u << built))
                            prepare(built);
                        ++built;
                    }
                    continue;
                }
                for (unsigned j = 0; j < 10; j++) {
                    if (!(mask & (1u << j)))
                        continue;
                    pending ^= 1u << j;
                    const unsigned off = ((t * n + k) * 10 + j) * B;
                    const bool staged = n == 4 && t >= 2;
                    unsigned ptr = base + off;
                    if (staged) {
                        ptr -= 80 * B;
                        noc_async_read(get_noc_addr(extra & 255, extra >> 8, ptr), ptr, B);
                    } else if (off >= 384 * 1024) {
                        ptr += 160 * 1024;
                    }
                    if (j >= built)
                        prepare(j);
                    if (staged)
                        noc_async_read_barrier();
                    auto& tx = striped && (j & 1u) ? second : link;
                    tx.wait_for_empty_write_slot();
                    tx.send_payload_without_header_non_blocking_from_address(ptr, B);
                    tx.send_payload_flush_non_blocking_from_address(headers + 256 * j, header_bytes);
                }
            }
            headers += 10 * 256;
            noc_semaphore_set(word, 0);
        }
    }
    // close_finish includes the write barrier before CB5 and the pool may be reused.
    if (striped)
        second.close();
    link.close();
}
