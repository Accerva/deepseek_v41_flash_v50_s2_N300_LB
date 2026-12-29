// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// One worker owns a complete E, W, or N/S-with-horizontal-fanout branch.
// No intermediate Tensix worker receives and retransmits a payload.
void kernel_main() {
    auto arg = [](unsigned k) { return get_arg_val<uint32_t>(k); };
    auto consume = [](unsigned word, unsigned count) {
        auto *p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(word);
        noc_semaphore_wait(p, count);
        noc_semaphore_set(p, 0);
    };
    const unsigned base = arg(0), rx_base = arg(1);
    size_t index = 18;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    link.open();
    cb_reserve_back(2, 1);
    // CB0 on each receiver selects the same bank as rx_base. The local TX
    // buffer is always at the start of its worker's own pool.
    constexpr unsigned header_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert(header_bytes <= 256 && header_bytes % 4 == 0);
    const unsigned headers = get_write_ptr(2);
    auto *first = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(headers);
    fabric_set_mcast_route(first, arg(6), arg(7), arg(8), arg(9), arg(10), arg(11));
    for (unsigned lane = 0; lane < 4; ++lane) {
        const unsigned xy = arg(12 + lane);
        consume(arg(2 + lane), 5);
        for (unsigned packet = 0; packet < 4; ++packet) {
            const unsigned bytes = packet == 3 ? 4032 : 4096;
            const unsigned address = base + 4096 * packet;
            // Separate immutable slots for all 16 data headers. Clone the
            // routing fields once per slot, never rewriting an in-flight one.
            const unsigned haddr = headers + 256 * (4 * lane + packet);
            if (haddr != headers) {
                auto *src = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(headers);
                auto *out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(haddr);
#pragma GCC unroll 16
                for (unsigned w = 0; w < header_bytes / 4; ++w)
                    out[w] = src[w];
            }
            auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(haddr);
            const auto dst = get_noc_addr(xy & 255, xy >> 8, rx_base + 4096 * packet, 0);
            // Same worker, link, multicast tree and receiver throughout a lane.
            // As in fabric_multicast_noc_fused_unicast_with_atomic_inc, only
            // the final fragment flushes this channel and notifies the reader.
            if (packet == 3) {
                const auto sem = get_noc_addr(xy & 255, xy >> 8, arg(16), 0);
                h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true},
                                                         bytes);
            } else {
                h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(address + 16320 * lane, bytes);
            link.send_payload_flush_non_blocking_from_address(haddr, header_bytes);
        }
    }
    // Teardown includes a write barrier. Keep the headers and payload live
    // until the last outstanding worker-to-EDM transfer drains.
    link.close();
}
