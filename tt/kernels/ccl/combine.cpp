// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// The preceding W2 writers have already committed the two independent
// peer queues to this sender's L1. Each route owns all ten groups of four
// lanes. Both queues and all headers stay immutable through link.close().
void kernel_main() {
    constexpr unsigned lane_bytes = get_compile_time_arg_val(0);
    constexpr unsigned bytes = 40 * lane_bytes;
    constexpr unsigned parts = (bytes + 4095) / 4096;
    constexpr unsigned head_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert((lane_bytes == 608 || lane_bytes == 1088) && head_bytes <= 256 && head_bytes % 4 == 0);
    const unsigned count = get_arg_val<uint32_t>(0), chip = get_arg_val<uint32_t>(1);
    const unsigned base = get_arg_val<uint32_t>(2), owner = get_arg_val<uint32_t>(3);
    size_t index = 10;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    link.open();
    cb_reserve_back(0, 1);
    const unsigned templates = get_write_ptr(0);
    const unsigned headers = templates + count * 256;
    uint64_t destination[2], signal[2];
    for (unsigned q = 0; q < count; ++q) {
        const unsigned peer = get_arg_val<uint32_t>(4 + 3 * q);
        const unsigned rx = get_arg_val<uint32_t>(5 + 3 * q);
        const unsigned complete = get_arg_val<uint32_t>(6 + 3 * q);
        auto *h = (volatile tt_l1_ptr PACKET_HEADER_TYPE *)(templates + q * 256);
        fabric_set_unicast_route(h, chip, peer);
        // Packet addresses are canonical NoC 0. The reciprocal owner on
        // this chip index has the same worker number on every rank.
        destination[q] = get_noc_addr(18 + rx % 8, 18 + rx / 8, base, 0);
        signal[q] = get_noc_addr(18 + owner, 18, complete, 0);
    }
    // Shared first hops alternate independent streams at packet granularity.
    // A stream never changes route, VC, destination worker or generation.
    for (unsigned k = 0; k < parts; ++k) {
        const unsigned offset = k * 4096;
        const unsigned len = k + 1 == parts ? bytes - offset : 4096;
        for (unsigned q = 0; q < count; ++q) {
            const unsigned addr = headers + (q * parts + k) * 256;
            auto *out = (volatile tt_l1_ptr uint32_t *)addr;
            auto *route = (const volatile tt_l1_ptr uint32_t *)(templates + q * 256);
#pragma GCC unroll 16
            for (unsigned w = 0; w < head_bytes / 4; ++w)
                out[w] = route[w];
            auto *h = (volatile tt_l1_ptr PACKET_HEADER_TYPE *)addr;
            const auto dst = destination[q] + offset;
            if (k + 1 == parts)
                h->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, signal[q], 1, true}, len);
            else
                h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, len);
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(base + q * bytes + offset, len);
            link.send_payload_flush_non_blocking_from_address(addr, head_bytes);
        }
    }
    link.close();
    // Inbound DMA overlaps the whole TX loop. Do not wait on any rank
    // until the final send has closed. On Wormhole the fused flush drains
    // the receiving channel's non-posted writes before the remote atomic.
    for (unsigned q = 0; q < count; ++q) {
        auto done = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(6 + 3 * q);
        noc_semaphore_wait(done, 1);
        noc_semaphore_set(done, 0);
    }
}
