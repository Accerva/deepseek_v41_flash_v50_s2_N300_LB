// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

static inline void consume(uint32_t addr, uint32_t count) {
    auto *p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
    noc_semaphore_wait(p, count);
    noc_semaphore_set(p, 0);
}

// Reuse each link for the FP32 partial and the 20 activation tiles.
void kernel_main() {
    constexpr uint32_t AG_BYTES = get_compile_time_arg_val(0);
    static_assert(get_compile_time_arg_val(1) == 0);
    static_assert(AG_BYTES == 20 * 1088 || AG_BYTES == 20 * 2048);
    const uint32_t pool_base = get_arg_val<uint32_t>(1);
    const uint32_t ag_base = get_arg_val<uint32_t>(2);
    const uint32_t sem_ar_send = get_arg_val<uint32_t>(3);
    const uint32_t sem_ar_recv = get_arg_val<uint32_t>(4);
    const uint32_t sem_ag_send = get_arg_val<uint32_t>(5);
    const uint32_t sem_ag_recv = get_arg_val<uint32_t>(6);
    const uint32_t red_xy = get_arg_val<uint32_t>(7);     // Core 58 physical xy
    const uint32_t ag_recv_xy = get_arg_val<uint32_t>(8); // Core (32 + chip) physical xy
    // 2D Multicast branch specification for this outgoing link:
    const uint32_t mc_chip = get_arg_val<uint32_t>(9);
    const uint32_t mc_mesh = get_arg_val<uint32_t>(10);
    const uint32_t mc_e = get_arg_val<uint32_t>(11);
    const uint32_t mc_w = get_arg_val<uint32_t>(12);
    const uint32_t mc_n = get_arg_val<uint32_t>(13);
    const uint32_t mc_s = get_arg_val<uint32_t>(14);
    const uint32_t n_peers = get_arg_val<uint32_t>(15);
    // Keep the catalogue's variable branch arguments before the connection.
    // The slot includes the parity bank of eight reduction tiles.
    size_t fab_idx = 16u + 3u * n_peers;
    const uint32_t slot = get_arg_val<uint32_t>(fab_idx++);
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fab_idx);

    link.open();
    cb_reserve_back(2, 1);
    // One header per packet, live through close().
    constexpr uint32_t header_bytes = sizeof(PACKET_HEADER_TYPE);
    constexpr uint32_t packets = (AG_BYTES + 4095u) / 4096u;
    static_assert(header_bytes <= 256 && header_bytes % 4 == 0);
    static_assert((1u + packets) * 256u <= 3072u);
    const uint32_t ar_header = get_write_ptr(2);
    const uint32_t ag_headers = ar_header + 256u;

    // AR has its own destination and remains a single flushed notification.
    {
        auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(ar_header);
        fabric_set_mcast_route(h, mc_chip, mc_mesh, mc_e, mc_w, mc_n, mc_s);
        uint64_t ar_dst = get_noc_addr(red_xy & 255u, red_xy >> 8, pool_base + slot * 4096u, 0);
        uint64_t ar_sem = get_noc_addr(red_xy & 255u, red_xy >> 8, sem_ar_recv, 0);
        h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{ar_dst, ar_sem, 1, true}, 4096);
        consume(sem_ar_send, 1);
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(pool_base, 4096);
        link.send_payload_flush_non_blocking_from_address(ar_header, header_bytes);
    }

    // Prepare the AG headers while the local workers produce their tiles.
    // Only read the immutable AR header to copy the same branch into each.
    const uint32_t rx = ag_recv_xy & 255u, ry = ag_recv_xy >> 8;
    const uint64_t ag_sem = get_noc_addr(rx, ry, sem_ag_recv, 0);
    const auto *route = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ar_header);
    for (uint32_t i = 0; i < packets; ++i) {
        const uint32_t addr = ag_headers + i * 256u;
        auto *out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
#pragma GCC unroll 16
        for (uint32_t w = 0; w < header_bytes / 4; ++w)
            out[w] = route[w];
        auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(addr);
        const uint32_t off = i * 4096u;
        const uint64_t dst = get_noc_addr(rx, ry, ag_base + off, 0);
        if (i + 1u == packets) {
            // Same sender, VC, route and receive worker for the whole column.
            // Flush all earlier writes on this channel before signaling once.
            h->to_noc_fused_unicast_write_atomic_inc(
                NocUnicastAtomicIncFusedCommandHeader{dst, ag_sem, 1, true}, AG_BYTES - off);
        } else {
            h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, 4096u);
        }
    }

    consume(sem_ag_send, 20);
    for (uint32_t i = 0; i < packets; ++i) {
        const uint32_t off = i * 4096u;
        const uint32_t bytes = (i + 1u == packets) ? AG_BYTES - off : 4096u;
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(pool_base + 4096u + off, bytes);
        link.send_payload_flush_non_blocking_from_address(ag_headers + i * 256u, header_bytes);
    }

    // The AR and AG pools are disjoint and stay live through the write barrier.
    link.close();
}
