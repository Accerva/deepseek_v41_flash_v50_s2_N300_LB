// SPDX-License-Identifier: Apache-2.0
// One sender per outgoing QKV multicast branch.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

static inline void consume(uint32_t addr, uint32_t count) {
    auto *p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
    noc_semaphore_wait(p, count);
    noc_semaphore_set(p, 0);
}

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t bytes_total = 7u * 64u * rows; // 7168 B (C2) or 14336 B (C4)

    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t sem_send = get_arg_val<uint32_t>(3);
    const uint32_t recv_xy = get_arg_val<uint32_t>(4);
    const uint32_t mc_chip = get_arg_val<uint32_t>(5);
    const uint32_t mc_mesh = get_arg_val<uint32_t>(6);
    const uint32_t mc_e = get_arg_val<uint32_t>(7);
    const uint32_t mc_w = get_arg_val<uint32_t>(8);
    const uint32_t mc_n = get_arg_val<uint32_t>(9);
    const uint32_t mc_s = get_arg_val<uint32_t>(10);
    const uint32_t n_peers = get_arg_val<uint32_t>(11);

    size_t fab_idx = 12u + 3u * n_peers;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fab_idx);

    link.open();
    cb_reserve_back(2, 1);
    // CB2 holds up to four independent QKV headers. A submitted
    // header and its source payload stay immutable through link.close().
    constexpr uint32_t header_bytes = sizeof(PACKET_HEADER_TYPE);
    constexpr uint32_t packets = (bytes_total + 4095u) / 4096u;
    static_assert(header_bytes <= 256 && header_bytes % 4 == 0);
    static_assert(packets * 256u <= 1024u);
    const uint32_t data_headers = get_write_ptr(2);

    // Compute the branch once while the producers are working. Every fragment
    // for a receiver follows the same sender, VC and multicast route.
    auto *first = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(data_headers);
    fabric_set_mcast_route(first, mc_chip, mc_mesh, mc_e, mc_w, mc_n, mc_s);
    const uint32_t rx = recv_xy & 255u, ry = recv_xy >> 8;
    const uint64_t sem = get_noc_addr(rx, ry, sem_send, 0);
    for (uint32_t i = 0; i < packets; ++i) {
        const uint32_t addr = data_headers + i * 256u;
        if (i) {
            const auto *route = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(data_headers);
            auto *out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
#pragma GCC unroll 16
            for (uint32_t w = 0; w < header_bytes / 4; ++w)
                out[w] = route[w];
        }
        auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(addr);
        const uint32_t off = i * 4096u;
        const uint64_t dst = get_noc_addr(rx, ry, base + off, 0);
        if (i + 1u == packets) {
            // The receiver's EDM flushes the channel before the atomic.
            h->to_noc_fused_unicast_write_atomic_inc(
                NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, bytes_total - off);
        } else {
            h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, 4096u);
        }
    }

    consume(sem_send, 7);
    for (uint32_t i = 0; i < packets; ++i) {
        const uint32_t off = i * 4096u;
        const uint32_t bytes = (i + 1u == packets) ? bytes_total - off : 4096u;
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(base + off, bytes);
        link.send_payload_flush_non_blocking_from_address(data_headers + i * 256u, header_bytes);
    }

    link.close();
}
