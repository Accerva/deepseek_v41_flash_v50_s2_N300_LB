// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

static inline void consume(uint32_t addr, uint32_t count) {
    auto *p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(addr);
    noc_semaphore_wait(p, count);
    noc_semaphore_set(p, 0);
}

// Send one Engram partial per link in the TP8 multicast.
void kernel_main() {
    const uint32_t chip = get_arg_val<uint32_t>(0);
    const uint32_t pool_base = get_arg_val<uint32_t>(1);
    const uint32_t sem_ready = get_arg_val<uint32_t>(2);
    const uint32_t sem_ar_send = get_arg_val<uint32_t>(3);
    const uint32_t sem_ar_recv = get_arg_val<uint32_t>(4);
    const uint32_t red_xy = get_arg_val<uint32_t>(5);
    const uint32_t mc_chip = get_arg_val<uint32_t>(6);
    const uint32_t mc_mesh = get_arg_val<uint32_t>(7);
    const uint32_t mc_e = get_arg_val<uint32_t>(8);
    const uint32_t mc_w = get_arg_val<uint32_t>(9);
    const uint32_t mc_n = get_arg_val<uint32_t>(10);
    const uint32_t mc_s = get_arg_val<uint32_t>(11);
    const uint32_t n_peers = get_arg_val<uint32_t>(12);
    size_t fab_idx = 13u + 3u * n_peers;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fab_idx);

    link.open();
    cb_reserve_back(2, 1);
    auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(get_write_ptr(2));

    for (uint32_t j = 0; j < n_peers; ++j) {
        uint32_t dst_c = get_arg_val<uint32_t>(13u + 3u * j);
        uint32_t dst_m = get_arg_val<uint32_t>(14u + 3u * j);
        uint32_t p_xy = get_arg_val<uint32_t>(15u + 3u * j);
        fabric_set_unicast_route(h, dst_c, dst_m);
        h->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(p_xy & 255u, p_xy >> 8, sem_ready, 0), 1, true});
        link.wait_for_empty_write_slot();
        link.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
    }
    consume(sem_ready, n_peers);

    // Wave A: 1 single 4096 B 2D-mcast packet -> remote Core 48
    fabric_set_mcast_route(h, mc_chip, mc_mesh, mc_e, mc_w, mc_n, mc_s);
    consume(sem_ar_send, 1);
    {
        uint64_t ar_dst = get_noc_addr(red_xy & 255u, red_xy >> 8, pool_base + chip * 4096u, 0);
        uint64_t ar_sem = get_noc_addr(red_xy & 255u, red_xy >> 8, sem_ar_recv, 0);
        h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{ar_dst, ar_sem, 1, true}, 4096);
        link.wait_for_empty_write_slot();
        link.send_payload_without_header_non_blocking_from_address(pool_base, 4096);
        link.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
    }

    link.close();
}
