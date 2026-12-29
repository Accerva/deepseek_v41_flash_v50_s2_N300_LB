// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"

// Each row uses one reducer from start to finish, in increasing tile order.
void kernel_main() {
    constexpr unsigned width = get_compile_time_arg_val(0);
    static_assert(width == 40 || width == 16);
    compute_kernel_hw_startup(0, 1, 17);
    cb_wait_front(1, 1);
    cb_wait_front(2, 1);
    cb_wait_front(0, width);
    tile_regs_acquire();
    reconfig_data_format(1, 0);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(0, 1, 17);
    for (unsigned t = 0; t < width; ++t)
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(0, 1, t, 0, 0);
    reduce_uninit();
    reconfig_data_format(0, 1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, width == 40 ? 0x3a4ccccdu : 0x3b000000u);
    tile_regs_commit();
    cb_reserve_back(17, 1);
    tile_regs_wait();
    pack_reconfig_data_format(17);
    pack_tile(0, 17);
    tile_regs_release();
    cb_push_back(17, 1);
    cb_pop_front(0, width);
    cb_pop_front(1, 1);

    cb_wait_front(17, 1);
    reconfig_data_format(17, 2);
    add_init(17, 2);
    tile_regs_acquire();
    add_tiles(17, 2, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_reconfig_data_format(16);
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
    cb_pop_front(17, 1);
    cb_pop_front(2, 1);
}
