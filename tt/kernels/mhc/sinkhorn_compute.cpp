// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

// Project k=2,3 in parallel with the original worker. Keep the same
// SFPU instruction order as in k=0,1, including the hi/lo accumulation.
#ifdef TRISC_MATH
// Compute dst[o] = dst[a] + dst[b] in exact IEEE-754 FP32 SFPU and clear dst[a], dst[b] to 0.
inline void sfpu_sum2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::dst_reg[ob + i] = sfpi::vFloat(sfpi::dst_reg[ab + i]) + sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute dst[o] += dst[a] + dst[b] in exact IEEE-754 FP32 SFPU and clear dst[a], dst[b] to 0.
inline void sfpu_acc2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[ob + i];
        acc += sfpi::vFloat(sfpi::dst_reg[ab + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ob + i] = acc;
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}

#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));
    reconfig_data_format(0, 7);
    mul_bcast_cols_init(0, 7, false);
    cb_wait_front(0, 4);
    for (unsigned k = 2; k < 4; ++k) {
        cb_reserve_back(16, 1);
        tile_regs_acquire();
        for (unsigned t = 0; t < 4; ++t) {
            cb_wait_front(7, 2);
            mul_tiles_bcast_cols(0, 7, t, 0, 1);
            mul_tiles_bcast_cols(0, 7, t, 1, 2);
            if (t == 0) {
                MATH((sfpu_sum2_impl(0, 1, 2)));
            } else {
                MATH((sfpu_acc2_impl(0, 1, 2)));
            }
            cb_pop_front(7, 2);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(0, 4);
}
