// SPDX-License-Identifier: Apache-2.0
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
// Each work item has two output tiles. Only the terminal sum changes
// pack format (BFP8 -> BF16 for experts or BF16 -> FP32 for O_B).
void kernel_main() {
    constexpr unsigned C = get_compile_time_arg_val(0), N = get_compile_time_arg_val(1);
    constexpr bool fp = get_compile_time_arg_val(2), convert = get_compile_time_arg_val(3);
    if constexpr (fp) {
        compute_kernel_hw_startup(6, 23);
        copy_init(6);
        compute_kernel_lib::detail::sfpu_reduce_fold_init<PoolType::SUM, DataFormat::Float32>();
    } else {
        compute_kernel_hw_startup(6, 6, 23);
        add_init(6, 6, false);
    }
    for (unsigned t = 0; t < C; t++)
        for (unsigned i = 0; i < N; i++) {
            cb_wait_front(6, 4);
            tile_regs_acquire();
            for (unsigned j = 0; j < 2; j++) {
                if constexpr (fp) {
                    compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(6, j, j, 2,
                                                                                                       true);
                    compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(6, j + 2, j, 2,
                                                                                                       false);
                } else
                    add_tiles(6, 6, j, j + 2, j);
            }
            tile_regs_commit();
            cb_pop_front(6, 4);
            const unsigned out = (i == N - 1) ? 22 : 23;
            cb_reserve_back(out, 2);
            tile_regs_wait();
            if constexpr (convert)
                if (i == N - 1 || !i)
                    pack_reconfig_data_format(out);
            pack_tile(0, out);
            pack_tile(1, out);
            tile_regs_release();
            cb_push_back(out, 2);
        }
}
