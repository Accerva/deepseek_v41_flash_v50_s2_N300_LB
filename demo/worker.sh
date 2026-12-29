#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Execute inside the staged package. Only binary dependencies and data come from the cluster root.
set -euo pipefail
ulimit -c 0
pkg=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$pkg/../../.."
rank=${DSV41_PREFLIGHT_RANK:-${OMPI_COMM_WORLD_RANK:?missing MPI rank}}
[[ $rank =~ ^[0-3]$ && $(cat /sys/module/es/refcnt) == 0 ]]
read -r management lan < <(sed -n "$((rank + 1))p" "$pkg/config/hosts")
ips=" $(hostname -I) "
[[ $ips == *" $management "* && $ips == *" $lan "* ]]

assets=${DSV41_CLUSTER_ROOT:?missing asset directory}
runtime=/home/eswin/lb4-v41-s2/site
[[ $(realpath "$runtime") == "$runtime" && -r "$runtime/ttnn/build/lib/lb4_s2.so" ]]
export PYTHONPATH="$PWD:$runtime" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
if [[ -n ${DSV41_PREFLIGHT_RANK:-} ]]; then
    exec python3 -B -s -m models.demos.deepseek_v41_flash_v50_s2.utils.weight_audit --rank "$rank" --preflight
fi

# Keep JIT outputs and per-user runtime caches outside the shared installation.
export XDG_CACHE_HOME="$HOME/.cache/dsv41_s2"
export TT_METAL_CACHE="$XDG_CACHE_HOME"
export LD_PRELOAD="$runtime/ttnn/build/lib/lb4_s2.so"
export TT_METAL_RUNTIME_ROOT="$runtime/ttnn"
export TT_MESH_GRAPH_DESC_PATH="$pkg/config/mesh.textproto"
export TT_MESH_ID="$rank" TT_MESH_HOST_RANK=0 TT_METAL_MPI_INIT=always
export TT_METAL_CLUSTER_ID="lb4-v41-r$rank"
exec python3 -B -s -u -m models.demos.deepseek_v41_flash_v50_s2.demo.demo "$@"
