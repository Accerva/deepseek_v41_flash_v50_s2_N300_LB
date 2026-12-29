# SPDX-License-Identifier: Apache-2.0
"""Four residual streams and 20 parallel Sinkhorn iterations per boundary."""


def mix(graph, boundary):
    # Attention and experts alternate. The last norm has no next mixing matrix.
    depth = 3 if graph.draft else 40
    if not 0 <= boundary <= 2 * depth or len(graph.controls) != 2 * depth:
        raise ValueError("Invalid mHC stream")
    if boundary < 2 * depth and len(graph.controls[boundary]) != 27:
        raise ValueError("Incomplete scale/bias coefficients")
    graph.boundary = boundary
    graph.run("mhc", boundary)
