# SPDX-License-Identifier: Apache-2.0
"""One BFP8 vocabulary projection, with separate Target and Draft reductions."""


def project(graph):
    mm, *reduction = graph.blocks["head"]
    if mm[:2] != ["matmul", ["head_in_tile", "head"]] or mm[2]["compute_kernel_config"] != "%HiFi2":
        raise ValueError("Both heads require the shared HiFi2 projection")
    if graph.draft:
        reader = "draft/vote_reader"
        if sum(op[0].startswith(reader + ".") for op in reduction) != 5:
            raise ValueError("Missing dependent Draft slots")
    graph.run("head")
    if not graph.draft:
        graph.run("verify")
