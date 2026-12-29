# SPDX-License-Identifier: Apache-2.0
"""EP32 routed experts. Dispatch and combine both use the same TP8 sockets."""


def experts(graph, layer):
    if graph.draft:
        graph.run("experts", layer)
        return
    # Dispatch includes the shared branch. Gather produces face pairs directly
    # for the 16 CSR workers. The last layers transfer the BFP8 activations.
    compressed = layer >= 40 - graph.model.profile.tail_layers
    ops = [n[0].split(".")[0] for n in graph.blocks[f"experts.{layer}"]]
    expected = [
        "moe/split_reader",
        "moe/rank_pair",
        "ccl/dispatch_header",
        "ccl/gather_pack",
        "moe/csr_map",
        "moe/w13_burst",
        "moe/w2_burst",
        "ccl/combine_bfp8" if compressed else "ccl/combine",
    ]
    if ops[:8] != expected or "all_gather" in ops:
        raise ValueError(f"Incorrect expert dispatch or precision at layer {layer}")
    graph.run("experts", layer)
