# SPDX-License-Identifier: Apache-2.0
"""MLA projection, rotary tables and paged or sliding-window attention."""

KV_SOURCES = (2, 8, 14, 20)


def attention(graph, layer):
    # A single set of tree positions drives all 40 layers. The four compressor
    # owners also write the pending keys that the accepted path will commit.
    if not graph.draft:
        nodes = graph.blocks[f"attention.{layer}"]
        weights = {p for _, ports, *_ in nodes for p in ports if isinstance(p, str)}
        required = {f"layers.{layer}.{key}" for key in ("qkv", "qb", "oa", "ob")}
        if not required <= weights or f"rows.{layer}.win" not in weights:
            raise ValueError(f"Missing projection or window for layer {layer}")
        if (layer in KV_SOURCES) != (f"layers.{layer}.compressor" in weights):
            raise ValueError(f"Unexpected compressor owner at layer {layer}")
    graph.run("attention", layer)


def commit(graph):
    # Compact the four per-rank window rings, append KV and index pages, then
    # update the three Draft histories using the winning Target hidden states.
    graph.run("cache")
    graph.run("history")
