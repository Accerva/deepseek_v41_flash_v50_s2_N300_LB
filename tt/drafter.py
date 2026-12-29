# SPDX-License-Identifier: Apache-2.0
"""Three DSpark layers and five causally dependent Markov proposals."""

from . import lm_head, mhc, mla, moe


def propose(graph):
    graph.begin()
    graph.run("input")
    for layer in range(3):
        mhc.mix(graph, 2 * layer)
        mla.attention(graph, layer)
        mhc.mix(graph, 2 * layer + 1)
        moe.experts(graph, layer)
    mhc.mix(graph, 6)
    lm_head.project(graph)
    graph.end()
