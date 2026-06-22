"""Region-based statistical hotspot detection on Mapper graphs."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import mannwhitneyu

from .mapper import MapperResult


@dataclass(frozen=True)
class Hotspot:
    """A connected, statistically distinct Mapper region."""

    nodes: tuple[int, ...]
    sample_ids: tuple[int, ...]
    statistic: float
    p_value: float
    mean_inside: float
    mean_outside: float


def node_attribute_means(
    attributes: ArrayLike, memberships: tuple[NDArray[np.int64], ...]
) -> NDArray[np.float64]:
    """Aggregate sample-level attributes to node-level means."""
    values = np.asarray(attributes, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("attributes must contain only finite values")
    invalid_membership = any(
        indices.size == 0 or indices.min() < 0 or indices.max() >= values.size
        for indices in memberships
    )
    if invalid_membership:
        raise ValueError("memberships contain invalid sample indices")
    return np.asarray([values[indices].mean() for indices in memberships])


def _region(graph: nx.Graph, seed: int, max_hops: int) -> tuple[int, ...]:
    distances = nx.single_source_shortest_path_length(graph, seed, cutoff=max_hops)
    return tuple(sorted(distances))


def detect_hotspots(
    result: MapperResult,
    attributes: ArrayLike,
    *,
    alpha: float = 0.05,
    max_hops: int = 1,
    min_region_nodes: int = 2,
    max_region_fraction: float = 0.5,
    alternative: str = "two-sided",
) -> list[Hotspot]:
    """Test connected seed neighborhoods against the remainder of the graph.

    Duplicate neighborhoods are tested once. Results are sorted by p-value. The
    The function reports unadjusted p-values; callers doing exploratory searches
    should consider a multiple-testing correction.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if max_hops < 0 or min_region_nodes < 1:
        raise ValueError("max_hops and min_region_nodes must be non-negative")
    if not 0 < max_region_fraction < 1:
        raise ValueError("max_region_fraction must be in (0, 1)")

    graph = result.graph
    node_values = node_attribute_means(attributes, result.memberships)
    if graph.number_of_nodes() < 2:
        return []

    hotspots: list[Hotspot] = []
    seen: set[tuple[int, ...]] = set()
    all_nodes = set(graph.nodes)
    for seed in graph.nodes:
        nodes = _region(graph, seed, max_hops)
        if nodes in seen:
            continue
        seen.add(nodes)
        region_too_small = len(nodes) < min_region_nodes
        region_too_large = len(nodes) > len(all_nodes) * max_region_fraction
        if region_too_small or region_too_large:
            continue
        outside = tuple(sorted(all_nodes.difference(nodes)))
        if not outside:
            continue
        inside_values = node_values[list(nodes)]
        outside_values = node_values[list(outside)]
        statistic, p_value = mannwhitneyu(
            inside_values, outside_values, alternative=alternative
        )
        if p_value < alpha:
            sample_ids = sorted(
                {int(i) for node in nodes for i in result.memberships[node]}
            )
            hotspots.append(
                Hotspot(
                    nodes=nodes,
                    sample_ids=tuple(sample_ids),
                    statistic=float(statistic),
                    p_value=float(p_value),
                    mean_inside=float(inside_values.mean()),
                    mean_outside=float(outside_values.mean()),
                )
            )
    return sorted(hotspots, key=lambda item: item.p_value)
