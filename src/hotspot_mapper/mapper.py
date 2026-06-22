"""Construction of Mapper graphs from covers and local clustering."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClusterMixin, clone

from .covers import Cover, Interval


@dataclass(frozen=True)
class MapperResult:
    """A Mapper graph and the sample membership represented by each node."""

    graph: nx.Graph
    memberships: tuple[NDArray[np.int64], ...]
    intervals: tuple[Interval, ...]
    nodes_by_interval: tuple[tuple[int, ...], ...]

    def membership_matrix(self, n_samples: int) -> NDArray[np.bool_]:
        matrix = np.zeros((len(self.memberships), n_samples), dtype=bool)
        for node, indices in enumerate(self.memberships):
            matrix[node, indices] = True
        return matrix


def build_mapper(
    data: ArrayLike,
    lens: ArrayLike,
    cover: Cover,
    clusterer: ClusterMixin,
) -> MapperResult:
    """Build a Mapper graph.

    Samples are clustered independently in each cover preimage. Noise samples
    (label ``-1``) are omitted. Nodes share an edge when their clusters contain
    at least one common sample.
    """
    points = np.asarray(data, dtype=float)
    lens_values = np.asarray(lens, dtype=float).reshape(-1)
    if points.ndim != 2:
        raise ValueError("data must be a two-dimensional array")
    if points.shape[0] != lens_values.size:
        raise ValueError("data and lens must contain the same number of samples")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(lens_values)):
        raise ValueError("data and lens must contain only finite values")

    intervals = cover.fit_intervals(lens_values)
    memberships: list[NDArray[np.int64]] = []
    nodes_by_interval: list[tuple[int, ...]] = []
    graph = nx.Graph()

    for interval_index, (low, high) in enumerate(intervals):
        sample_ids = np.flatnonzero((lens_values >= low) & (lens_values <= high))
        interval_nodes: list[int] = []
        if sample_ids.size >= 2:
            labels = clone(clusterer).fit_predict(points[sample_ids])
            for label in sorted(set(labels) - {-1}):
                members = sample_ids[labels == label].astype(np.int64)
                node = len(memberships)
                memberships.append(members)
                interval_nodes.append(node)
                graph.add_node(
                    node,
                    interval=interval_index,
                    cluster=int(label),
                    size=int(members.size),
                )
        nodes_by_interval.append(tuple(interval_nodes))

    member_sets = [set(members.tolist()) for members in memberships]
    for left in range(len(member_sets)):
        for right in range(left + 1, len(member_sets)):
            if member_sets[left].intersection(member_sets[right]):
                graph.add_edge(left, right)

    return MapperResult(
        graph=graph,
        memberships=tuple(memberships),
        intervals=tuple(intervals),
        nodes_by_interval=tuple(nodes_by_interval),
    )

