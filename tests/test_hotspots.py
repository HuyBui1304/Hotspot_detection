import networkx as nx
import numpy as np

from hotspot_mapper import MapperResult, detect_hotspots, node_attribute_means


def _result() -> MapperResult:
    graph = nx.path_graph(10)
    memberships = tuple(np.array([index]) for index in range(10))
    return MapperResult(graph, memberships, ((0.0, 1.0),), (tuple(range(10)),))


def test_node_attribute_means_uses_memberships() -> None:
    memberships = (np.array([0, 1]), np.array([2]))
    assert np.allclose(node_attribute_means([2, 4, 9], memberships), [3, 9])


def test_detect_hotspots_finds_distinct_end_region() -> None:
    attributes = np.array([10, 10, 10, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    hotspots = detect_hotspots(
        _result(),
        attributes,
        alpha=0.1,
        max_hops=2,
        max_region_fraction=0.4,
    )
    assert hotspots
    assert hotspots[0].nodes == (0, 1, 2)
    assert hotspots[0].mean_inside > hotspots[0].mean_outside

