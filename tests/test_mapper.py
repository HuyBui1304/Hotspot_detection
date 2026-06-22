import numpy as np
from sklearn.cluster import DBSCAN

from hotspot_mapper import MapperResult, UniformCover, build_mapper


def test_build_mapper_connects_clusters_with_shared_samples() -> None:
    data = np.arange(6, dtype=float)[:, None]
    result = build_mapper(
        data,
        data[:, 0],
        UniformCover(2, overlap=0.5),
        DBSCAN(eps=1.1, min_samples=1),
    )
    assert isinstance(result, MapperResult)
    assert result.graph.number_of_nodes() == 2
    assert list(result.graph.edges()) == [(0, 1)]
    assert result.membership_matrix(len(data)).shape == (2, 6)


def test_build_mapper_omits_dbscan_noise() -> None:
    data = np.array([[0.0], [10.0]])
    result = build_mapper(
        data,
        data[:, 0],
        UniformCover(1),
        DBSCAN(eps=0.1, min_samples=2),
    )
    assert result.graph.number_of_nodes() == 0

