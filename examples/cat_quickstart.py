"""Build a distribution-guided Mapper graph for the included Cat point cloud."""

from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from hotspot_mapper import GaussianMixtureCover, build_mapper, detect_hotspots


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "mapper-hotspot-scadj" / "cat" / "cat-reference.csv"
    data = np.loadtxt(path, delimiter=",")
    scaled = StandardScaler().fit_transform(data)
    lens = PCA(n_components=1, random_state=42).fit_transform(scaled).ravel()

    result = build_mapper(
        scaled,
        lens,
        GaussianMixtureCover(n_components=7, alpha=0.01),
        DBSCAN(eps=0.15, min_samples=3),
    )
    hotspots = detect_hotspots(result, lens, max_hops=1)
    print(
        f"nodes={result.graph.number_of_nodes()} "
        f"edges={result.graph.number_of_edges()} hotspots={len(hotspots)}"
    )
    for index, hotspot in enumerate(hotspots, start=1):
        print(
            f"hotspot {index}: nodes={hotspot.nodes}, "
            f"samples={len(hotspot.sample_ids)}, p={hotspot.p_value:.4g}"
        )


if __name__ == "__main__":
    main()

