"""
Metrics & stability checks for hot_mapper graphs (compatible with the user's repo).

This module re-implements the functionality you pasted (SC / persistence
features / bootstrap) so it works directly with the classes in:
- hot_mapper.mapper.MapperGraph
- hot_mapper.random_lens.Lens
- hot_mapper.hotspot.HotspotSearch (optional for visual checks)

Key differences from the original snippet you sent:
- Works with NetworkX graphs produced by hot_mapper (no KeplerMapper dicts).
- Consumes `samples_in_nodes` (DataFrame) from MapperGraph to compute SC.
- Uses the lens values *per node* (mean of sample-level lens in the node)
  when computing topological features (CCs, loops, up/down branches).

Author: you + ChatGPT
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Sequence, Tuple, Optional

import networkx as nx
from scipy.sparse.csgraph import connected_components

# Optional dependency; only required for bottleneck distance
try:
    from gudhi import bottleneck_distance  # type: ignore
    _HAS_GUDHI = True
except Exception:  # pragma: no cover
    _HAS_GUDHI = False

from sklearn.metrics import silhouette_samples

# Your repo
from hot_mapper.mapper import MapperGraph
from hot_mapper.random_lens import Lens as RandomLens


# -----------------------------
# Silhouette over Mapper nodes
# -----------------------------

def _labels_and_sample_index_from_samples_in_nodes(samples_in_nodes: pd.DataFrame) -> Tuple[List[int], List[int]]:
    """Flatten node memberships into per-row sample indices and per-row node labels.

    We follow your original approach: each (sample, node) membership becomes
    *one row* in the dataset; samples may appear multiple times if they
    belong to multiple nodes.
    """
    ele_list: List[int] = []
    r_list: List[int] = []

    for node_id, col in enumerate(samples_in_nodes.columns):
        members = samples_in_nodes.index[samples_in_nodes[col] == 1].tolist()
        ele_list.extend(members)
        r_list.extend([node_id] * len(members))
    return ele_list, r_list


def get_SC_from_mapper(X: np.ndarray,
                        samples_in_nodes: pd.DataFrame,
                        norm: int = 0,
                        k: int = 3) -> float:
    """Compute silhouette coefficient across Mapper *nodes*.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Original high-dimensional data.
    samples_in_nodes : DataFrame
        Columns are node IDs, rows are sample indices, values in {0,1}.
    norm : 0|1
        If 1, rescale SC to [0,1] via (SC+1)/2.
    k : int
        Decimal places to round the score.
    """
    ele_list, r_list = _labels_and_sample_index_from_samples_in_nodes(samples_in_nodes)
    l = len(ele_list)
    if l == 0:
        return float('nan')

    new_data = X[ele_list, :]
    labels = np.array(r_list, dtype=int)

    # Handle degenerate case with < 2 clusters
    if len(np.unique(labels)) < 2:
        sc = -1.0  # worst-case definition
    else:
        scores = silhouette_samples(new_data, labels)
        sc = float(np.mean(scores))

    sc = round(sc, k)
    if norm == 0:
        return sc
    elif norm == 1:
        return (sc + 1.0) / 2.0
    else:
        raise ValueError("norm must be 0 or 1")


# -------------------------------------------------------------
# Topological features on the 1‑skeleton (NetworkX integration)
# -------------------------------------------------------------

def _node_scalar_from_lens(samples_in_nodes: pd.DataFrame,
                           lens_per_sample: np.ndarray) -> Dict[int, float]:
    """Average per-node scalar from sample-level lens values.

    Returns
    -------
    dict: {node_id -> mean lens value over its member samples}
    """
    vals: Dict[int, float] = {}
    for node_id, col in enumerate(samples_in_nodes.columns):
        members = samples_in_nodes.index[samples_in_nodes[col] == 1].tolist()
        if len(members) == 0:
            vals[node_id] = float('nan')
        else:
            vals[node_id] = float(np.mean(lens_per_sample[members]))
    return vals


def _nx_adj_matrix(G: nx.Graph, node_order: List[int]) -> np.ndarray:
    n = len(node_order)
    idx = {node: i for i, node in enumerate(node_order)}
    A = np.zeros((n, n), dtype=float)
    for u, v in G.edges():
        i, j = idx[u], idx[v]
        A[i, j] = 1.0
        A[j, i] = 1.0
    return A


def _find(i: int, parents: np.ndarray) -> int:
    # Path compression find
    if parents[i] != i:
        parents[i] = _find(parents[i], parents)
    return int(parents[i])


def _union(i: int, j: int, parents: np.ndarray, f: Sequence[float]):
    # Union by function value (lower attaches under lower)
    if f[i] <= f[j]:
        parents[j] = i
    else:
        parents[i] = j


def compute_topological_features_for_mapper(G: nx.Graph,
                                            samples_in_nodes: pd.DataFrame,
                                            lens_per_sample: np.ndarray,
                                            threshold: float = 0.0
                                            ) -> Tuple[List[Tuple[int, Tuple[float, float]]], List[List[int]]]:
    """Compute CCs, loops, and up/down branches using the 1‑skeleton.

    Parameters
    ----------
    G : nx.Graph
        Mapper 1‑skeleton.
    samples_in_nodes : DataFrame
        Column-per-node membership, as produced by MapperGraph.
    lens_per_sample : array-like
        The lens values for each original sample (shape (n_samples,)).
    threshold : float
        Discard features smaller than `threshold` in function range.

    Returns
    -------
    dgm : list[(dim, (a,b))]
        Features and their scalar function range [a,b]. dim=0 for CC/branches,
        dim=1 for loops.
    bnds : list[list[node_id]]
        The set of node ids supporting each feature.
    """
    # 1) Node scalar function (mean lens value of member samples)
    f_node = _node_scalar_from_lens(samples_in_nodes, lens_per_sample)

    node_list = list(G.nodes())
    n = len(node_list)
    name2idx = {node: i for i, node in enumerate(node_list)}
    idx2name = {i: node for node, i in name2idx.items()}

    # 2) Connected components
    A = _nx_adj_matrix(G, node_list)
    _, ccs = connected_components(A, directed=False)

    dgm: List[Tuple[int, Tuple[float, float]]] = []
    bnd: List[List[int]] = []

    for cc_id in np.unique(ccs):
        pts = np.argwhere(ccs == cc_id).flatten().tolist()
        vals = [f_node[idx2name[p]] for p in pts]
        a, b = float(np.nanmin(vals)), float(np.nanmax(vals))
        if abs(b - a) >= threshold:
            dgm.append((0, (a, b)))
            bnd.append([idx2name[p] for p in pts])

    # 3) Loops (cycle basis)
    try:
        cycles = nx.cycle_basis(G)
        for cyc in cycles:
            vals = [f_node[node] for node in cyc]
            a, b = float(np.nanmin(vals)), float(np.nanmax(vals))
            if abs(b - a) >= threshold:
                dgm.append((1, (a, b)))
                bnd.append(list(cyc))
    except Exception:
        pass  # networkx not available or graph too small

    # 4) Branches via 0D persistence on the graph and scalar f_node
    #    (same logic as your original implementation)
    lfunc = np.array([f_node[idx2name[i]] for i in range(n)], dtype=float)

    def _branches(lfunction: np.ndarray, invert: bool = False):
        lf = -lfunction if invert else lfunction
        order = np.argsort(lf)
        inv_order = np.zeros(n, dtype=int)
        inv_order[order] = np.arange(n)

        parents = -np.ones(n, dtype=int)
        pers_diag: Dict[int, int] = {}
        pers_set: Dict[int, List[int]] = {}
        visited: Dict[int, bool] = {}

        for step in range(n):
            cur = order[step]
            # neighbors with lower or equal order
            neigh = np.where(A[cur] == 1.0)[0]
            lower = [nb for nb in neigh if inv_order[nb] <= step]

            if len(lower) == 0:
                parents[cur] = cur
            else:
                # find pg: parent with min lf
                neigh_parents = [
                    _find(nb, parents) for nb in lower
                ]
                min_idx = int(np.argmin([lf[p] for p in neigh_parents]))
                pg = neigh_parents[min_idx]
                parents[cur] = pg

                for nb in lower:
                    pn = _find(nb, parents)
                    val = lf[pn]
                    pers_set[pn] = []
                    if pn != pg:
                        for v in order[:step]:
                            if _find(v, parents) == pn:
                                if v not in visited:
                                    visited[v] = True
                                    pers_set[pn].append(v)
                        pers_set[pn].append(cur)
                        if abs(lf[pn] - lf[cur]) >= threshold:
                            pers_diag[pn] = cur
                            _union(pg, pn, parents, lf)

        out_dgm: List[Tuple[int, Tuple[float, float]]] = []
        out_bnd: List[List[int]] = []
        for key, val in pers_diag.items():
            if not invert:  # downbranch
                out_dgm.append((0, (float(lf[key]), float(lf[val]))))
            else:           # upbranch
                out_dgm.append((0, (float(-lf[val]), float(-lf[key]))))
            out_bnd.append([idx2name[v] for v in pers_set.get(key, [])])
        return out_dgm, out_bnd

    dgm_d, bnd_d = _branches(lfunc, invert=False)
    dgm_u, bnd_u = _branches(lfunc, invert=True)
    dgm.extend(dgm_d + dgm_u)
    bnd.extend(bnd_d + bnd_u)

    return dgm, bnd


# -------------------------------------------------
# Bootstrap stability (bottleneck distance measure)
# -------------------------------------------------

def bootstrap_topological_features_for_mapper(
    X: np.ndarray,
    lens_per_sample: np.ndarray,
    dgm_ref: List[Tuple[int, Tuple[float, float]]],
    intervals: int,
    overlap: float,
    clustering_algorithm,
    N: int = 100
) -> np.ndarray:
    """Empirical distribution of bottleneck distances via bootstrap.

    Notes
    -----
    Requires Gudhi installed; if unavailable, raises a clear error.
    """
    if not _HAS_GUDHI:
        raise ImportError("gudhi is required for bottleneck distance. Please install gudhi.")

    n = len(lens_per_sample)
    dists: List[float] = []

    # Turn reference dgm into an array of [a,b] points
    D_ref = np.array([[p[1][0], p[1][1]] for p in dgm_ref], dtype=float)

    for _ in range(N):
        idxs = np.random.choice(n, size=n, replace=True)
        Xb = X[idxs, :]
        fb = lens_per_sample[idxs]

        mapper = MapperGraph(
            data=Xb,
            lens_function=fb,
            intervals=intervals,
            overlap=overlap,
            clustering_algorithm=clustering_algorithm,
            text=False,
        )
        mapper.build_graph()
        dgm_b, _ = compute_topological_features_for_mapper(
            mapper.graph, mapper.samples_in_nodes, fb, threshold=0.0
        )
        D_b = np.array([[p[1][0], p[1][1]] for p in dgm_b], dtype=float)
        d = bottleneck_distance(D_ref, D_b)
        dists.append(float(d))

    return np.sort(np.array(dists))


def distance_from_confidence(distribution: np.ndarray, alpha: float = 0.95) -> float:
    """Quantile distance threshold at confidence level alpha."""
    if len(distribution) == 0:
        return float('nan')
    k = int(alpha * len(distribution))
    k = min(max(k, 0), len(distribution) - 1)
    return float(distribution[k])


def compute_TSR(dgm: List[Tuple[int, Tuple[float, float]]], d: float) -> float:
    """Topological signal rate: fraction of points further than ±2d from diagonal."""
    if len(dgm) == 0:
        return 0.0
    pts = np.array([[p[1][0], p[1][1]] for p in dgm], dtype=float)
    deltas = pts[:, 1] - pts[:, 0]
    mask = (deltas >= 2 * d) | (deltas <= -2 * d)
    return float(np.mean(mask))


def compute_SC_adj(
    X: np.ndarray,
    mapper: MapperGraph,
    lens_per_sample: np.ndarray,
    intervals: int,
    overlap: float,
    clustering_algorithm,
    N: int = 100,
    alpha: float = 0.85,
    w1: float = 0.5,
    w2: float = 0.5,
) -> float:
    """Adjusted silhouette that blends structure (SC) and topology (TSR).

    SC_adj = w1 * SC_norm + w2 * TSR
    """
    dgm, _ = compute_topological_features_for_mapper(
        mapper.graph, mapper.samples_in_nodes, lens_per_sample, threshold=0.0
    )
    distribution = bootstrap_topological_features_for_mapper(
        X, lens_per_sample, dgm, intervals, overlap, clustering_algorithm, N=N
    )
    d = distance_from_confidence(distribution, alpha)
    tsr = compute_TSR(dgm, d)
    sc = get_SC_from_mapper(X, mapper.samples_in_nodes, norm=0)
    sc_norm = get_SC_from_mapper(X, mapper.samples_in_nodes, norm=1)
    sc_adj = w1 * sc_norm + w2 * tsr
    print(f"SC:{sc}")
    print(f"SC_norm:{sc_norm}")
    print(f"TSR:{tsr}")
    print(f"SC_adj:{sc_adj}")
    return float(sc_adj)


# -----------------
# Quick usage demo
# -----------------
if __name__ == "__main__":
    # Minimal smoke test on random data
    from sklearn.cluster import DBSCAN

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))

    # Build a random linear lens from the repo helper
    lens_info = RandomLens(X, nonzero_features=3)
    f = lens_info["lens"]

    mapper = MapperGraph(
        data=X,
        lens_function=f,
        intervals=8,
        overlap=0.5,
        clustering_algorithm=DBSCAN(eps=0.5, min_samples=3),
        text=False,
    )
    mapper.build_graph()

    # Scores
    sc = get_SC_from_mapper(X, mapper.samples_in_nodes, norm=0)
    print("Silhouette:", sc)

    dgm, bnd = compute_topological_features_for_mapper(mapper.graph, mapper.samples_in_nodes, f)
    print("#features:", len(dgm))

    # Bootstrap only if gudhi is present
    if _HAS_GUDHI:
        dist = bootstrap_topological_features_for_mapper(
            X, f, dgm, intervals=8, overlap=0.5, clustering_algorithm=DBSCAN(eps=0.5, min_samples=3), N=10
        )
        print("Quantiles:", np.quantile(dist, [0.5, 0.95]))

        sc_adj = compute_SC_adj(
            X, mapper, f, intervals=8, overlap=0.5,
            clustering_algorithm=DBSCAN(eps=0.5, min_samples=3),
            N=10,
        )
        print("SC_adj:", sc_adj)
