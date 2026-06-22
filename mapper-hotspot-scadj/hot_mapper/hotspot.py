# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import networkx as nx

from itertools import compress
from statsmodels import robust
from scipy.spatial import distance
from scipy.cluster import hierarchy
from scipy.stats import mannwhitneyu

import matplotlib.pyplot as plt
import matplotlib as mpl

import hot_mapper.utils as utils
import hot_mapper.visualisation as hmv
from hot_mapper.evaluate import compute_SC_adj


class HotspotSearch:
    def __init__(self, mapper_graph, attribute_function, samples_in_nodes, text: bool = True):
        if hasattr(mapper_graph, "graph") and hasattr(mapper_graph, "samples_in_nodes"):
            self._mapper = mapper_graph
            self.graph = mapper_graph.graph
        elif isinstance(mapper_graph, nx.Graph):
            self._mapper = None
            self.graph = mapper_graph
        else:
            raise TypeError("mapper_graph phải là MapperGraph hoặc networkx.Graph")

        self.samples_in_nodes = samples_in_nodes

        if len(attribute_function) == samples_in_nodes.shape[0]:
            self.node_attribute = utils.colour_nodes_by_attribute(
                samples_in_nodes, attribute_function
            )
        elif len(attribute_function) == samples_in_nodes.shape[1]:
            self.node_attribute = attribute_function
        else:
            raise ValueError("attribute_function phải có độ dài bằng số sample HOẶC số node")

        self.hotspots: list[list[int]] = []
        self.scadj: float | None = None
        self.p_value: float | None = None
        self.text = text

    def _calculate_edge_weights(self):
        edge_weights = {}
        graph_copy = self.graph.copy()
        for e in graph_copy.edges():
            diff = abs(self.node_attribute[e[0]] - self.node_attribute[e[1]])
            graph_copy[e[0]][e[1]]["weight"] = diff
            edge_weights[(e[0], e[1])] = diff
        return edge_weights

    def _seperate_graph_connected_components(self, graph):
        return {i: graph.subgraph(c).copy() for i, c in enumerate(nx.connected_components(graph))}

    def _sort_subgraph_edge_weights(self, subgraph, edge_weights):
        subgraph_edge_weights = {}
        for e in subgraph.edges:
            if e in edge_weights:
                subgraph_edge_weights[e] = edge_weights[e]
            else:
                er = (e[1], e[0])
                if er in edge_weights:
                    subgraph_edge_weights[er] = edge_weights[er]

        subgraph_edge_weights_sorted = {
            k: v for k, v in sorted(subgraph_edge_weights.items(), key=lambda item: item[1])
        }
        return subgraph_edge_weights_sorted

    def _identify_edge_cut_off(self, subgraph, edge_weights, plot_dendrogram: bool = False):
        if len(subgraph.nodes) == 1:
            return 1.0

        edge_weights_sorted = self._sort_subgraph_edge_weights(subgraph, edge_weights)

        a = pd.DataFrame(1.0, index=subgraph.nodes, columns=subgraph.nodes)
        for (u, v), w in edge_weights_sorted.items():
            a.loc[u, v] = w
            a.loc[v, u] = w
            a.loc[u, u] = 0.0
            a.loc[v, v] = 0.0

        dists = distance.squareform(a.values)
        Z = hierarchy.linkage(dists)

        ew = list(edge_weights_sorted.values())
        if len(ew) <= 2:
            cutoff = max(ew) if ew else 1.0
        else:
            diffs = [j - i for i, j in zip(ew[:-1], ew[1:])]
            m = max(diffs)
            cut_idx = diffs.index(m)
            cutoff = ew[cut_idx] + 0.5 * m

        if plot_dendrogram:
            labels = list(subgraph.nodes())
            node_colours = [self.node_attribute[i] for i in labels]
            cmap = mpl.cm.viridis
            norm = mpl.colors.Normalize(vmin=min(self.node_attribute), vmax=max(self.node_attribute))
            colouring = cmap(norm(node_colours))
            vir_col = {str(v): colouring[i] for i, v in enumerate(labels)}
            hierarchy.dendrogram(
                Z,
                labels=list(labels),
                color_threshold=cutoff,
                above_threshold_color="grey",
            )
            ax = plt.gca()
            xlbls = ax.get_xmajorticklabels()
            for lbl in xlbls:
                lbl.set_color(vir_col[lbl.get_text()])
            plt.show()

        return cutoff

    def _identify_attribute_clusters_below_cutoff(self, subgraph, edge_weights, cutoff):
        edge_weights_sorted = self._sort_subgraph_edge_weights(subgraph, edge_weights)
        graph_copy = subgraph.copy()
        remove_edges = [e for e, w in edge_weights_sorted.items() if w > cutoff]
        graph_copy.remove_edges_from(remove_edges)
        communities = self._seperate_graph_connected_components(graph_copy)
        return [list(g.nodes) for g in communities.values()]

    def _find_attribute_value_of_node_cluster(self, nodes):
        vals = [self.node_attribute[i] for i in nodes]
        return float(np.mean(vals))

    def _find_no_samples_in_nodes(self, nodes):
        return int(np.sum(self.samples_in_nodes[nodes].max(axis=1)))

    def _cluster_classification(
        self,
        subgraph,
        community_clusters,
        attribute_threshold,
        min_sample_size,
        attribute_extreme: str = "either",
    ):
        hotspot_class = [True] * len(community_clusters)
        component_nodes = list(subgraph.nodes)

        for i, cluster in enumerate(community_clusters):
            neighbours = list(np.setdiff1d(component_nodes, cluster))

            cluster_mean_attr = self._find_attribute_value_of_node_cluster(cluster)
            neigh_mean_attr = self._find_attribute_value_of_node_cluster(neighbours)

            cluster_size = self._find_no_samples_in_nodes(cluster)
            neigh_size = self._find_no_samples_in_nodes(neighbours)

            if cluster_size < min_sample_size:
                hotspot_class[i] = False
                continue

            mad_threshold = robust.mad([cluster_size, neigh_size], c=1)
            if (neigh_size - cluster_size) < mad_threshold:
                hotspot_class[i] = False
                continue

            low_check = neigh_mean_attr < cluster_mean_attr
            high_check = neigh_mean_attr > cluster_mean_attr
            att_small_diff = abs(neigh_mean_attr - cluster_mean_attr) < attribute_threshold

            extreme_options = {
                "lower": any([att_small_diff, low_check]),
                "higher": any([att_small_diff, high_check]),
                "either": att_small_diff,
            }
            if extreme_options[attribute_extreme]:
                hotspot_class[i] = False

        return list(compress(community_clusters, hotspot_class))

    def search_graph(
        self,
        attribute_threshold,
        min_sample_size,
        attribute_extreme: str = "either",
        plot_dendrogram: bool = False,
    ):
        edge_weights = self._calculate_edge_weights()
        subgraphs = self._seperate_graph_connected_components(self.graph)

        cutoffs = {
            i: self._identify_edge_cut_off(
                subgraph=subgraphs[i],
                edge_weights=edge_weights,
                plot_dendrogram=plot_dendrogram,
            )
            for i in subgraphs
        }

        community_clusters = {
            i: self._identify_attribute_clusters_below_cutoff(
                subgraph=subgraphs[i],
                edge_weights=edge_weights,
                cutoff=cutoffs[i],
            )
            for i in subgraphs
        }

        hotspot_clusters = {
            i: self._cluster_classification(
                subgraph=subgraphs[i],
                community_clusters=community_clusters[i],
                attribute_threshold=attribute_threshold,
                min_sample_size=min_sample_size,
                attribute_extreme=attribute_extreme,
            )
            for i in subgraphs
        }

        hotspots = [cluster for clist in hotspot_clusters.values() for cluster in clist]
        self.hotspots = hotspots
        if self.text:
            print(f"Found {len(hotspots)} hotspot clusters.")
        return hotspots

    def compute_scadj(
        self,
        data: np.ndarray,
        lens_per_sample: np.ndarray,
        intervals: int,
        overlap: float,
        clustering_algorithm,
        N: int = 100,
        alpha: float = 0.85,
        w1: float = 0.5,
        w2: float = 0.5,
    ):
        if self._mapper is not None:
            mapper = self._mapper
        else:
            class _MapperWrapper:
                def __init__(self, G, samples_in_nodes, intervals, overlap, clustering_algorithm):
                    self.graph = G
                    self.samples_in_nodes = samples_in_nodes
                    self.intervals = intervals
                    self.overlap = overlap
                    self.clustering_algorithm = clustering_algorithm

            mapper = _MapperWrapper(
                self.graph,
                self.samples_in_nodes,
                intervals,
                overlap,
                clustering_algorithm,
            )

        self.scadj = compute_SC_adj(
            data,
            mapper,
            lens_per_sample,
            intervals=intervals,
            overlap=overlap,
            clustering_algorithm=clustering_algorithm,
            N=N,
            alpha=alpha,
            w1=w1,
            w2=w2,
        )
        return self.scadj

    def compute_hotspot_pvalue(
        self,
        alternative: str = "two-sided",
    ):
        if not self.hotspots:
            raise ValueError(
                "Chưa có hotspot nào trong self.hotspots. "
                "Hãy chạy hs.search_graph(...) trước khi tính p-value."
            )

        hotspot_nodes = {node for cluster in self.hotspots for node in cluster}
        group_hot = np.array([self.node_attribute[node] for node in hotspot_nodes])

        nonhot_nodes = [node for node in self.graph.nodes() if node not in hotspot_nodes]
        if len(nonhot_nodes) == 0:
            raise ValueError(
                "Không còn node nào ngoài các hotspot (graph = toàn hotspot), "
                "không thể so sánh để tính p-value."
            )

        group_non = np.array([self.node_attribute[node] for node in nonhot_nodes])

        stat, p_val = mannwhitneyu(group_hot, group_non, alternative=alternative)

        stat = float(stat)
        p_val = float(p_val)
        self.p_value = p_val

        if self.text:
            print(
                f"Hotspot attribute p-value (Mann–Whitney, node-level) = {p_val:.6g} "
                f"(U={stat:.4g}, n_hot={len(group_hot)}, n_rest={len(group_non)}, "
                f"alternative='{alternative}')"
            )

        return stat, p_val, (group_hot, group_non)

    def compute_hotspot_survival_pvalue(
        self,
        time: np.ndarray,
        event: np.ndarray,
        hotspot_nodes: list[int] | None = None,
        min_sample_size: int = 5,
    ):
        try:
            from lifelines.statistics import logrank_test
        except ImportError as e:
            raise ImportError(
                "Cần cài lifelines để dùng compute_hotspot_survival_pvalue:\n"
                "    pip install lifelines"
            ) from e

        if hotspot_nodes is None:
            if not self.hotspots:
                raise ValueError("Chưa có hotspot nào trong self.hotspots. Hãy chạy search_graph trước.")
            hotspot_nodes = self.hotspots[0]

        hotspot_nodes = list(hotspot_nodes)

        time = np.asarray(time)
        event = np.asarray(event)

        if time.shape[0] != self.samples_in_nodes.shape[0]:
            raise ValueError(
                "time phải có cùng số phần tử với số sample trong samples_in_nodes (số dòng)."
            )
        if event.shape[0] != self.samples_in_nodes.shape[0]:
            raise ValueError(
                "event phải có cùng số phần tử với số sample trong samples_in_nodes (số dòng)."
            )

        hotspot_mask = self.samples_in_nodes[hotspot_nodes].max(axis=1).values.astype(bool)

        time_hot = time[hotspot_mask]
        event_hot = event[hotspot_mask]

        time_rest = time[~hotspot_mask]
        event_rest = event[~hotspot_mask]

        if len(time_hot) < min_sample_size:
            raise ValueError(
                f"Hotspot quá nhỏ để tính log-rank (n={len(time_hot)} < min_sample_size={min_sample_size})."
            )

        if len(time_rest) < min_sample_size:
            raise ValueError(
                f"Neighbourhood quá nhỏ để tính log-rank (n={len(time_rest)} < min_sample_size={min_sample_size})."
            )

        result = logrank_test(
            time_hot,
            time_rest,
            event_observed_A=event_hot,
            event_observed_B=event_rest,
        )

        p_val = float(result.p_value)

        if self.text:
            print(
                f"Hotspot survival p-value (log-rank, hotspot vs rest) = {p_val:.6g} "
                f"[n_hotspot={len(time_hot)}, n_rest={len(time_rest)}]"
            )

        return p_val

    def visualise_hotspots_in_graph(self, size: int = 10, style: int = 1, labels: bool = False):
        if not self.hotspots:
            print("No hotspots to visualise.")
            return

        print("Hotspot clusters (node indices):", self.hotspots)
        hmv.draw_graph(
            mapper_graph=self.graph,
            attribute_function=self.node_attribute,
            samples_in_nodes=self.samples_in_nodes,
            hotspot_nodes=self.hotspots,
            size=size,
            style=style,
            labels=labels,
        )
