# -*- coding: utf-8 -*-

import hot_mapper.utils as hmu
import hot_mapper.visualisation as hmv
import hot_mapper.utils as utils
from hot_mapper.evaluate import compute_SC_adj  #  thêm để dùng công thức scadj chuẩn

import numpy as np
import networkx as nx
import pandas as pd
from statsmodels import robust
from itertools import compress
from scipy.spatial import distance
from scipy.cluster import hierarchy
import matplotlib as mpl
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({'font.size': 22})

# ----------------------hotspot class-------------------------------- #
class HotspotSearch:
    """The hotspot class searches a collection of interconnected nodes
    obtained from the Mapper graph, identifying any clusters of nodes that
    present anomalous attribute filter_values.
    """

    def __init__(self, mapper_graph, attribute_function, samples_in_nodes, text=True):
        self.graph = mapper_graph
        self.samples_in_nodes = samples_in_nodes
        self.scadj = None  #  lưu chỉ số scadj

        # Nếu attribute_function là giá trị cho từng sample → tính trung bình cho mỗi node
        if len(attribute_function) == samples_in_nodes.shape[0]:
            self.node_attribute = utils.colour_nodes_by_attribute(samples_in_nodes, attribute_function)
        elif len(attribute_function) == samples_in_nodes.shape[1]:
            self.node_attribute = attribute_function
        else:
            print(" attribute_function có kích thước không phù hợp!")

    def _calculate_edge_weights(self):
        """Tính trọng số cạnh = chênh lệch thuộc tính giữa 2 node."""
        edge_weights = {}
        graph_copy = self.graph.copy()
        for e in graph_copy.edges():
            node_difference = abs(self.node_attribute[e[0]] - self.node_attribute[e[1]])
            graph_copy[e[0]][e[1]]["weight"] = node_difference
            edge_weights[(e[0], e[1])] = node_difference
        return edge_weights

    def _seperate_graph_connected_components(self, graph):
        """Tách graph thành các thành phần liên thông."""
        connected_components = {i: graph.subgraph(c).copy() for i, c in enumerate(nx.connected_components(graph))}
        return connected_components

    def _sort_subgraph_edge_weights(self, subgraph, edge_weights):
        """Sắp xếp trọng số cạnh tăng dần."""
        subgraph_edge_weights = {}
        for k in subgraph.edges:
            try:
                subgraph_edge_weights[k] = edge_weights[k]
            except KeyError:
                k_rev = (k[1], k[0])
                subgraph_edge_weights[k_rev] = edge_weights[k_rev]
        subgraph_edge_weights_sorted = {k: v for k, v in sorted(subgraph_edge_weights.items(), key=lambda item: item[1])}
        return subgraph_edge_weights_sorted

    def _identify_edge_cut_off(self, subgraph, edge_weights, plot_dendrogram=False):
        """Tìm ngưỡng cutoff để chia subgraph thành các cụm nhỏ."""
        if len(subgraph.nodes) == 1:
            return 1

        edge_weights_sorted = self._sort_subgraph_edge_weights(subgraph, edge_weights)
        a = pd.DataFrame(1.0, index=subgraph.nodes, columns=subgraph.nodes)

        for i, j in edge_weights_sorted.items():
            u, v = i
            a.loc[u, v] = j
            a.loc[v, u] = j
            a.loc[u, u] = 0.0
            a.loc[v, v] = 0.0

        dists = distance.squareform(a)
        Z = hierarchy.linkage(dists)

        edge_differences = list(edge_weights_sorted.values())
        edge_difference_distances = [j - i for i, j in zip(edge_differences[:-2], edge_differences[1:])]

        try:
            m = max(edge_difference_distances)
            cut_index = edge_difference_distances.index(m)
        except ValueError:
            m, cut_index = 0, 0

        cutoff = edge_differences[cut_index] + m * 0.5

        if plot_dendrogram:
            lab = list(subgraph.nodes())
            graph_colours = {i: v for i, v in enumerate(self.node_attribute)}
            subgraph_colours = [graph_colours[i] for i in lab]
            cmap = mpl.cm.viridis
            norm = mpl.colors.Normalize(vmin=min(self.node_attribute), vmax=max(self.node_attribute))
            colouring = cmap(norm((subgraph_colours)))
            vir_col = {str(v): colouring[i] for i, v in enumerate(lab)}
            hierarchy.dendrogram(Z, labels=list(lab), color_threshold=cutoff, above_threshold_color="grey")
            ax = plt.gca()
            xlbls = ax.get_xmajorticklabels()
            for lbl in xlbls:
                lbl.set_color(vir_col[lbl.get_text()])
            plt.show()

        return cutoff

    def _identify_attribute_clusters_below_cutoff(self, subgraph, edge_weights, cutoff):
        """Tách graph thành các cụm theo cutoff."""
        edge_weights_sorted = self._sort_subgraph_edge_weights(subgraph, edge_weights)
        graph_copy = subgraph.copy()
        remove_edges = [i for i in edge_weights_sorted if edge_weights_sorted[i] > cutoff]
        for e1, e2 in remove_edges:
            graph_copy.remove_edge(e1, e2)
        communities = self._seperate_graph_connected_components(graph_copy)
        cluster_nodes = [list(cluster.nodes) for cluster in list(communities.values())]
        return cluster_nodes

    def _find_attribute_value_of_node_cluster(self, nodes):
        """Tính giá trị attribute trung bình của 1 cụm node."""
        node_attribute_values = [self.node_attribute[i] for n, i in enumerate(nodes)]
        return round(np.mean(node_attribute_values), 3)

    def _find_no_samples_in_nodes(self, nodes):
        """Tính số lượng sample trong cụm."""
        return np.sum(self.samples_in_nodes[nodes].max(axis=1))

    def _cluster_classification(self, subgraph, community_clusters, attribute_threshold, min_sample_size, attribute_extreme="either"):
        """Đánh giá cụm có phải hotspot không."""
        hotspot_class = [True] * len(community_clusters)
        component = subgraph.nodes

        for i, cluster in enumerate(community_clusters):
            neighbour = list(np.setdiff1d(component, cluster))
            cluster_mean_attribute = self._find_attribute_value_of_node_cluster(cluster)
            neighbour_mean_attribute = self._find_attribute_value_of_node_cluster(neighbour)
            cluster_sample_size = self._find_no_samples_in_nodes(cluster)
            neighbour_sample_size = self._find_no_samples_in_nodes(neighbour)

            if cluster_sample_size < min_sample_size:
                hotspot_class[i] = False

            mad_threshold = robust.mad([cluster_sample_size, neighbour_sample_size], c=1)
            if (neighbour_sample_size - cluster_sample_size) < mad_threshold:
                hotspot_class[i] = False

            low_check = (neighbour_mean_attribute < cluster_mean_attribute)
            high_check = (neighbour_mean_attribute > cluster_mean_attribute)
            att_check = abs(neighbour_mean_attribute - cluster_mean_attribute) < attribute_threshold
            extreme_options = {"lower": any([att_check, low_check]), "higher": any([att_check, high_check]), "either": att_check}

            if extreme_options[attribute_extreme]:
                hotspot_class[i] = False

        return list(compress(community_clusters, hotspot_class))

    def _calculate_scadj(self, data, lens, cover, type='d', cluster=None):
        """ Tính chỉ số SCAdj (Silhouette Adjusted Coefficient)."""
        try:
            scadj_value = compute_SC_adj(
                data=np.array(data),
                lens=np.array(lens),
                graph=self.graph,
                Cover=cover,
                type=type,
                cluster=cluster,
                N=50,        # giảm để chạy nhanh
                alpha=0.85,
                w1=0.5,
                w2=0.5
            )
        except Exception as e:
            print(f" Lỗi khi tính SCAdj: {e}")
            scadj_value = 0

        self.scadj = round(scadj_value, 3)
        print(f" SCAdj của graph = {self.scadj}")
        return self.scadj

    def search_graph(self, attribute_threshold, min_sample_size, attribute_extreme="either", plot_dendrogram=False, data=None, lens=None, cover=None, cluster=None):
        """Chạy toàn bộ quá trình tìm hotspot và tính SCAdj."""
        edge_weights = self._calculate_edge_weights()
        subgraphs = self._seperate_graph_connected_components(self.graph)
        subgraph_cutoffs = [self._identify_edge_cut_off(subgraphs[i], edge_weights, plot_dendrogram=plot_dendrogram) for i in subgraphs]
        community_cluster_nodes = [self._identify_attribute_clusters_below_cutoff(subgraphs[i], edge_weights, subgraph_cutoffs[i]) for i in subgraphs]
        hotspot_clusters = [self._cluster_classification(subgraphs[i], community_cluster_nodes[i], attribute_threshold, min_sample_size, attribute_extreme) for i in subgraphs]

        hotspot_nodes = [nodes for component in hotspot_clusters for nodes in component]
        self.hotspots = hotspot_nodes

        #  Tính SCAdj sau khi tìm được hotspot
        if data is not None and lens is not None and cover is not None:
            self._calculate_scadj(data, lens, cover, cluster=cluster)

        return hotspot_nodes

    def visualise_hotspots_in_graph(self, size=10, style=1, labels=False):
        """Vẽ graph và tô hotspot."""
        for hotspot_nodes in self.hotspots:
            print(hotspot_nodes)
            hmv.draw_graph(
                mapper_graph=self.graph,
                attribute_function=self.node_attribute,
                samples_in_nodes=self.samples_in_nodes,
                hotspot_nodes=hotspot_nodes,
                size=size,
                style=style,
                labels=labels,
            )
# ----------------------Automated parameter search (theo paper)---------------------- #
from hot_mapper.mapper import MapperGraph
from hot_mapper.random_lens import Lens

class AutomatedHotspotSearch:
    """
    Thực hiện dò tự động các tham số Mapper (lens, intervals, overlap) 
    để tìm graph có hotspot tốt nhất — theo paper 'A novel method for subgroup discovery in precision medicine ...'
    """

    def __init__(self, data, attribute_function, intervals_list, overlap_list, clustering_algorithm, runs=3):
        """
        data: numpy array dữ liệu gốc (chuẩn hóa)
        attribute_function: vector đặc trưng làm mục tiêu hotspot (ví dụ cột biểu hiện gen)
        intervals_list: list số intervals cần thử [5,10,15,...]
        overlap_list: list độ overlap cần thử [0.2,0.4,...]
        clustering_algorithm: thuật toán clustering (vd: DBSCAN)
        runs: số lần chạy với lens ngẫu nhiên khác nhau
        """
        self.data = data
        self.attribute_function = attribute_function
        self.intervals_list = intervals_list
        self.overlap_list = overlap_list
        self.clustering_algorithm = clustering_algorithm
        self.runs = runs
        self.results = []

    def build_graphs(self, attribute_threshold=0.3, min_sample_size=5, visualise=False):
        """
        Lặp qua các tổ hợp tham số, tạo Mapper graph, tìm hotspot và SCAdj.
        Chọn graph có SCAdj cao nhất.
        """
        best_scadj = -999
        best_result = None

        for run in range(self.runs):
            #  Sinh lens ngẫu nhiên
            lens_info = Lens(self.data, nonzero_features=self.data.shape[1])
            lens = lens_info["lens"]

            for interval in self.intervals_list:
                for overlap in self.overlap_list:
                    print(f"\ Run {run+1}/{self.runs} | intervals={interval}, overlap={overlap}")

                    #  Xây Mapper graph
                    mapper = MapperGraph(
                        data=self.data,
                        lens_function=lens,
                        intervals=interval,
                        overlap=overlap,
                        clustering_algorithm=self.clustering_algorithm,
                        text=False
                    )
                    mapper.build_graph()

                    #  Tìm hotspot
                    hs = HotspotSearch(mapper.graph, self.attribute_function, mapper.samples_in_nodes)
                    hs.search_graph(
                        attribute_threshold=attribute_threshold,
                        min_sample_size=min_sample_size,
                        data=self.data,
                        lens=lens,
                        cover=(interval, overlap),
                        cluster=self.clustering_algorithm
                    )

                    # 4️Lưu kết quả
                    result = {
                        "run": run + 1,
                        "interval": interval,
                        "overlap": overlap,
                        "lens_features": lens_info["feature_list"],
                        "scadj": hs.scadj,
                        "hotspots": hs.hotspots,
                        "mapper": mapper
                    }
                    self.results.append(result)

                    #  Cập nhật graph tốt nhất
                    if hs.scadj is not None and hs.scadj > best_scadj:
                        best_scadj = hs.scadj
                        best_result = result

                    #  Vẽ graph nếu cần
                    if visualise:
                        hs.visualise_hotspots_in_graph(size=10, style=1, labels=False)

        print(f"\nBest SCAdj = {best_scadj}")
        return best_result
