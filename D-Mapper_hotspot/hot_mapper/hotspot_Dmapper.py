import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from scipy.stats import mannwhitneyu   # <-- THÊM DÒNG NÀY


class HotspotDMapperSearch:
    def __init__(
        self,
        dmapper_graph,
        node_attribute,
        samples_in_nodes,
        attribute_threshold,
        min_sample_size,
        mode="higher",
    ):
        self.graph = dmapper_graph
        self.node_attribute = node_attribute
        self.samples_in_nodes = samples_in_nodes
        self.attribute_threshold = attribute_threshold
        self.min_sample_size = min_sample_size
        self.mode = mode
        self.hotspots = []

    def find_hotspots(self):
        selected_nodes = [
            node
            for node, val in self.node_attribute.items()
            if (
                (self.mode == "higher" and val >= self.attribute_threshold)
                or (self.mode == "lower" and val <= self.attribute_threshold)
                or (self.mode == "absolute" and abs(val) >= self.attribute_threshold)
            )
        ]

        if not selected_nodes:
            self.hotspots = []
            return []

        subG = self.graph.subgraph(selected_nodes).copy()

        X = np.array([self.node_attribute[node] for node in subG.nodes()]).reshape(-1, 1)

        if len(X) == 0:
            self.hotspots = []
            return []

        clustering = DBSCAN(eps=0.5, min_samples=3).fit(X)

        hotspots = [
            cluster_nodes
            for label in set(clustering.labels_)
            if label != -1
            for cluster_nodes in [
                [
                    node
                    for node, label_ in zip(subG.nodes(), clustering.labels_)
                    if label_ == label
                ]
            ]
            if sum(len(self.samples_in_nodes[node]) for node in cluster_nodes)
            >= self.min_sample_size
        ]

        self.hotspots = hotspots
        return hotspots

    def visualise_hotspots_in_graph(self):
        color_list1 = [self.node_attribute[node] for node in self.graph.nodes()]
        min_color = min(color_list1)
        max_color = max(color_list1)
        normalized_colors = [
            (color - min_color) / (max_color - min_color) if max_color > min_color else 0.5
            for color in color_list1
        ]

        pos = nx.kamada_kawai_layout(self.graph)
        plt.figure(figsize=(10, 8))

        all_hotspot_nodes = {node for cluster in self.hotspots for node in cluster}

        edge_colors = []
        line_widths = []

        for node in self.graph.nodes():
            if node in all_hotspot_nodes:
                edge_colors.append("red")
                line_widths.append(2.0)
            else:
                edge_colors.append("none")
                line_widths.append(0.0)

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_size=500,
            node_color=normalized_colors,
            cmap=plt.cm.viridis,
            edgecolors=edge_colors,
            linewidths=line_widths,
        )

        nx.draw_networkx_edges(self.graph, pos, width=1.0, alpha=0.7, edge_color="gray")

        plt.axis("off")
        plt.show()

    # ==========================
    #  >>> HÀM KIỂM ĐỊNH <<<
    # ==========================
    def mann_whitney_test(self, alternative="two-sided"):
        """
        So sánh attribute giữa:
            - group_hot: các node thuộc mọi hotspot
            - group_non: các node còn lại trong graph

        Trả về:
            - stat: U-statistic
            - pvalue: p-value
            - (group_hot, group_non): 2 mảng numpy để bạn muốn vẽ boxplot,...
        """
        if not self.hotspots:
            return None, None, (None, None)

        # tập tất cả node thuộc hotspot
        hotspot_nodes = {node for cluster in self.hotspots for node in cluster}
        group_hot = np.array([self.node_attribute[node] for node in hotspot_nodes])

        # node không thuộc hotspot
        nonhot_nodes = [node for node in self.graph.nodes() if node not in hotspot_nodes]
        if len(nonhot_nodes) == 0:
            return None, None, (group_hot, None)

        group_non = np.array([self.node_attribute[node] for node in nonhot_nodes])

        stat, pvalue = mannwhitneyu(group_hot, group_non, alternative=alternative)
        return stat, pvalue, (group_hot, group_non)
