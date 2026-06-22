# -*- coding: utf-8 -*-
"""
Visualization module (matplotlib-based version)
No Graphviz or pydot required.
"""

import networkx as nx
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import hot_mapper.utils as utils

plt.rcParams.update({'font.size': 36})


def draw_graph(mapper_graph, attribute_function, samples_in_nodes,
               hotspot_nodes=None, style=1, size=1.0, labels=False,
               tick_labels=False, col_legend_title="Legend",
               file_name=None, file_format="png"):
    """
    Visualise the Mapper graph (compact version for laptop screens).
    """
    graph = mapper_graph.copy()

    # --- Layouts ---
    network_styles = {
        1: nx.fruchterman_reingold_layout(graph, seed=300),
        2: nx.kamada_kawai_layout(graph),
        3: nx.spectral_layout(graph),
        4: nx.circular_layout(graph)
    }

    cmap = mpl.cm.viridis
    fig, ax = plt.subplots(figsize=(9, 9))
    pos = network_styles.get(style, network_styles[1])

    # --- Attribute colouring ---
    if len(attribute_function) == samples_in_nodes.shape[0]:
        attribute_by_node = utils.colour_nodes_by_attribute(samples_in_nodes, attribute_function)
    elif len(attribute_function) == samples_in_nodes.shape[1]:
        attribute_by_node = attribute_function
    else:
        print(" Attribute function length mismatch.")
        return

    norm = mpl.colors.Normalize(vmin=min(attribute_by_node), vmax=max(attribute_by_node))
    colouring = cmap(norm(attribute_by_node))

    # --- Node sizes (log scaled) ---
    raw_sizes = np.array([max(1, np.sum(samples_in_nodes[node])) for node in samples_in_nodes])
    scaled_sizes = np.log10(raw_sizes + 1)
    scaled_sizes = 80 * scaled_sizes / np.max(scaled_sizes)  # nhỏ hơn để vừa khung
    nsize = [size * s for s in scaled_sizes]

    # --- Draw edges + nodes ---
    nx.draw_networkx_edges(graph, pos=pos, width=1.5, alpha=0.4, edge_color="grey", ax=ax)
    nx.draw_networkx_nodes(
        graph,
        pos=pos,
        node_color=colouring,
        alpha=0.95,
        node_size=nsize,
        edgecolors='grey',
        linewidths=1,
        ax=ax
    )

    # --- Highlight hotspots ---
    if hotspot_nodes:
        hotspot_flat = [n for cluster in hotspot_nodes for n in cluster]
        H = graph.subgraph(hotspot_flat)
        h_nsize = [nsize[i] for i in H.nodes]
        h_colouring = [colouring[i] for i in H.nodes]
        nx.draw_networkx_nodes(
            H, pos=pos,
            node_color=h_colouring,
            alpha=1,
            node_size=h_nsize,
            edgecolors='red',
            linewidths=2,
            ax=ax
        )
        nx.draw_networkx_edges(H, pos, width=2.5, alpha=0.6, edge_color="red", ax=ax)

    # --- Labels (optional) ---
    if labels:
        nx.draw_networkx_labels(
            graph,
            pos,
            font_size=9,
            font_color="black",
            bbox={"ec": "k", "fc": "white", "alpha": 0.4},
            ax=ax
        )

    # --- Colorbar (compact) ---
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # sm._A = []
    # # nhỏ gọn hơn: đặt trong vùng chính, không lấn phải
    # cax = fig.add_axes([0.88, 0.2, 0.02, 0.25])
    # cbar = plt.colorbar(sm, cax=cax)
    # cbar.ax.set_title(col_legend_title, fontsize=10, pad=6)
    # cbar.ax.tick_params(labelsize=8)

    # --- Node size legend (simple) ---
    # legend_sizes = np.percentile(raw_sizes, [20, 60, 95])
    # for s in legend_sizes:
    #     plt.scatter([], [], s=np.log10(s + 1) * 150 / np.max(np.log10(raw_sizes + 1)),
    #                 label=f"{int(s)} samples", color="grey", alpha=0.5, edgecolors='none')
    # ax.legend(title="no. of samples", loc="upper left", fontsize=8, frameon=False)

    # --- Fit to screen ---
    x_vals, y_vals = zip(*pos.values())
    ax.set_xlim(min(x_vals) - 0.15, max(x_vals) + 0.15)
    ax.set_ylim(min(y_vals) - 0.15, max(y_vals) + 0.15)
    ax.axis("off")

    # --- Save or show ---
    if file_name:
        plt.savefig(file_name, format=file_format, bbox_inches="tight", dpi=120)
        print(f"Saved graph as {file_name}.{file_format}")

    plt.show()
    print(" Mapper graph drawn successfully (compact layout).")
