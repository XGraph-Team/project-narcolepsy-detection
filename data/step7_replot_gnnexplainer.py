"""
Replot GNNExplainer figure only — loads saved matrices, no retraining.
Fixes: W->REM gold edge visible, legend outside graph.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

OUT_DIR     = os.path.expanduser("~/interpretability")
STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]
N_NODES     = 5
SOREMP_EDGES = [("W", "REM"), ("N1", "REM")]


def plot_gnnexplainer_fixed(narco_mat, normal_mat, path):
    stage_idx    = {s: i for i, s in enumerate(STAGE_NAMES)}
    soremp_pairs = {(stage_idx[s], stage_idx[d]) for s, d in SOREMP_EDGES}

    angles = np.linspace(0, 2 * np.pi, N_NODES, endpoint=False) + np.pi / 2
    pos    = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor="white")
    global_max = max(narco_mat.max(), normal_mat.max())

    configs = [
        (narco_mat, "Narcolepsy", axes[0], plt.cm.Reds),
        (normal_mat, "Normal",    axes[1], plt.cm.Blues),
    ]

    for mat, title, ax, cmap in configs:
        G = nx.DiGraph()
        G.add_nodes_from(range(N_NODES))

        regular, soremp = [], []
        for i in range(N_NODES):
            for j in range(N_NODES):
                w = mat[i, j]
                if w > 0.005:
                    G.add_edge(i, j, weight=w)
                    if (i, j) in soremp_pairs:
                        soremp.append((i, j, w))
                    else:
                        regular.append((i, j, w))

        # Force add SOREMP edges even if below threshold
        for s, d in SOREMP_EDGES:
            si, di = stage_idx[s], stage_idx[d]
            if (si, di) not in [(e[0], e[1]) for e in soremp]:
                w = mat[si, di]
                G.add_edge(si, di, weight=w)
                soremp.append((si, di, w))

        node_colors = ["#e74c3c" if s == "REM" else
                       "#e67e22" if s in ["W", "N1"] else
                       "#7f8c8d" for s in STAGE_NAMES]

        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2000,
                               node_color=node_colors, alpha=0.95,
                               linewidths=2, edgecolors="white")
        nx.draw_networkx_labels(G, pos, ax=ax,
                                labels={i: STAGE_NAMES[i] for i in range(N_NODES)},
                                font_size=13, font_weight="bold", font_color="white")

        # Regular edges
        for i, j, w in regular:
            norm_w = w / global_max
            color  = cmap(0.2 + norm_w * 0.7)
            nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                                   width=0.8 + norm_w * 5.0,
                                   alpha=0.25 + norm_w * 0.55,
                                   edge_color=[color], arrows=True, arrowsize=15,
                                   connectionstyle="arc3,rad=0.15",
                                   min_source_margin=30, min_target_margin=30)

        # SOREMP edges — gold, always thick
        for i, j, w in soremp:
            norm_w = max(w / global_max, 0.3)   # minimum thickness so it's always visible
            nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                                   width=3.0 + norm_w * 7.0,
                                   alpha=0.95, edge_color=["#f39c12"],
                                   arrows=True, arrowsize=22,
                                   connectionstyle="arc3,rad=0.15",
                                   min_source_margin=30, min_target_margin=30)

        ax.set_title(f"GNNExplainer: {title}", fontsize=14,
                     fontweight="bold", pad=10)
        ax.axis("off")

    # Shared legend — outside graphs, bottom center
    legend_elements = [
        mpatches.Patch(facecolor="#f39c12", label="SOREMP edge (W→REM, N1→REM)"),
        mpatches.Patch(facecolor="#c0392b", label="High importance transition (Narco)"),
        mpatches.Patch(facecolor="#f1948a", label="Low importance transition (Narco)"),
        mpatches.Patch(facecolor="#2471a3", label="High importance transition (Normal)"),
        mpatches.Patch(facecolor="#aed6f1", label="Low importance transition (Normal)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=3, fontsize=10, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.06))

    plt.suptitle("Sleep Stage Transition Graph — GNNExplainer Edge Importance\n"
                 "Gold = SOREMP biomarker edges (W→REM, N1→REM)",
                 fontsize=13, fontweight="bold", y=1.02)

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


if __name__ == "__main__":
    narco_mat  = np.load(os.path.join(OUT_DIR, "narco_edge_mat.npy"))
    normal_mat = np.load(os.path.join(OUT_DIR, "normal_edge_mat.npy"))

    out_path = os.path.join(OUT_DIR, "fig_gnnexplainer_final.png")
    plot_gnnexplainer_fixed(narco_mat, normal_mat, out_path)
    print("Done.")
