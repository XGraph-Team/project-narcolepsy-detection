"""
Step 7 v3: GCN Interpretability — Fixed Figures
- Loads saved gcn_full.pt (no retraining)
- GNNExplainer: edge color gradient (grey=low, dark=high) + gold highlight for W->REM, N1->REM
- Node Attribution: difference heatmap (narco - normal) to show what's different
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap
import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.explain import Explainer, GNNExplainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.expanduser("~")
OUT_DIR  = os.path.join(DATA_DIR, "interpretability")
os.makedirs(OUT_DIR, exist_ok=True)

CLINICAL_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate',
    'transition_entropy', 'soremp_edge'
]
EEG_DELTA_COLS = [
    'eeg_delta_N3_mean', 'eeg_delta_mean', 'eeg_delta_N2_mean',
    'eeg_delta_std', 'eeg_delta_W_mean',
]
FEATURE_COLS = CLINICAL_COLS + EEG_DELTA_COLS
N_FEATURES   = len(FEATURE_COLS)
STAGE_NAMES  = ["W", "N1", "N2", "N3", "REM"]
N_NODES      = 5

# SOREMP edges to highlight in gold
SOREMP_EDGES = [("W", "REM"), ("N1", "REM")]


# ── GCN Model ─────────────────────────────────────────────────────────────
class NarcolepsyGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1   = GCNConv(in_channels, hidden)
        self.conv2   = GCNConv(hidden, hidden // 2)
        self.dropout = dropout
        self.fc      = torch.nn.Linear(hidden // 2, 2)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        x = self.conv1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_attr)
        x = F.relu(x)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = global_mean_pool(x, batch)
        return self.fc(x)


# ── Data loading ───────────────────────────────────────────────────────────
def load_data():
    feat_df = pd.read_csv(os.path.join(DATA_DIR, "combined_features.csv"))
    with open(os.path.join(DATA_DIR, "augmented_graphs_hodge.pkl"), "rb") as f:
        graphs = pickle.load(f)
    return feat_df, graphs


def build_pyg(subject_id, feat_df, graphs):
    row = feat_df[feat_df["subject_id"] == subject_id]
    if row.empty:
        return None
    feat_vec = row[FEATURE_COLS].values.astype(np.float32).flatten()
    x = torch.tensor(np.tile(feat_vec, (N_NODES, 1)), dtype=torch.float)
    label  = int(row["label"].values[0])
    g_info = graphs.get(subject_id, {})
    trans  = g_info.get("transition_matrix", np.ones((N_NODES, N_NODES)) / N_NODES)
    src, dst, wts = [], [], []
    for i in range(N_NODES):
        for j in range(N_NODES):
            if trans[i, j] > 0:
                src.append(i); dst.append(j); wts.append(float(trans[i, j]))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr  = torch.tensor(wts, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                y=torch.tensor([label], dtype=torch.long))


# ── Load saved model (no retraining) ──────────────────────────────────────
def load_model():
    model = NarcolepsyGCN(N_FEATURES, hidden=64, dropout=0.3).to(DEVICE)
    model_path = os.path.join(OUT_DIR, "gcn_full.pt")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


# ── Plot: GNNExplainer graph with color gradient + gold SOREMP edges ───────
def plot_gnnexplainer_v3(narco_mat, normal_mat, path):
    stage_idx = {s: i for i, s in enumerate(STAGE_NAMES)}
    soremp_pairs = [(stage_idx[s], stage_idx[d]) for s, d in SOREMP_EDGES]

    # Fixed circular layout
    angles = np.linspace(0, 2 * np.pi, N_NODES, endpoint=False) + np.pi / 2
    pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor="white")

    configs = [
        (narco_mat, "Narcolepsy", axes[0], plt.cm.Reds),
        (normal_mat, "Normal",    axes[1], plt.cm.Blues),
    ]

    global_max = max(narco_mat.max(), normal_mat.max())

    for mat, title, ax, cmap in configs:
        G = nx.DiGraph()
        G.add_nodes_from(range(N_NODES))

        # Separate edges: SOREMP vs regular
        regular_edges, soremp_edges_list = [], []
        for i in range(N_NODES):
            for j in range(N_NODES):
                w = mat[i, j]
                if w > 0.005:
                    G.add_edge(i, j, weight=w)
                    if (i, j) in soremp_pairs:
                        soremp_edges_list.append((i, j, w))
                    else:
                        regular_edges.append((i, j, w))

        # Node styling
        node_colors = ["#e74c3c" if s == "REM" else
                       "#e67e22" if s in ["W", "N1"] else
                       "#7f8c8d" for s in STAGE_NAMES]

        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2000,
                               node_color=node_colors, alpha=0.95, linewidths=2,
                               edgecolors="white")
        nx.draw_networkx_labels(G, pos, ax=ax,
                                labels={i: STAGE_NAMES[i] for i in range(N_NODES)},
                                font_size=13, font_weight="bold", font_color="white")

        # Regular edges: color gradient grey→dark based on importance
        for i, j, w in regular_edges:
            norm_w  = w / global_max
            color   = cmap(0.2 + norm_w * 0.6)   # light to dark within colormap
            lw      = 0.8 + norm_w * 5.0
            alpha   = 0.25 + norm_w * 0.55
            nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                                   width=lw, alpha=alpha, edge_color=[color],
                                   arrows=True, arrowsize=15,
                                   connectionstyle="arc3,rad=0.15",
                                   min_source_margin=30, min_target_margin=30)

        # SOREMP edges: gold + thick + annotation
        for i, j, w in soremp_edges_list:
            norm_w = w / global_max
            lw     = 3.0 + norm_w * 6.0
            nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                                   width=lw, alpha=0.95,
                                   edge_color=["#f39c12"],   # gold
                                   arrows=True, arrowsize=20,
                                   connectionstyle="arc3,rad=0.15",
                                   min_source_margin=30, min_target_margin=30)

        # Legend patches
        from matplotlib.patches import Patch, FancyArrow
        legend_elements = [
            Patch(facecolor="#f39c12", label="SOREMP edge (W/N1→REM)"),
            Patch(facecolor=cmap(0.7),  label="High importance transition"),
            Patch(facecolor=cmap(0.25), label="Low importance transition"),
        ]
        ax.legend(handles=legend_elements, loc="lower center",
                  fontsize=9, framealpha=0.85,
                  bbox_to_anchor=(0.5, -0.08))

        ax.set_title(f"GNNExplainer: {title}", fontsize=14,
                     fontweight="bold", pad=10)
        ax.axis("off")

    plt.suptitle("Sleep Stage Transition Graph — GNNExplainer Edge Importance\n"
                 "Gold = SOREMP biomarker edges (W→REM, N1→REM)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


# ── Plot: Node Attribution difference heatmap ─────────────────────────────
def plot_node_attribution_v3(narco_mean, normal_mean, path):
    diff = narco_mean - normal_mean   # positive = narco relies more on this node

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor="white")

    # Left: narco attribution
    im0 = axes[0].imshow(narco_mean.reshape(1, -1), cmap="Reds",
                          vmin=0, vmax=max(narco_mean.max(), normal_mean.max()),
                          aspect="auto")
    axes[0].set_xticks(range(N_NODES)); axes[0].set_xticklabels(STAGE_NAMES, fontsize=12)
    axes[0].set_yticks([]); axes[0].set_title("Narcolepsy\nNode Attribution", fontweight="bold")
    for i, v in enumerate(narco_mean):
        axes[0].text(i, 0, f"{v:.3f}", ha="center", va="center",
                     fontsize=11, fontweight="bold", color="white" if v > 0.2 else "black")
    plt.colorbar(im0, ax=axes[0], shrink=0.6)

    # Middle: normal attribution
    im1 = axes[1].imshow(normal_mean.reshape(1, -1), cmap="Blues",
                          vmin=0, vmax=max(narco_mean.max(), normal_mean.max()),
                          aspect="auto")
    axes[1].set_xticks(range(N_NODES)); axes[1].set_xticklabels(STAGE_NAMES, fontsize=12)
    axes[1].set_yticks([]); axes[1].set_title("Normal\nNode Attribution", fontweight="bold")
    for i, v in enumerate(normal_mean):
        axes[1].text(i, 0, f"{v:.3f}", ha="center", va="center",
                     fontsize=11, fontweight="bold", color="white" if v > 0.2 else "black")
    plt.colorbar(im1, ax=axes[1], shrink=0.6)

    # Right: difference (narco - normal)
    vmax = max(abs(diff.min()), abs(diff.max()))
    im2 = axes[2].imshow(diff.reshape(1, -1), cmap="RdBu_r",
                          vmin=-vmax, vmax=vmax, aspect="auto")
    axes[2].set_xticks(range(N_NODES)); axes[2].set_xticklabels(STAGE_NAMES, fontsize=12)
    axes[2].set_yticks([]); axes[2].set_title("Difference\n(Narco − Normal)", fontweight="bold")
    for i, v in enumerate(diff):
        axes[2].text(i, 0, f"{v:+.3f}", ha="center", va="center",
                     fontsize=11, fontweight="bold",
                     color="white" if abs(v) > vmax * 0.5 else "black")
    plt.colorbar(im2, ax=axes[2], shrink=0.6, label="Narco > Normal  |  Normal > Narco")

    plt.suptitle("GCN Node Attribution per Sleep Stage\n"
                 "Red = Narcolepsy relies more  |  Blue = Normal relies more",
                 fontsize=12, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


# ── Run GNNExplainer ───────────────────────────────────────────────────────
def run_gnnexplainer(model, dataset, labels):
    print("\n[1] GNNExplainer ...")
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification",
                          task_level="graph", return_type="raw"),
    )

    narco_mats, normal_mats = [], []
    for data, label in zip(dataset, labels):
        data = data.to(DEVICE)
        exp  = explainer(data.x, data.edge_index, edge_attr=data.edge_attr)
        em   = exp.edge_mask.cpu().detach().numpy()
        mat  = np.zeros((N_NODES, N_NODES))
        cnt  = np.zeros((N_NODES, N_NODES))
        src  = data.edge_index[0].cpu().numpy()
        dst  = data.edge_index[1].cpu().numpy()
        for s, d, w in zip(src, dst, em):
            mat[s, d] += w; cnt[s, d] += 1
        cnt[cnt == 0] = 1
        (narco_mats if label == 1 else normal_mats).append(mat / cnt)

    narco_mat  = np.mean(narco_mats,  axis=0)
    normal_mat = np.mean(normal_mats, axis=0)

    # Save matrices for future replot
    np.save(os.path.join(OUT_DIR, "narco_edge_mat.npy"),  narco_mat)
    np.save(os.path.join(OUT_DIR, "normal_edge_mat.npy"), normal_mat)

    plot_gnnexplainer_v3(narco_mat, normal_mat,
                         os.path.join(OUT_DIR, "fig_gnnexplainer_v3.png"))

    si = {s: i for i, s in enumerate(STAGE_NAMES)}
    print("\n  SOREMP edge importance:")
    for s, d in SOREMP_EDGES:
        print(f"    Narco  {s}->{d}: {narco_mat[si[s], si[d]]:.4f}")
        print(f"    Normal {s}->{d}: {normal_mat[si[s], si[d]]:.4f}")


# ── Run Node Attribution ───────────────────────────────────────────────────
def run_node_attribution(model, dataset, labels):
    print("\n[2] Node Attribution ...")
    model.eval()
    narco_attrs, normal_attrs = [], []
    for data, label in zip(dataset, labels):
        data = data.to(DEVICE)
        x    = data.x.clone().requires_grad_(True)
        out  = model(x, data.edge_index, data.edge_attr)
        out[0, out.argmax(dim=1).item()].backward()
        grad      = x.grad.abs().cpu().detach().numpy()
        node_attr = grad.sum(axis=1)
        node_attr /= (node_attr.sum() + 1e-8)
        (narco_attrs if label == 1 else normal_attrs).append(node_attr)

    narco_mean  = np.mean(narco_attrs,  axis=0)
    normal_mean = np.mean(normal_attrs, axis=0)

    np.save(os.path.join(OUT_DIR, "narco_node_attr.npy"),  narco_mean)
    np.save(os.path.join(OUT_DIR, "normal_node_attr.npy"), normal_mean)

    plot_node_attribution_v3(narco_mean, normal_mean,
                             os.path.join(OUT_DIR, "fig_node_attribution_v3.png"))

    df = pd.DataFrame({"stage": STAGE_NAMES,
                        "narco": narco_mean, "normal": normal_mean,
                        "diff (narco-normal)": narco_mean - normal_mean})
    print(df.to_string(index=False))


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data ...")
    feat_df, graphs = load_data()
    subject_ids = feat_df["subject_id"].unique().tolist()

    dataset, labels = [], []
    for sid in subject_ids:
        d = build_pyg(sid, feat_df, graphs)
        if d is not None:
            dataset.append(d)
            labels.append(d.y.item())
    print(f"  {len(dataset)} subjects  (narco={sum(labels)}, normal={len(labels)-sum(labels)})")

    model = load_model()

    run_gnnexplainer(model, dataset, labels)
    run_node_attribution(model, dataset, labels)

    print(f"\nDone. Outputs in {OUT_DIR}")
