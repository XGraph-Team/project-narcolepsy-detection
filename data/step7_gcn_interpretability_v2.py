"""
Step 7 v2: GCN Interpretability — Modern Publication-Quality Figures
- Fig 1: Weighted graph network (nodes + edges) for GNNExplainer — narco vs normal
- Fig 2: Radar chart for feature importance — narco vs normal
- Fig 3: Radar chart for node attribution — narco vs normal
Analysis code unchanged from v1. Only plotting is updated.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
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

# Cleaner feature labels for radar chart
FEAT_LABELS = [
    'REM\nLatency', 'SOREMP\nCount', 'Sleep Onset\nLatency',
    'WASO', 'REM%', 'N1%', 'Trans.\nRate',
    'Trans.\nEntropy', 'SOREMP\nEdge',
    'Delta\nN3', 'Delta\nMean', 'Delta\nN2',
    'Delta\nStd', 'Delta\nW'
]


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


# ── Training ───────────────────────────────────────────────────────────────
def train_full_model(dataset):
    model = NarcolepsyGCN(N_FEATURES, hidden=64, dropout=0.3).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for epoch in range(200):
        total_loss = 0.0
        for data in dataset:
            data = data.to(DEVICE)
            opt.zero_grad()
            out  = model(data.x, data.edge_index, data.edge_attr)
            loss = F.cross_entropy(out, data.y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/200  loss={total_loss/len(dataset):.4f}")
    model_path = os.path.join(OUT_DIR, "gcn_full.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved -> {model_path}")
    return model


# ── Plot helpers ───────────────────────────────────────────────────────────
def plot_graph_network(mat, title, path, color):
    """Draw sleep stage graph with edge thickness/color = GNNExplainer importance."""
    fig, ax = plt.subplots(figsize=(7, 6), facecolor="white")

    # Fixed circular layout for 5 nodes
    angles = np.linspace(0, 2 * np.pi, N_NODES, endpoint=False) + np.pi / 2
    pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}

    G = nx.DiGraph()
    G.add_nodes_from(range(N_NODES))

    max_w = mat.max() if mat.max() > 0 else 1.0
    edges_drawn = []
    for i in range(N_NODES):
        for j in range(N_NODES):
            w = mat[i, j]
            if w > 0.01:
                G.add_edge(i, j, weight=w)
                edges_drawn.append((i, j, w))

    # Node colors — REM highlighted
    node_colors = []
    for i, s in enumerate(STAGE_NAMES):
        if s == "REM":
            node_colors.append("#e74c3c")
        elif s in ["W", "N1"]:
            node_colors.append("#e67e22")
        else:
            node_colors.append("#95a5a6")

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=1800,
                           node_color=node_colors, alpha=0.92)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={i: STAGE_NAMES[i] for i in range(N_NODES)},
                            font_size=13, font_weight="bold", font_color="white")

    # Draw edges with width/alpha scaled by importance
    for i, j, w in edges_drawn:
        norm_w = w / max_w
        lw     = 1.0 + norm_w * 7.0
        alpha  = 0.3 + norm_w * 0.65
        nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                               width=lw, alpha=alpha,
                               edge_color=[color],
                               arrows=True,
                               arrowsize=18,
                               connectionstyle="arc3,rad=0.15",
                               min_source_margin=28, min_target_margin=28)

    # Colorbar legend
    sm = ScalarMappable(cmap=plt.cm.Reds if color == "#c0392b" else plt.cm.Blues,
                        norm=Normalize(0, max_w))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Edge Importance", fontsize=10)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def plot_radar(values_narco, values_normal, labels, title, path):
    """Radar/spider chart comparing narco vs normal."""
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the loop

    vn = list(values_narco) + [values_narco[0]]
    vr = list(values_normal) + [values_normal[0]]

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw=dict(polar=True), facecolor="white")

    ax.plot(angles, vn, color="#c0392b", linewidth=2.5, linestyle="solid", label="Narcolepsy")
    ax.fill(angles, vn, color="#c0392b", alpha=0.20)
    ax.plot(angles, vr, color="#2980b9", linewidth=2.5, linestyle="solid", label="Normal")
    ax.fill(angles, vr, color="#2980b9", alpha=0.20)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=9.5)
    ax.set_rlabel_position(30)
    ax.yaxis.set_tick_params(labelsize=8)
    ax.grid(color="grey", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=11)

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


# ── 1. GNNExplainer → graph network plot ──────────────────────────────────
def run_gnnexplainer(model, dataset, labels):
    print("\n[1] GNNExplainer ...")
    model.eval()
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification",
                          task_level="graph",
                          return_type="raw"),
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
        mat = mat / cnt
        if label == 1:
            narco_mats.append(mat)
        else:
            normal_mats.append(mat)

    narco_mat  = np.mean(narco_mats,  axis=0)
    normal_mat = np.mean(normal_mats, axis=0)

    plot_graph_network(narco_mat,  "GNNExplainer: Narcolepsy Sleep Stage Graph",
                       os.path.join(OUT_DIR, "fig_graph_narco.png"),  "#c0392b")
    plot_graph_network(normal_mat, "GNNExplainer: Normal Sleep Stage Graph",
                       os.path.join(OUT_DIR, "fig_graph_normal.png"), "#2980b9")

    # Combined side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")
    for ax, mat, title, color in zip(
        axes,
        [narco_mat, normal_mat],
        ["Narcolepsy", "Normal"],
        ["#c0392b", "#2980b9"]
    ):
        angles = np.linspace(0, 2 * np.pi, N_NODES, endpoint=False) + np.pi / 2
        pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}
        G = nx.DiGraph()
        G.add_nodes_from(range(N_NODES))
        max_w = mat.max() if mat.max() > 0 else 1.0
        edges_drawn = []
        for i in range(N_NODES):
            for j in range(N_NODES):
                w = mat[i, j]
                if w > 0.01:
                    G.add_edge(i, j, weight=w)
                    edges_drawn.append((i, j, w))
        node_colors = []
        for s in STAGE_NAMES:
            if s == "REM":   node_colors.append("#e74c3c")
            elif s in ["W", "N1"]: node_colors.append("#e67e22")
            else:            node_colors.append("#95a5a6")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=1600,
                               node_color=node_colors, alpha=0.92)
        nx.draw_networkx_labels(G, pos, ax=ax,
                                labels={i: STAGE_NAMES[i] for i in range(N_NODES)},
                                font_size=12, font_weight="bold", font_color="white")
        for i, j, w in edges_drawn:
            norm_w = w / max_w
            nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax,
                                   width=1.0 + norm_w * 7.0,
                                   alpha=0.3 + norm_w * 0.65,
                                   edge_color=[color], arrows=True,
                                   arrowsize=16,
                                   connectionstyle="arc3,rad=0.15",
                                   min_source_margin=25, min_target_margin=25)
        ax.set_title(f"GNNExplainer: {title}", fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Sleep Stage Transition Graph — GNNExplainer Edge Importance",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig_gnnexplainer_graph.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")

    # Print SOREMP edges
    si = {s: i for i, s in enumerate(STAGE_NAMES)}
    print("\n  SOREMP edge importance:")
    for s, d in [("W", "REM"), ("N1", "REM")]:
        print(f"    Narco  {s}->{d}: {narco_mat[si[s], si[d]]:.4f}")
        print(f"    Normal {s}->{d}: {normal_mat[si[s], si[d]]:.4f}")

    return narco_mat, normal_mat


# ── 2. Node Attribution → radar chart ─────────────────────────────────────
def run_node_attribution(model, dataset, labels):
    print("\n[2] Node Attribution ...")
    model.eval()
    narco_attrs, normal_attrs = [], []
    for data, label in zip(dataset, labels):
        data = data.to(DEVICE)
        x    = data.x.clone().requires_grad_(True)
        out  = model(x, data.edge_index, data.edge_attr)
        pred = out.argmax(dim=1).item()
        out[0, pred].backward()
        grad      = x.grad.abs().cpu().detach().numpy()
        node_attr = grad.sum(axis=1)
        node_attr /= (node_attr.sum() + 1e-8)
        if label == 1: narco_attrs.append(node_attr)
        else:          normal_attrs.append(node_attr)

    narco_mean  = np.mean(narco_attrs,  axis=0)
    normal_mean = np.mean(normal_attrs, axis=0)

    plot_radar(narco_mean, normal_mean, STAGE_NAMES,
               "GCN Node Attribution\nNarcolepsy vs Normal",
               os.path.join(OUT_DIR, "fig_node_attribution_radar.png"))

    df = pd.DataFrame({"stage": STAGE_NAMES,
                        "narco": narco_mean, "normal": normal_mean})
    df.to_csv(os.path.join(OUT_DIR, "node_attribution.csv"), index=False)
    print(df.to_string(index=False))
    return narco_mean, normal_mean


# ── 3. Feature Importance → radar chart ───────────────────────────────────
def run_feature_importance(model, dataset, labels):
    print("\n[3] Feature Gradient Importance ...")
    model.eval()
    narco_grads, normal_grads = [], []
    for data, label in zip(dataset, labels):
        data = data.to(DEVICE)
        x    = data.x.clone().requires_grad_(True)
        out  = model(x, data.edge_index, data.edge_attr)
        pred = out.argmax(dim=1).item()
        out[0, pred].backward()
        grad     = x.grad.abs().cpu().detach().numpy()
        feat_imp = grad.mean(axis=0)
        feat_imp /= (feat_imp.sum() + 1e-8)
        if label == 1: narco_grads.append(feat_imp)
        else:          normal_grads.append(feat_imp)

    narco_mean  = np.mean(narco_grads,  axis=0)
    normal_mean = np.mean(normal_grads, axis=0)

    plot_radar(narco_mean, normal_mean, FEAT_LABELS,
               "GCN Feature Importance\nNarcolepsy vs Normal",
               os.path.join(OUT_DIR, "fig_feature_importance_radar.png"))

    order        = np.argsort(narco_mean)[::-1]
    df = pd.DataFrame({"feature": [FEATURE_COLS[i] for i in order],
                        "narco_importance":  narco_mean[order],
                        "normal_importance": normal_mean[order]})
    df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)
    print(df.to_string(index=False))
    return df


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data ...")
    feat_df, graphs = load_data()

    subject_ids = feat_df["subject_id"].unique().tolist()
    print(f"  {len(subject_ids)} subjects found")

    dataset, labels = [], []
    for sid in subject_ids:
        d = build_pyg(sid, feat_df, graphs)
        if d is not None:
            dataset.append(d)
            labels.append(d.y.item())
    print(f"  {len(dataset)} PyG graphs built  (narco={sum(labels)}, normal={len(labels)-sum(labels)})")

    print("\nTraining GCN on all subjects ...")
    model = train_full_model(dataset)

    run_gnnexplainer(model, dataset, labels)
    run_node_attribution(model, dataset, labels)
    run_feature_importance(model, dataset, labels)

    print(f"\nDone. All outputs in {OUT_DIR}")
