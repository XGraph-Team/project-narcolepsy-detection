"""
Step 7: GCN Interpretability
- GNNExplainer (edge/node mask per subject)
- Node attribution via gradient
- Feature importance via gradient
Train on all 21 real subjects (no LOO), then run all three analyses.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.explain import Explainer, GNNExplainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.expanduser("~")
OUT_DIR  = os.path.join(DATA_DIR, "interpretability")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Feature config — exact columns from winning hyperparameter search ──────
CLINICAL_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate',
    'transition_entropy', 'soremp_edge'
]
EEG_DELTA_COLS = [
    'eeg_delta_N3_mean',
    'eeg_delta_mean',
    'eeg_delta_N2_mean',
    'eeg_delta_std',
    'eeg_delta_W_mean',
]
FEATURE_COLS = CLINICAL_COLS + EEG_DELTA_COLS   # 14 features
N_FEATURES   = len(FEATURE_COLS)
STAGE_NAMES  = ["W", "N1", "N2", "N3", "REM"]
N_NODES      = 5


# ── GCN model — uses batch arg so GNNExplainer works ──────────────────────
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
    trans  = g_info.get("transition_matrix",
                        np.ones((N_NODES, N_NODES)) / N_NODES)

    src, dst, wts = [], [], []
    for i in range(N_NODES):
        for j in range(N_NODES):
            if trans[i, j] > 0:
                src.append(i); dst.append(j); wts.append(float(trans[i, j]))

    edge_index  = torch.tensor([src, dst], dtype=torch.long)
    edge_attr   = torch.tensor(wts, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                y=torch.tensor([label], dtype=torch.long))


# ── Train on all 21 subjects ───────────────────────────────────────────────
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


# ── 1. GNNExplainer ───────────────────────────────────────────────────────
def run_gnnexplainer(model, dataset, labels):
    print("\n[1] GNNExplainer ...")
    model.eval()

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
    )

    narco_mats, normal_mats = [], []

    for data, label in zip(dataset, labels):
        data = data.to(DEVICE)
        exp  = explainer(data.x, data.edge_index, edge_attr=data.edge_attr)
        em   = exp.edge_mask.cpu().detach().numpy()

        # Build 5x5 matrix
        mat = np.zeros((N_NODES, N_NODES))
        cnt = np.zeros((N_NODES, N_NODES))
        src = data.edge_index[0].cpu().numpy()
        dst = data.edge_index[1].cpu().numpy()
        for s, d, w in zip(src, dst, em):
            mat[s, d] += w
            cnt[s, d] += 1
        cnt[cnt == 0] = 1
        mat = mat / cnt

        if label == 1:
            narco_mats.append(mat)
        else:
            normal_mats.append(mat)

    narco_mat  = np.mean(narco_mats,  axis=0)
    normal_mat = np.mean(normal_mats, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title in zip(axes,
                               [narco_mat, normal_mat],
                               ["Narcolepsy", "Normal"]):
        im = ax.imshow(mat, cmap="hot", vmin=0, vmax=max(narco_mat.max(), normal_mat.max()))
        ax.set_xticks(range(N_NODES)); ax.set_xticklabels(STAGE_NAMES)
        ax.set_yticks(range(N_NODES)); ax.set_yticklabels(STAGE_NAMES)
        ax.set_xlabel("To Stage"); ax.set_ylabel("From Stage")
        ax.set_title(f"GNNExplainer Edge Importance\n{title}")
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig_gnnexplainer_edges.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")

    # Print top edges for narco
    print("\n  Top W->REM and N1->REM edge importance (narcolepsy):")
    stage_idx = {s: i for i, s in enumerate(STAGE_NAMES)}
    for src_s, dst_s in [("W", "REM"), ("N1", "REM")]:
        val = narco_mat[stage_idx[src_s], stage_idx[dst_s]]
        print(f"    {src_s}->{dst_s}: {val:.4f}")


# ── 2. Node Attribution ────────────────────────────────────────────────────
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

        if label == 1:
            narco_attrs.append(node_attr)
        else:
            normal_attrs.append(node_attr)

    narco_mean  = np.mean(narco_attrs,  axis=0)
    normal_mean = np.mean(normal_attrs, axis=0)

    x_pos = np.arange(N_NODES)
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x_pos - width/2, narco_mean,  width, label="Narcolepsy", color="#d62728")
    ax.bar(x_pos + width/2, normal_mean, width, label="Normal",     color="#1f77b4")
    ax.set_xticks(x_pos); ax.set_xticklabels(STAGE_NAMES)
    ax.set_ylabel("Normalized Gradient Attribution")
    ax.set_title("GCN Node Attribution (Gradient)\nNarcolepsy vs Normal")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig_node_attribution.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")

    df = pd.DataFrame({"stage": STAGE_NAMES,
                        "narco": narco_mean, "normal": normal_mean})
    df.to_csv(os.path.join(OUT_DIR, "node_attribution.csv"), index=False)
    print(df.to_string(index=False))


# ── 3. Feature Importance ──────────────────────────────────────────────────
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

        if label == 1:
            narco_grads.append(feat_imp)
        else:
            normal_grads.append(feat_imp)

    narco_mean  = np.mean(narco_grads,  axis=0)
    normal_mean = np.mean(normal_grads, axis=0)

    order         = np.argsort(narco_mean)[::-1]
    feat_sorted   = [FEATURE_COLS[i] for i in order]
    narco_sorted  = narco_mean[order]
    normal_sorted = normal_mean[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(FEATURE_COLS))
    ax.barh(y_pos + 0.2, narco_sorted,  0.4, label="Narcolepsy", color="#d62728")
    ax.barh(y_pos - 0.2, normal_sorted, 0.4, label="Normal",     color="#1f77b4")
    ax.set_yticks(y_pos); ax.set_yticklabels(feat_sorted)
    ax.set_xlabel("Normalized Gradient Importance")
    ax.set_title("GCN Feature Importance (Gradient)\nNarcolepsy vs Normal")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "fig_feature_importance.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")

    df = pd.DataFrame({"feature": feat_sorted,
                        "narco_importance": narco_sorted,
                        "normal_importance": normal_sorted})
    df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)
    print(df.to_string(index=False))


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
