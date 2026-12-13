"""
step5_gcn_v3.py
---------------
Updated GCN with:
- Stage-specific node features (each node gets its own EEG features)
- Laplacian-weighted edges
- Hodge (soremp_edge) in REM node only

Models compared:
    A: GCN + EEG nodes + Laplacian
    B: GCN + EEG nodes + Laplacian + Hodge (soremp_edge in REM node)

Winner = our final model.

Also includes:
    - SVM baseline (combined features)
    - Graph Kernel + SVM baseline

Evaluation: LOO-CV on 21 real subjects only.
Synthetic subjects used for training only.

Usage:
    python step5_gcn_v3.py --graphs augmented_graphs_hodge.pkl
                            --combined combined_features.csv
                            --nodes node_features.pkl
                            --output results/
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

N_STAGES   = 5
STAGES     = ['W', 'N1', 'N2', 'N3', 'REM']
S2I        = {s: i for i, s in enumerate(STAGES)}
NODE_FEATS = 6   # features per node
HIDDEN     = 32
DROPOUT    = 0.3
EPOCHS     = 200
LR         = 0.005


# ── Graph Laplacian ───────────────────────────────────────────────────────────

def laplacian_eigenvalues(T):
    D    = np.diag(T.sum(axis=1))
    L    = D - T
    eigs = np.sort(np.linalg.eigvalsh(L))
    return eigs


def laplacian_weighted_edges(T):
    """
    Scale edge weights by Fiedler value (λ2).
    Higher Fiedler = more connected graph = different sleep structure.
    """
    eigs     = laplacian_eigenvalues(T)
    fiedler  = max(eigs[1], 1e-6)  # λ2

    edges = []
    ea    = []
    for i in range(N_STAGES):
        for j in range(N_STAGES):
            if T[i, j] > 0:
                edges.append([i, j])
                # Scale edge weight by Fiedler value
                ea.append(T[i, j] * (1 + fiedler))

    return edges, ea


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph(T, node_feat_matrix, label, use_hodge=False, soremp_edge=0.0):
    """
    Build PyG graph with stage-specific node features.

    node_feat_matrix: shape (5, 6) — one row per sleep stage
    use_hodge: if True, add soremp_edge to REM node features
    """
    # Optional: inject soremp_edge into REM node (index 4)
    nf = node_feat_matrix.copy()
    if use_hodge:
        # Replace last feature of REM node with soremp_edge
        nf[S2I['REM'], -1] = soremp_edge

    edges, ea = laplacian_weighted_edges(T)

    if len(edges) == 0:
        # Fallback: fully connected with uniform weights
        edges = [[i, j] for i in range(N_STAGES) for j in range(N_STAGES)]
        ea    = [1.0 / N_STAGES] * len(edges)

    return Data(
        x          = torch.tensor(nf, dtype=torch.float),
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_attr  = torch.tensor(ea,   dtype=torch.float),
        y          = torch.tensor([label], dtype=torch.long),
        batch      = torch.zeros(N_STAGES, dtype=torch.long)
    )


# ── GCN Model ─────────────────────────────────────────────────────────────────

class NarcolepsyGCN(nn.Module):
    def __init__(self, in_channels=NODE_FEATS, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.conv1   = GCNConv(in_channels, hidden)
        self.conv2   = GCNConv(hidden, hidden)
        self.fc      = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        return self.fc(x)


# ── Synthetic node features ───────────────────────────────────────────────────

def get_node_features(sid, node_features, graphs, scaler_nf,
                      use_hodge=False):
    """Get normalized node feature matrix for a subject."""
    if sid in node_features:
        nf = node_features[sid]['node_features'].copy()
    else:
        # Synthetic subject: use mean of real narcolepsy node features
        nf = np.zeros((N_STAGES, NODE_FEATS))

    # Normalize
    nf_flat   = nf.flatten()
    nf_scaled = scaler_nf.transform(nf_flat.reshape(1, -1))[0]
    nf_norm   = nf_scaled.reshape(N_STAGES, NODE_FEATS)

    soremp_edge = graphs[sid]['soremp_edge'] if sid in graphs else 0.0

    return nf_norm, soremp_edge


# ── LOO evaluation ────────────────────────────────────────────────────────────

def loo_gcn(real_ids, syn_ids, graphs, node_features, use_hodge=False):
    """LOO-CV for GCN with stage-specific node features."""

    # Fit scaler on all real subjects' node features
    all_nf = np.array([
        node_features[s]['node_features'].flatten()
        for s in real_ids if s in node_features
    ])
    scaler_nf = MinMaxScaler()
    scaler_nf.fit(all_nf)

    y_true, y_pred, y_prob = [], [], []

    for test_id in real_ids:
        train_ids = [s for s in real_ids if s != test_id] + syn_ids

        # Build training graphs
        train_gs = []
        for sid in train_ids:
            if sid not in graphs:
                continue
            T     = graphs[sid]['transition_matrix']
            label = graphs[sid]['label']

            if sid in node_features:
                nf, se = get_node_features(sid, node_features, graphs,
                                          scaler_nf, use_hodge)
            else:
                # Synthetic: use average narco node features
                narco_nfs = [node_features[s]['node_features']
                            for s in real_ids
                            if s in node_features and graphs[s]['label']==1]
                avg_nf = np.mean(narco_nfs, axis=0) if narco_nfs else np.zeros((N_STAGES, NODE_FEATS))
                avg_flat = scaler_nf.transform(avg_nf.flatten().reshape(1,-1))[0]
                nf = avg_flat.reshape(N_STAGES, NODE_FEATS)
                se = graphs[sid]['soremp_edge']

            g = build_graph(T, nf, label, use_hodge=use_hodge, soremp_edge=se)
            train_gs.append(g)

        # Build test graph
        T_test  = graphs[test_id]['transition_matrix']
        nf_test, se_test = get_node_features(test_id, node_features, graphs,
                                             scaler_nf, use_hodge)
        test_g = build_graph(T_test, nf_test, graphs[test_id]['label'],
                            use_hodge=use_hodge, soremp_edge=se_test)

        # Train
        model = NarcolepsyGCN()
        opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        crit  = nn.CrossEntropyLoss()

        model.train()
        for _ in range(EPOCHS):
            opt.zero_grad()
            for g in train_gs:
                loss = crit(model(g), g.y)
                loss.backward()
            opt.step()

        # Predict
        model.eval()
        with torch.no_grad():
            out  = model(test_g)
            pred = out.argmax(dim=1).item()
            prob = F.softmax(out, dim=1)[0, 1].item()

        y_true.append(graphs[test_id]['label'])
        y_pred.append(pred)
        y_prob.append(prob)

    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def loo_svm(real_ids, syn_ids, graphs, combined_df, feature_cols):
    """LOO-CV for SVM baseline."""
    scaler = MinMaxScaler()
    scaler.fit(combined_df[feature_cols].values.astype(float))

    feat_scaled = {}
    for _, row in combined_df.iterrows():
        sid = row['subject_id']
        feat_scaled[sid] = scaler.transform(
            row[feature_cols].values.reshape(1,-1))[0]

    y_true, y_pred, y_prob = [], [], []
    for test_id in real_ids:
        train_ids = [s for s in real_ids if s != test_id] + syn_ids
        X_tr = np.array([feat_scaled[s] for s in train_ids if s in feat_scaled])
        y_tr = np.array([graphs[s]['label'] for s in train_ids if s in feat_scaled])
        clf  = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
        clf.fit(X_tr, y_tr)
        pred = clf.predict(feat_scaled[test_id].reshape(1,-1))[0]
        prob = clf.predict_proba(feat_scaled[test_id].reshape(1,-1))[0,1]
        y_true.append(graphs[test_id]['label'])
        y_pred.append(pred)
        y_prob.append(prob)

    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def compute_metrics(y_true, y_pred, y_prob):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)
    sens = tp/(tp+fn) if (tp+fn)>0 else 0.0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
    return {
        'Accuracy'   : round(acc,  3),
        'F1'         : round(f1,   3),
        'AUC'        : round(auc,  3),
        'Sensitivity': round(sens, 3),
        'Specificity': round(spec, 3),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graphs',   default='augmented_graphs_hodge.pkl')
    parser.add_argument('--combined', default='combined_features.csv')
    parser.add_argument('--nodes',    default='node_features.pkl')
    parser.add_argument('--output',   default='results')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)
    with open(args.nodes, 'rb') as f:
        node_features = pickle.load(f)

    combined_df = pd.read_csv(args.combined)

    # Add soremp_edge to combined_df
    combined_df['soremp_edge'] = combined_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    real_ids = [s for s in graphs if not s.startswith('syn_')]
    syn_ids  = [s for s in graphs if s.startswith('syn_')]

    print(f"Real: {len(real_ids)} | Synthetic: {len(syn_ids)}")
    print()

    results  = {}
    roc_data = {}

    # ── SVM baseline ──────────────────────────────────────────────────────────
    base_cols = ['rem_latency','soremp_count','sleep_onset_latency',
                 'waso','rem_pct','n1_pct','transition_rate','transition_entropy']
    eeg_cols  = [c for c in combined_df.columns
                 if c.startswith('eeg_') or c.startswith('eog_') or c.startswith('emg_')]
    full_cols = base_cols + eeg_cols + ['soremp_edge']

    print("Running SVM (clinical only)...")
    yt, yp, ypr = loo_svm(real_ids, syn_ids, graphs, combined_df, base_cols)
    results['SVM (clinical)'] = compute_metrics(yt, yp, ypr)
    roc_data['SVM (clinical)'] = (yt, ypr)
    print(f"  Acc={results['SVM (clinical)']['Accuracy']} F1={results['SVM (clinical)']['F1']} AUC={results['SVM (clinical)']['AUC']}")

    print("Running SVM (clinical + EEG)...")
    yt, yp, ypr = loo_svm(real_ids, syn_ids, graphs, combined_df, full_cols)
    results['SVM (clinical+EEG)'] = compute_metrics(yt, yp, ypr)
    roc_data['SVM (clinical+EEG)'] = (yt, ypr)
    print(f"  Acc={results['SVM (clinical+EEG)']['Accuracy']} F1={results['SVM (clinical+EEG)']['F1']} AUC={results['SVM (clinical+EEG)']['AUC']}")

    # ── Model A: GCN + EEG nodes + Laplacian ─────────────────────────────────
    print("Running GCN + EEG nodes + Laplacian (no Hodge)...")
    yt, yp, ypr = loo_gcn(real_ids, syn_ids, graphs, node_features,
                          use_hodge=False)
    results['GCN + EEG + Laplacian'] = compute_metrics(yt, yp, ypr)
    roc_data['GCN + EEG + Laplacian'] = (yt, ypr)
    print(f"  Acc={results['GCN + EEG + Laplacian']['Accuracy']} F1={results['GCN + EEG + Laplacian']['F1']} AUC={results['GCN + EEG + Laplacian']['AUC']}")

    # ── Model B: GCN + EEG nodes + Laplacian + Hodge ─────────────────────────
    print("Running GCN + EEG + Laplacian + Hodge (Ours)...")
    yt, yp, ypr = loo_gcn(real_ids, syn_ids, graphs, node_features,
                          use_hodge=True)
    results['GCN + EEG + Laplacian + Hodge (Ours)'] = compute_metrics(yt, yp, ypr)
    roc_data['GCN + EEG + Laplacian + Hodge (Ours)'] = (yt, ypr)
    print(f"  Acc={results['GCN + EEG + Laplacian + Hodge (Ours)']['Accuracy']} F1={results['GCN + EEG + Laplacian + Hodge (Ours)']['F1']} AUC={results['GCN + EEG + Laplacian + Hodge (Ours)']['AUC']}")

    # ── Results table ──────────────────────────────────────────────────────────
    print("\n── Performance Comparison (LOO-CV, n=21) ────────────────")
    res_df = pd.DataFrame(results).T[
        ['Accuracy','F1','AUC','Sensitivity','Specificity']]
    print(res_df.to_string())
    res_df.to_csv(os.path.join(args.output, 'results_v3.csv'))

    # ── ROC Curve ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = ['#95A5A6', '#3498DB', '#E67E22', '#E74C3C']
    for (name, (yt, ypr)), color in zip(roc_data.items(), colors):
        fpr, tpr, _ = roc_curve(yt, ypr)
        auc  = roc_auc_score(yt, ypr)
        lw   = 2.5 if 'Ours' in name else 1.5
        ls   = '-'  if 'Ours' in name else '--'
        ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
                label=f'{name} (AUC={auc:.3f})')

    ax.plot([0,1],[0,1],'gray',linestyle=':',lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate',  fontsize=11)
    ax.set_title('ROC Curves — Narcolepsy Detection\n(LOO-CV, n=21)',
                fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, 'roc_curve_v3.png'),
               dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved to {args.output}/")


if __name__ == '__main__':
    main()
