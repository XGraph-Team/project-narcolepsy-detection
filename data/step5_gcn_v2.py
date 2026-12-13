"""
step5_gcn_v2.py
---------------
GCN + Graph Laplacian classifier for narcolepsy detection.

New in v2:
    - Graph Laplacian eigenvalues added as features (5 eigenvalues per subject)
    - Graph Kernel + SVM baseline added
    - Ablation study table

Input:
    - augmented_graphs_hodge.pkl
    - augmented_features.csv

Usage:
    python step5_gcn_v2.py --graphs augmented_graphs_hodge.pkl
                            --features augmented_features.csv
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

N_STAGES = 5


# ── Graph Laplacian eigenvalues ───────────────────────────────────────────────

def laplacian_eigenvalues(T):
    """5 eigenvalues of the graph Laplacian L = D - T."""
    D = np.diag(T.sum(axis=1))
    L = D - T
    return np.sort(np.linalg.eigvalsh(L))


# ── Graph Kernel (WL-style) ───────────────────────────────────────────────────

def graph_kernel_features(T):
    """
    Simple graph kernel feature: flattened transition matrix + Laplacian eigenvalues.
    Used with SVM for Graph Kernel baseline.
    """
    eigs = laplacian_eigenvalues(T)
    return np.concatenate([T.flatten(), eigs])


# ── Build PyG graph ───────────────────────────────────────────────────────────

def build_graph(T, feature_vec, label):
    edges = [[i,j] for i in range(N_STAGES) for j in range(N_STAGES) if T[i,j]>0]
    ea    = [T[i,j] for i,j in edges]
    return Data(
        x          = torch.tensor(np.tile(feature_vec,(N_STAGES,1)), dtype=torch.float),
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_attr  = torch.tensor(ea,    dtype=torch.float),
        y          = torch.tensor([label], dtype=torch.long),
        batch      = torch.zeros(N_STAGES, dtype=torch.long)
    )


# ── GCN Model ─────────────────────────────────────────────────────────────────

class NarcolepsyGCN(nn.Module):
    def __init__(self, in_channels, hidden=32, dropout=0.3):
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


# ── LOO evaluation ────────────────────────────────────────────────────────────

def loo_evaluate(real_ids, syn_ids, graphs, feat_df,
                 feature_cols, use_gcn=True, epochs=200):
    scaler = MinMaxScaler()
    scaler.fit(feat_df[feature_cols].values.astype(float))

    feat_scaled = {}
    for sid in real_ids + syn_ids:
        row = feat_df[feat_df['subject_id'] == sid]
        if len(row) == 0: continue
        feat_scaled[sid] = scaler.transform(row[feature_cols].values)[0]

    y_true, y_pred, y_prob = [], [], []

    for test_id in real_ids:
        train_ids = [s for s in real_ids if s != test_id] + syn_ids

        if use_gcn:
            train_gs = [
                build_graph(graphs[s]['transition_matrix'],
                           feat_scaled[s], graphs[s]['label'])
                for s in train_ids if s in feat_scaled
            ]
            test_g = build_graph(
                graphs[test_id]['transition_matrix'],
                feat_scaled[test_id], graphs[test_id]['label']
            )
            model = NarcolepsyGCN(in_channels=len(feature_cols))
            opt   = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
            crit  = nn.CrossEntropyLoss()

            model.train()
            for _ in range(epochs):
                opt.zero_grad()
                for g in train_gs:
                    loss = crit(model(g), g.y)
                    loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                out  = model(test_g)
                pred = out.argmax(dim=1).item()
                prob = F.softmax(out, dim=1)[0, 1].item()
        else:
            # SVM / Graph Kernel SVM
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
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    cm  = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)
    sens = tp/(tp+fn) if (tp+fn)>0 else 0.0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
    return {'Accuracy': round(acc,3), 'F1': round(f1,3), 'AUC': round(auc,3),
            'Sensitivity': round(sens,3), 'Specificity': round(spec,3)}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graphs',   default='augmented_graphs_hodge.pkl')
    parser.add_argument('--features', default='augmented_features.csv')
    parser.add_argument('--output',   default='results')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)
    feat_df = pd.read_csv(args.features)

    # Add Hodge + Laplacian features
    feat_df['soremp_edge'] = feat_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs})

    for i in range(5):
        feat_df[f'lap_eig_{i+1}'] = feat_df['subject_id'].map(
            {sid: laplacian_eigenvalues(graphs[sid]['transition_matrix'])[i]
             for sid in graphs})

    # Add graph kernel features for baseline
    feat_df_gk = feat_df.copy()
    gk_cols = [f'gk_{i}' for i in range(N_STAGES*N_STAGES + 5)]
    gk_feats = feat_df['subject_id'].map(
        {sid: graph_kernel_features(graphs[sid]['transition_matrix'])
         for sid in graphs})
    gk_df = pd.DataFrame(gk_feats.tolist(), columns=gk_cols)
    feat_df_gk = pd.concat([feat_df_gk, gk_df], axis=1)

    real_ids = [s for s in graphs if not s.startswith('syn_')]
    syn_ids  = [s for s in graphs if s.startswith('syn_')]

    print(f"Real subjects : {len(real_ids)} "
          f"(Narco={sum(1 for s in real_ids if graphs[s]['label']==1)}, "
          f"Normal={sum(1 for s in real_ids if graphs[s]['label']==0)})")
    print(f"Synthetic     : {len(syn_ids)}")
    print()

    # Feature sets
    BASE_FEATS    = ['rem_latency','soremp_count','sleep_onset_latency',
                     'waso','rem_pct','n1_pct','transition_rate','transition_entropy']
    HODGE_FEATS   = BASE_FEATS + ['soremp_edge']
    LAP_FEATS     = BASE_FEATS + [f'lap_eig_{i+1}' for i in range(5)]
    FULL_FEATS    = BASE_FEATS + ['soremp_edge'] + [f'lap_eig_{i+1}' for i in range(5)]
    GK_FEATS      = BASE_FEATS + gk_cols

    results = {}
    roc_data = {}

    models_to_run = [
        ('SVM (no graph)',              BASE_FEATS,  False, feat_df),
        ('Graph Kernel + SVM',          GK_FEATS,    False, feat_df_gk),
        ('GCN (no Hodge)',              BASE_FEATS,  True,  feat_df),
        ('GCN + Hodge',                HODGE_FEATS, True,  feat_df),
        ('GCN + Laplacian',            LAP_FEATS,   True,  feat_df),
        ('GCN + Hodge + Laplacian (Ours)', FULL_FEATS, True, feat_df),
    ]

    for name, feats, use_gcn, df in models_to_run:
        print(f"Running {name}...")
        yt, yp, ypr = loo_evaluate(real_ids, syn_ids, graphs, df,
                                   feats, use_gcn=use_gcn)
        results[name] = compute_metrics(yt, yp, ypr)
        roc_data[name] = (yt, ypr)
        print(f"  {name}: Acc={results[name]['Accuracy']}, "
              f"F1={results[name]['F1']}, AUC={results[name]['AUC']}, "
              f"Sens={results[name]['Sensitivity']}, Spec={results[name]['Specificity']}")

    # ── Results table ──────────────────────────────────────────────────────────
    print("\n── Performance Comparison (LOO-CV on 21 real subjects) ──────────")
    res_df = pd.DataFrame(results).T[
        ['Accuracy','F1','AUC','Sensitivity','Specificity']]
    print(res_df.to_string())
    res_df.to_csv(os.path.join(args.output, 'results.csv'))

    # ── ROC Curve ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ['#95A5A6','#7F8C8D','#3498DB','#E67E22','#9B59B6','#E74C3C']
    for (name, (yt, ypr)), color in zip(roc_data.items(), colors):
        fpr, tpr, _ = roc_curve(yt, ypr)
        auc = roc_auc_score(yt, ypr)
        lw  = 2.5 if 'Ours' in name else 1.5
        ls  = '-' if 'Ours' in name else '--'
        ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
                label=f'{name} (AUC={auc:.3f})')

    ax.plot([0,1],[0,1],'gray',linestyle=':',lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curves — Narcolepsy Detection\n(LOO-CV, n=21 real subjects)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, 'roc_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nAll results saved to {args.output}/")


if __name__ == '__main__':
    main()
