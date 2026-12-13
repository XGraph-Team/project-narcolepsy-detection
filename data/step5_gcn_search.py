"""
step5_gcn_search.py
-------------------
GCN with feature selection + hyperparameter search.

Tests:
    - 3 feature sets: 9+5, 9+10, 9+15 (clinical+Hodge + top EEG)
    - 2 hidden sizes: 32, 64
    - 2 dropout rates: 0.3, 0.5
    - 2 epoch counts: 200, 300

Picks best combination based on AUC on LOO-CV (21 real subjects).

Usage:
    python step5_gcn_search.py --graphs augmented_graphs_hodge.pkl
                                --combined combined_features.csv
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
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

N_STAGES = 5

# ── Feature sets ──────────────────────────────────────────────────────────────

CLINICAL = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate',
    'transition_entropy', 'soremp_edge'
]

# Top 5 EEG features by separation ratio
TOP5_EEG = [
    'eeg_delta_N3_mean',
    'eeg_delta_mean',
    'eeg_delta_N2_mean',
    'eeg_delta_std',
    'eeg_delta_W_mean',
]

# Top 10 EEG features
TOP10_EEG = TOP5_EEG + [
    'eeg_theta_REM_mean',
    'eeg_theta_N3_mean',
    'eeg_delta_N1_mean',
    'eeg_delta_REM_mean',
    'eeg_alpha_std',
]

# Top 15 EEG features
TOP15_EEG = TOP10_EEG + [
    'eeg_theta_std',
    'eeg_sigma_std',
    'eeg_alpha_mean',
    'eeg_theta_N2_mean',
    'eeg_theta_W_mean',
]

FEATURE_SETS = {
    '9_clinical + 5_EEG':  CLINICAL + TOP5_EEG,
    '9_clinical + 10_EEG': CLINICAL + TOP10_EEG,
    '9_clinical + 15_EEG': CLINICAL + TOP15_EEG,
}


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


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph(T, feature_vec, label):
    edges = [[i,j] for i in range(N_STAGES) for j in range(N_STAGES) if T[i,j]>0]
    ea    = [T[i,j] for i,j in edges]
    if not edges:
        edges = [[i,i] for i in range(N_STAGES)]
        ea    = [1.0/N_STAGES]*N_STAGES
    return Data(
        x          = torch.tensor(np.tile(feature_vec,(N_STAGES,1)), dtype=torch.float),
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_attr  = torch.tensor(ea,   dtype=torch.float),
        y          = torch.tensor([label], dtype=torch.long),
        batch      = torch.zeros(N_STAGES, dtype=torch.long)
    )


# ── LOO evaluation ────────────────────────────────────────────────────────────

def loo_evaluate(real_ids, syn_ids, graphs, combined_df,
                 feature_cols, hidden=32, dropout=0.3, epochs=200):

    # Use RobustScaler — better for EEG outliers
    scaler = RobustScaler()
    all_feats = combined_df[feature_cols].values.astype(float)
    scaler.fit(all_feats)

    feat_scaled = {}
    for _, row in combined_df.iterrows():
        sid = row['subject_id']
        feat_scaled[sid] = scaler.transform(
            row[feature_cols].values.reshape(1,-1))[0]

    y_true, y_pred, y_prob = [], [], []

    for test_id in real_ids:
        train_ids = [s for s in real_ids if s != test_id] + syn_ids

        train_gs = []
        for sid in train_ids:
            if sid not in feat_scaled or sid not in graphs:
                continue
            T     = graphs[sid]['transition_matrix']
            label = graphs[sid]['label']
            g     = build_graph(T, feat_scaled[sid], label)
            train_gs.append(g)

        test_g = build_graph(
            graphs[test_id]['transition_matrix'],
            feat_scaled[test_id],
            graphs[test_id]['label']
        )

        model = NarcolepsyGCN(in_channels=len(feature_cols),
                             hidden=hidden, dropout=dropout)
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
            prob = F.softmax(out, dim=1)[0,1].item()

        y_true.append(graphs[test_id]['label'])
        y_pred.append(pred)
        y_prob.append(prob)

    yt, yp, ypr = np.array(y_true), np.array(y_pred), np.array(y_prob)
    cm = confusion_matrix(yt, yp)
    tn,fp,fn,tp = cm.ravel() if cm.shape==(2,2) else (0,0,0,0)

    return {
        'Accuracy'   : round(accuracy_score(yt,yp), 3),
        'F1'         : round(f1_score(yt,yp,zero_division=0), 3),
        'AUC'        : round(roc_auc_score(yt,ypr), 3),
        'Sensitivity': round(tp/(tp+fn) if (tp+fn)>0 else 0, 3),
        'Specificity': round(tn/(tn+fp) if (tn+fp)>0 else 0, 3),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graphs',   default='augmented_graphs_hodge.pkl')
    parser.add_argument('--combined', default='combined_features.csv')
    parser.add_argument('--output',   default='results')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)

    combined_df = pd.read_csv(args.combined)
    combined_df['soremp_edge'] = combined_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    real_ids = [s for s in graphs if not s.startswith('syn_')]
    syn_ids  = [s for s in graphs if s.startswith('syn_')]

    # Hyperparameter grid
    hidden_sizes = [32, 64]
    dropouts     = [0.3, 0.5]
    epoch_counts = [200, 300]

    all_results = []
    best_auc    = 0
    best_config = None
    best_metrics = None

    total = len(FEATURE_SETS) * len(hidden_sizes) * len(dropouts) * len(epoch_counts)
    run   = 0

    for feat_name, feat_cols in FEATURE_SETS.items():
        # Check available columns
        available = [c for c in feat_cols if c in combined_df.columns]
        missing   = [c for c in feat_cols if c not in combined_df.columns]
        if missing:
            print(f"  [!] Missing columns: {missing[:3]}...")

        for hidden in hidden_sizes:
            for dropout in dropouts:
                for epochs in epoch_counts:
                    run += 1
                    config = f"{feat_name} | hidden={hidden} | drop={dropout} | ep={epochs}"
                    print(f"[{run}/{total}] {config}")

                    metrics = loo_evaluate(
                        real_ids, syn_ids, graphs, combined_df,
                        available, hidden=hidden,
                        dropout=dropout, epochs=epochs
                    )

                    print(f"  → Acc={metrics['Accuracy']} F1={metrics['F1']} "
                          f"AUC={metrics['AUC']} Sens={metrics['Sensitivity']}")

                    all_results.append({
                        'Config'     : config,
                        'Features'   : feat_name,
                        'Hidden'     : hidden,
                        'Dropout'    : dropout,
                        'Epochs'     : epochs,
                        **metrics
                    })

                    if metrics['AUC'] > best_auc:
                        best_auc     = metrics['AUC']
                        best_config  = config
                        best_metrics = metrics

    # Save all results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(args.output, 'search_results.csv'), index=False)

    print("\n── Best Configuration ───────────────────────────────────")
    print(f"Config : {best_config}")
    print(f"Metrics: {best_metrics}")

    print("\n── Top 5 Configurations by AUC ─────────────────────────")
    top5 = results_df.nlargest(5, 'AUC')[
        ['Config','Accuracy','F1','AUC','Sensitivity','Specificity']]
    print(top5.to_string(index=False))

    print(f"\nAll results saved to {args.output}/search_results.csv")


if __name__ == '__main__':
    main()
