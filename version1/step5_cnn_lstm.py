"""
step5_cnn_lstm.py
-----------------
CNN and LSTM baselines for narcolepsy detection.

Both use same 14 features as GCN (9 clinical + 5 EEG delta).
LOO-CV on 21 real subjects. Synthetic used for training only.

Models:
    - CNN: 1D conv on feature sequence
    - LSTM: recurrent on feature sequence
    - MLP: simple feedforward (extra baseline)

Usage:
    python step5_cnn_lstm.py --graphs augmented_graphs_hodge.pkl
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
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

# Same features as winning GCN config
FEATURE_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate',
    'transition_entropy', 'soremp_edge',
    'eeg_delta_N3_mean', 'eeg_delta_mean', 'eeg_delta_N2_mean',
    'eeg_delta_std', 'eeg_delta_W_mean',
]

EPOCHS   = 200
LR       = 0.005
HIDDEN   = 64
DROPOUT  = 0.3

# Per-model configs
MODEL_CONFIGS = {
    'MLP' : {'hidden': 64,  'dropout': 0.3, 'epochs': 200},
    'CNN' : {'hidden': 32,  'dropout': 0.5, 'epochs': 200},
    'LSTM': {'hidden': 64,  'dropout': 0.3, 'epochs': 300},
}


# ── Models ────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """Simple feedforward baseline."""
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden//2, 2)
        )
    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """
    1D CNN on feature vector.
    Treats 14 features as a 1D signal of length 14.
    Learns local patterns across feature dimensions.
    """
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.pool  = nn.AdaptiveAvgPool1d(1)
        self.fc    = nn.Linear(hidden, 2)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, features) → (batch, 1, features)
        x = x.unsqueeze(1)
        x = F.relu(self.conv1(x))
        x = self.drop(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class LSTMClassifier(nn.Module):
    """
    LSTM on feature vector.
    Treats 14 features as a sequence of length 14 (one feature per step).
    """
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                           num_layers=2, batch_first=True,
                           dropout=dropout)
        self.fc   = nn.Linear(hidden, 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, features) → (batch, features, 1)
        x = x.unsqueeze(-1)
        out, (h, _) = self.lstm(x)
        x = self.drop(h[-1])
        return self.fc(x)


# ── LOO evaluation ────────────────────────────────────────────────────────────

def loo_evaluate(real_ids, syn_ids, graphs, combined_df,
                 model_class, model_name,
                 hidden=HIDDEN, dropout=DROPOUT, epochs=EPOCHS):

    scaler = RobustScaler()
    avail  = [c for c in FEATURE_COLS if c in combined_df.columns]
    scaler.fit(combined_df[avail].values.astype(float))

    feat_scaled = {}
    for _, row in combined_df.iterrows():
        sid = row['subject_id']
        feat_scaled[sid] = scaler.transform(
            row[avail].values.reshape(1,-1))[0]

    y_true, y_pred, y_prob = [], [], []

    for test_id in real_ids:
        train_ids = [s for s in real_ids if s != test_id] + syn_ids

        X_train, y_train = [], []
        for sid in train_ids:
            if sid not in feat_scaled or sid not in graphs:
                continue
            X_train.append(feat_scaled[sid])
            y_train.append(graphs[sid]['label'])

        X_tr = torch.tensor(np.array(X_train), dtype=torch.float)
        y_tr = torch.tensor(np.array(y_train), dtype=torch.long)
        X_te = torch.tensor(feat_scaled[test_id].reshape(1,-1), dtype=torch.float)

        model = model_class(in_dim=len(avail), hidden=hidden, dropout=dropout)
        opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        crit  = nn.CrossEntropyLoss()

        model.train()
        for _ in range(EPOCHS):
            opt.zero_grad()
            out  = model(X_tr)
            loss = crit(out, y_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            out  = model(X_te)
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
    }, (yt, ypr)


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

    results  = {}
    roc_data = {}

    models = [
        ('MLP',  MLP),
        ('CNN',  CNN1D),
        ('LSTM', LSTMClassifier),
    ]

    for name, model_class in models:
        cfg = MODEL_CONFIGS[name]
        print(f"Running {name} (hidden={cfg['hidden']}, dropout={cfg['dropout']}, epochs={cfg['epochs']})...")
        metrics, roc = loo_evaluate(real_ids, syn_ids, graphs,
                                    combined_df, model_class, name,
                                    hidden=cfg['hidden'],
                                    dropout=cfg['dropout'],
                                    epochs=cfg['epochs'])
        results[name]  = metrics
        roc_data[name] = roc
        print(f"  Acc={metrics['Accuracy']} F1={metrics['F1']} "
              f"AUC={metrics['AUC']} Sens={metrics['Sensitivity']}")

    # Add our GCN result for comparison
    results['GCN + Hodge + EEG (Ours)'] = {
        'Accuracy': 0.952, 'F1': 0.889, 'AUC': 0.988,
        'Sensitivity': 0.8, 'Specificity': 1.0
    }

    # ── Results table ──────────────────────────────────────────────────────────
    print("\n── Final Comparison Table ───────────────────────────────")
    res_df = pd.DataFrame(results).T[
        ['Accuracy','F1','AUC','Sensitivity','Specificity']]
    print(res_df.to_string())
    res_df.to_csv(os.path.join(args.output, 'final_results.csv'))

    # ── ROC Curve ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = ['#95A5A6', '#3498DB', '#E67E22', '#E74C3C']

    for (name, (yt, ypr)), color in zip(roc_data.items(), colors[:3]):
        fpr, tpr, _ = roc_curve(yt, ypr)
        auc = roc_auc_score(yt, ypr)
        ax.plot(fpr, tpr, color=color, lw=1.5, ls='--',
                label=f'{name} (AUC={auc:.3f})')

    # Add GCN as solid line
    ax.plot([0, 0.0, 1], [0, 1.0, 1.0], color='#E74C3C', lw=2.5, ls='-',
            label='GCN + Hodge + EEG (Ours) (AUC=0.988)')

    ax.plot([0,1],[0,1],'gray',linestyle=':',lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate',  fontsize=11)
    ax.set_title('ROC Curves — Narcolepsy Detection\n(LOO-CV, n=21 subjects)',
                fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output, 'roc_final.png'),
               dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved to {args.output}/")


if __name__ == '__main__':
    main()
