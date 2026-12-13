"""
step2c_merge_features.py
------------------------
Merge clinical features (step2) + EEG spectral features (step2b)
into one combined feature set.

Also creates per-stage node features for GCN:
    Each sleep stage node gets its own EEG features:
    - W node   : theta_W, delta_W, eog_activity
    - N1 node  : theta_N1, delta_N1, sigma
    - N2 node  : theta_N2, delta_N2, sigma
    - N3 node  : theta_N3, delta_N3, delta (dominant)
    - REM node : theta_REM, delta_REM, eog_activity (eye movements)

Input:
    features.csv     (step2 clinical features)
    eeg_features.csv (step2b EEG spectral features)

Output:
    combined_features.csv  — all features merged
    node_features.pkl      — per-stage node features for GCN

Usage:
    python step2c_merge_features.py --clinical features.csv
                                     --eeg eeg_features.csv
                                     --out_features combined_features.csv
                                     --out_nodes node_features.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']


def build_node_features(row):
    """
    Build 5-node feature matrix for GCN.
    Each node = one sleep stage, features = stage-specific EEG.
    Shape: (5, n_features_per_node)
    """
    node_feats = []

    # W node: wake EEG — high theta = drowsy wake (narcolepsy signature)
    w_feats = [
        row.get('eeg_theta_W_mean',  0),
        row.get('eeg_delta_W_mean',  0),
        row.get('eeg_alpha_mean',    0),
        row.get('eog_activity_mean', 0),
        row.get('rem_latency',       0),      # clinical: how long to first REM
        row.get('sleep_onset_latency', 0),    # clinical: how long to fall asleep
    ]
    node_feats.append(w_feats)

    # N1 node: light sleep — sigma spindles important
    n1_feats = [
        row.get('eeg_theta_N1_mean', 0),
        row.get('eeg_delta_N1_mean', 0),
        row.get('eeg_sigma_mean',    0),
        row.get('emg_tone_mean',     0),
        row.get('n1_pct',            0),      # clinical: % time in N1
        row.get('transition_rate',   0),
    ]
    node_feats.append(n1_feats)

    # N2 node: core sleep — spindles + K-complexes
    n2_feats = [
        row.get('eeg_theta_N2_mean', 0),
        row.get('eeg_delta_N2_mean', 0),
        row.get('eeg_sigma_mean',    0),
        row.get('eeg_beta_mean',     0),
        row.get('waso',              0),      # clinical: wake after sleep onset
        row.get('transition_entropy', 0),
    ]
    node_feats.append(n2_feats)

    # N3 node: deep sleep — high delta (narcolepsy has LESS N3)
    n3_feats = [
        row.get('eeg_delta_N3_mean', 0),
        row.get('eeg_theta_N3_mean', 0),
        row.get('eeg_delta_mean',    0),
        row.get('eeg_sigma_std',     0),
        row.get('rem_pct',           0),      # clinical: % REM
        row.get('soremp_count',      0),
    ]
    node_feats.append(n3_feats)

    # REM node: dream sleep — theta + eye movements (narcolepsy enters too early)
    rem_feats = [
        row.get('eeg_theta_REM_mean', 0),
        row.get('eeg_delta_REM_mean', 0),
        row.get('eog_activity_mean',  0),    # eye movements during REM
        row.get('eog_activity_std',   0),
        row.get('soremp_count',       0),    # clinical: # early REM events
        row.get('soremp_edge',        0),    # Hodge: W/N1→REM transition prob
    ]
    node_feats.append(rem_feats)

    return np.array(node_feats, dtype=float)  # shape: (5, 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clinical',     default='features.csv')
    parser.add_argument('--eeg',          default='eeg_features.csv')
    parser.add_argument('--graphs',       default='augmented_graphs_hodge.pkl')
    parser.add_argument('--out_features', default='combined_features.csv')
    parser.add_argument('--out_nodes',    default='node_features.pkl')
    args = parser.parse_args()

    # Load
    clinical_df = pd.read_csv(args.clinical)
    eeg_df      = pd.read_csv(args.eeg)

    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)

    # Add soremp_edge from graphs
    clinical_df['soremp_edge'] = clinical_df['subject_id'].map(
        {sid: graphs[sid]['soremp_edge'] for sid in graphs
         if not sid.startswith('syn_')})

    # Merge on subject_id
    combined = clinical_df.merge(eeg_df, on=['subject_id','label'], how='left')
    combined.to_csv(args.out_features, index=False)
    print(f"Combined features: {combined.shape[0]} subjects, {combined.shape[1]-2} features")
    print(f"Saved → {args.out_features}")

    # Build node features for each real subject
    node_features = {}
    for _, row in combined.iterrows():
        sid   = row['subject_id']
        label = row['label']
        nf    = build_node_features(row)
        node_features[sid] = {
            'node_features' : nf,    # shape (5, 6)
            'label'         : label,
        }

    with open(args.out_nodes, 'wb') as f:
        pickle.dump(node_features, f)
    print(f"Saved node features → {args.out_nodes}")
    print(f"Node feature shape per subject: {nf.shape}")

    # Quick summary
    print("\n── Feature group summary ──────────────────────────────")
    narco  = combined[combined['label']==1]
    normal = combined[combined['label']==0]

    key_cols = ['eeg_delta_mean','eeg_theta_REM_mean',
                'eeg_theta_W_mean','eeg_sigma_mean','soremp_edge']
    print(f"{'Feature':25s} {'Narco':>10s} {'Normal':>10s}")
    print("-" * 48)
    for col in key_cols:
        if col in combined.columns:
            print(f"{col:25s} {narco[col].mean():10.4f} {normal[col].mean():10.4f}")


if __name__ == '__main__':
    main()
