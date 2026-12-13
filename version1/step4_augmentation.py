"""
step4_augmentation.py
---------------------
Augment the 5 narcolepsy subjects using SMOTE on feature vectors.

Input : features.csv   (from step2)
        graphs.pkl     (from step3)
Output: augmented_features.csv  — original 21 + synthetic narcolepsy samples
        augmented_graphs.pkl    — original 21 + synthetic transition matrices

Why augmentation:
    5 narcolepsy vs 16 normal is severely imbalanced.
    SMOTE generates synthetic narcolepsy samples by interpolating
    between real narcolepsy feature vectors.
    Target: ~15 narcolepsy samples to balance with 16 normals.

What SMOTE does:
    For each synthetic sample:
    1. Pick a real narcolepsy subject
    2. Find its nearest neighbor among other narcolepsy subjects
    3. Interpolate features between them with random weight
    Result: realistic but new narcolepsy feature vector

Usage:
    python step4_augmentation.py --features features.csv
                                  --graphs graphs.pkl
                                  --out_features augmented_features.csv
                                  --out_graphs augmented_graphs.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# ── Feature columns used for augmentation ────────────────────────────────────
FEATURE_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate', 'transition_entropy'
]

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
S2I    = {s: i for i, s in enumerate(STAGES)}


# ── SMOTE (manual, no library needed) ────────────────────────────────────────

def smote_features(narco_df, n_synthetic, random_state=42):
    """
    Generate n_synthetic samples from narcolepsy feature vectors.
    Uses k=1 nearest neighbor interpolation (safe for small n=5).
    """
    np.random.seed(random_state)

    X = narco_df[FEATURE_COLS].values.astype(float)
    n = X.shape[0]

    synthetic = []
    for _ in range(n_synthetic):
        # Pick random narcolepsy sample
        idx = np.random.randint(0, n)
        x   = X[idx]

        # Find nearest neighbor (excluding self)
        dists = [np.linalg.norm(x - X[j]) if j != idx else np.inf for j in range(n)]
        nn_idx = int(np.argmin(dists))
        x_nn   = X[nn_idx]

        # Interpolate
        alpha = np.random.uniform(0.2, 0.8)
        x_syn = x + alpha * (x_nn - x)

        synthetic.append(x_syn)

    syn_df = pd.DataFrame(synthetic, columns=FEATURE_COLS)
    return syn_df


def augment_transition_matrix(narco_graphs, n_synthetic, random_state=42):
    """
    Generate synthetic transition matrices by interpolating between
    real narcolepsy transition matrices.
    """
    np.random.seed(random_state + 1)

    narco_ids = list(narco_graphs.keys())
    matrices  = [narco_graphs[sid]['transition_matrix'] for sid in narco_ids]
    n         = len(matrices)

    synthetic_graphs = {}
    for k in range(n_synthetic):
        idx    = np.random.randint(0, n)
        T      = matrices[idx]
        dists  = [np.linalg.norm(T - matrices[j]) if j != idx else np.inf for j in range(n)]
        nn_idx = int(np.argmin(dists))
        T_nn   = matrices[nn_idx]

        alpha  = np.random.uniform(0.2, 0.8)
        T_syn  = T + alpha * (T_nn - T)

        # Re-normalize rows (ensure valid probability matrix)
        row_sums = T_syn.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        T_syn = T_syn / row_sums

        # Compute soremp_edge for synthetic sample
        soremp_edge = float(T_syn[S2I['W'], S2I['REM']] + T_syn[S2I['N1'], S2I['REM']])

        syn_id = f"syn_narco_{k+1}"
        synthetic_graphs[syn_id] = {
            'label'             : 1,
            'transition_matrix' : T_syn,
            'soremp_edge'       : soremp_edge,
        }

    return synthetic_graphs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features',     default='features.csv',          help='features.csv from step2')
    parser.add_argument('--graphs',       default='graphs.pkl',            help='graphs.pkl from step3')
    parser.add_argument('--out_features', default='augmented_features.csv', help='Output features CSV')
    parser.add_argument('--out_graphs',   default='augmented_graphs.pkl',   help='Output graphs pickle')
    parser.add_argument('--n_synthetic',  type=int, default=10,            help='Number of synthetic narcolepsy samples')
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    feat_df = pd.read_csv(args.features)
    with open(args.graphs, 'rb') as f:
        graphs = pickle.load(f)

    narco_df     = feat_df[feat_df['label'] == 1].copy()
    normal_df    = feat_df[feat_df['label'] == 0].copy()
    narco_graphs = {sid: graphs[sid] for sid in graphs if graphs[sid]['label'] == 1}

    print(f"Original: {len(narco_df)} narcolepsy, {len(normal_df)} normal")
    print(f"Generating {args.n_synthetic} synthetic narcolepsy samples...\n")

    # ── Augment features ──────────────────────────────────────────────────────
    syn_features = smote_features(narco_df, args.n_synthetic)

    # Add metadata columns
    syn_rows = []
    for i, row in syn_features.iterrows():
        syn_row = {'subject_id': f'syn_narco_{i+1}', 'label': 1, 'total_epochs': 0}
        syn_row.update(row.to_dict())
        syn_rows.append(syn_row)

    syn_df = pd.DataFrame(syn_rows)

    # Combine original + synthetic
    augmented_features = pd.concat([feat_df, syn_df], ignore_index=True)
    augmented_features.to_csv(args.out_features, index=False)

    # ── Augment graphs ────────────────────────────────────────────────────────
    syn_graphs = augment_transition_matrix(narco_graphs, args.n_synthetic)
    augmented_graphs = {**graphs, **syn_graphs}

    with open(args.out_graphs, 'wb') as f:
        pickle.dump(augmented_graphs, f)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("── Augmented dataset summary ────────────────────────")
    print(augmented_features.groupby('label')[FEATURE_COLS].mean().round(2))
    print(f"\nTotal subjects : {len(augmented_features)}")
    print(f"  Narcolepsy   : {(augmented_features['label']==1).sum()} (5 real + {args.n_synthetic} synthetic)")
    print(f"  Normal       : {(augmented_features['label']==0).sum()}")
    print(f"\nSaved: {args.out_features}")
    print(f"Saved: {args.out_graphs}")

    # ── Verify synthetic narcolepsy features look realistic ───────────────────
    print("\n── Real narcolepsy mean vs Synthetic narcolepsy mean ──")
    real_mean = narco_df[FEATURE_COLS].mean()
    syn_mean  = syn_df[FEATURE_COLS].mean()
    compare   = pd.DataFrame({'real': real_mean, 'synthetic': syn_mean}).round(3)
    print(compare)


if __name__ == '__main__':
    main()
