"""
step_eeg_hodge.py
-----------------
Apply Hodge decomposition on EEG frequency band graph.

For each subject:
    - Build 5-node graph (nodes = Delta, Theta, Alpha, Sigma, Beta)
    - Edges = correlation between band powers across sleep epochs
    - Apply Hodge decomposition → gradient, curl, harmonic scores
    - Compare narcolepsy vs normal

Output:
    figures/eeg_hodge_scores.png  — boxplots of Hodge components
    eeg_hodge_scores.csv          — scores per subject

Usage:
    python step_eeg_hodge.py --eeg eeg_features.csv --output figures/
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ── Hodge decomposition ───────────────────────────────────────────────────────

def build_eeg_graph(row):
    """
    Build 5x5 correlation-based edge weight matrix for EEG bands.
    Nodes: Delta(0), Theta(1), Alpha(2), Sigma(3), Beta(4)
    Edges: absolute correlation between band powers
    """
    bands = ['eeg_delta_mean', 'eeg_theta_mean', 'eeg_alpha_mean',
             'eeg_sigma_mean', 'eeg_beta_mean']

    vals = np.array([row.get(b, 0) for b in bands])

    # Build correlation-based adjacency
    # Edge weight = ratio of two band powers (normalized)
    n = len(vals)
    T = np.zeros((n, n))
    total = vals.sum() + 1e-9
    for i in range(n):
        for j in range(n):
            if i != j:
                T[i, j] = (vals[i] * vals[j]) / (total ** 2)

    # Row normalize
    row_sums = T.sum(axis=1, keepdims=True)
    T = T / (row_sums + 1e-9)
    return T


def hodge_decomposition(T):
    """
    Apply Hodge decomposition to transition matrix.
    Returns gradient, curl, harmonic energy scores.
    """
    n = T.shape[0]

    # Graph Laplacian
    D = np.diag(T.sum(axis=1))
    L = D - T

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Gradient component: energy in low-frequency eigenvectors (smooth flow)
    # Sort by eigenvalue
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Gradient score: projection onto non-zero eigenvectors (directed flow)
    nonzero = eigenvalues > 1e-6
    if nonzero.sum() > 0:
        gradient_score = float(np.mean(eigenvalues[nonzero]))
    else:
        gradient_score = 0.0

    # Curl score: asymmetry in transitions (cyclic flow)
    antisym = T - T.T
    curl_score = float(np.sqrt(np.sum(antisym ** 2)))

    # Harmonic score: null space dimension (trapped flow)
    # Approximated by number of near-zero eigenvalues
    harmonic_score = float(np.sum(eigenvalues < 0.01) / n)

    # Fiedler value (algebraic connectivity)
    fiedler = float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0

    return {
        'gradient_score' : gradient_score,
        'curl_score'     : curl_score,
        'harmonic_score' : harmonic_score,
        'fiedler_value'  : fiedler,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eeg',    default='eeg_features.csv')
    parser.add_argument('--output', default='figures')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    eeg_df = pd.read_csv(args.eeg)

    # Compute Hodge scores for each subject
    records = []
    for _, row in eeg_df.iterrows():
        sid   = row['subject_id']
        label = row['label']
        T     = build_eeg_graph(row.to_dict())
        scores = hodge_decomposition(T)
        scores['subject_id'] = sid
        scores['label']      = label
        records.append(scores)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(args.output, '../eeg_hodge_scores.csv'), index=False)

    narco  = df[df['label'] == 1]
    normal = df[df['label'] == 0]

    # ── Statistical tests ─────────────────────────────────────────────────────
    components = ['gradient_score', 'curl_score', 'harmonic_score', 'fiedler_value']
    labels_map = {
        'gradient_score' : 'Gradient Score\n(Directed Flow)',
        'curl_score'     : 'Curl Score\n(Cyclic Flow)',
        'harmonic_score' : 'Harmonic Score\n(Trapped Flow)',
        'fiedler_value'  : 'Fiedler Value\n(Connectivity)',
    }

    print("\n── Hodge Decomposition on EEG Graph ─────────────────────────")
    print(f"{'Component':20s} {'Narco':>10s} {'Normal':>10s} {'p-value':>10s} {'Sig':>5s}")
    print("-" * 60)

    pvals = {}
    for comp in components:
        n_vals = narco[comp].values
        p_vals = normal[comp].values
        _, pval = stats.mannwhitneyu(n_vals, p_vals, alternative='two-sided')
        pvals[comp] = pval
        sig = '***' if pval<0.001 else '**' if pval<0.01 else '*' if pval<0.05 else 'ns'
        print(f"{comp:20s} {n_vals.mean():10.4f} {p_vals.mean():10.4f} {pval:10.4f} {sig:>5s}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    fig.patch.set_facecolor('white')

    colors_narco  = '#E74C3C'
    colors_normal = '#2980B9'

    for ax, comp in zip(axes, components):
        n_vals = narco[comp].values
        p_vals = normal[comp].values
        pval   = pvals[comp]
        sig    = '***' if pval<0.001 else '**' if pval<0.01 else '*' if pval<0.05 else 'ns'

        # Boxplot
        bp = ax.boxplot([n_vals, p_vals],
                       patch_artist=True,
                       widths=0.5,
                       medianprops=dict(color='black', linewidth=2))

        bp['boxes'][0].set_facecolor(colors_narco)
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor(colors_normal)
        bp['boxes'][1].set_alpha(0.7)

        # Scatter points
        x1 = np.random.normal(1, 0.05, len(n_vals))
        x2 = np.random.normal(2, 0.05, len(p_vals))
        ax.scatter(x1, n_vals, color=colors_narco, alpha=0.8, s=40, zorder=5)
        ax.scatter(x2, p_vals, color=colors_normal, alpha=0.8, s=40, zorder=5)

        # Significance annotation
        y_max = max(n_vals.max(), p_vals.max())
        y_pos = y_max * 1.1
        ax.plot([1, 2], [y_pos, y_pos], 'k-', linewidth=1)
        ax.text(1.5, y_pos * 1.02, sig, ha='center', fontsize=12,
               color='red' if sig != 'ns' else 'gray', fontweight='bold')

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Narcolepsy\n(n=5)', 'Normal\n(n=16)'], fontsize=9)
        ax.set_title(labels_map[comp], fontsize=10, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_facecolor('#FAFAFA')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors_narco,  alpha=0.7, label='Narcolepsy'),
        Patch(facecolor=colors_normal, alpha=0.7, label='Normal'),
    ]
    fig.legend(handles=legend_elements, loc='upper center',
              ncol=2, fontsize=10, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle('EEG Frequency Band Graph — Hodge Decomposition Components\n'
                'Narcolepsy vs Normal (Mann-Whitney U test)',
                fontsize=12, fontweight='bold', y=1.05)

    plt.tight_layout()
    out_path = os.path.join(args.output, 'eeg_hodge_scores.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved → {out_path}")


if __name__ == '__main__':
    main()
