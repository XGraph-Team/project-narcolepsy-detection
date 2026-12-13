"""
step3_recompute.py
------------------
Recompute full Hodge decomposition on augmented graphs (31 subjects)
and regenerate transition matrix heatmap.

Input : augmented_graphs.pkl  (from step4)
Output: augmented_graphs_hodge.pkl   — updated with full Hodge components
        transition_heatmap_augmented.png — heatmap with 15 narco vs 16 normal

Usage:
    python step3_recompute.py --input augmented_graphs.pkl
                               --output augmented_graphs_hodge.pkl
                               --figure transition_heatmap_augmented.png
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
S2I    = {s: i for i, s in enumerate(STAGES)}


# ── Hodge decomposition ───────────────────────────────────────────────────────

def hodge_decomposition(T):
    n      = T.shape[0]
    edges  = [(i, j) for i in range(n) for j in range(n) if T[i, j] > 0]
    n_edges = len(edges)

    if n_edges == 0:
        return np.zeros((n, n)), np.zeros((n, n)), 0.0, 0.0

    B     = np.zeros((n, n_edges))
    f_vec = np.zeros(n_edges)
    for e, (i, j) in enumerate(edges):
        B[i, e]  = -1.0
        B[j, e]  = +1.0
        f_vec[e] = T[i, j]

    BT         = B.T
    s, _, _, _ = np.linalg.lstsq(BT, f_vec, rcond=None)
    grad_f_vec = BT @ s

    grad_flow = np.zeros((n, n))
    for e, (i, j) in enumerate(edges):
        grad_flow[i, j] = grad_f_vec[e]

    curl_flow   = T - grad_flow
    soremp_edge = float(T[S2I['W'], S2I['REM']] + T[S2I['N1'], S2I['REM']])

    return grad_flow, curl_flow, soremp_edge


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_heatmaps(graphs, output_path):
    narco_T  = [graphs[s]['transition_matrix'] for s in graphs if graphs[s]['label'] == 1]
    normal_T = [graphs[s]['transition_matrix'] for s in graphs if graphs[s]['label'] == 0]

    narco_mean  = np.mean(narco_T,  axis=0)
    normal_mean = np.mean(normal_T, axis=0)
    diff        = narco_mean - normal_mean

    n_narco  = len(narco_T)
    n_normal = len(normal_T)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    vmin, vmax = 0, 0.6

    sns.heatmap(normal_mean, ax=axes[0], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='Blues', vmin=vmin, vmax=vmax)
    axes[0].set_title(f'Normal (mean, n={n_normal})', fontsize=13)
    axes[0].set_xlabel('To Stage')
    axes[0].set_ylabel('From Stage')

    sns.heatmap(narco_mean, ax=axes[1], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='Blues', vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Narcolepsy (mean, n={n_narco})', fontsize=13)
    axes[1].set_xlabel('To Stage')
    axes[1].set_ylabel('From Stage')

    sns.heatmap(diff, ax=axes[2], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='RdBu_r', center=0)
    axes[2].set_title('Difference (Narco - Normal)', fontsize=13)
    axes[2].set_xlabel('To Stage')
    axes[2].set_ylabel('From Stage')

    plt.suptitle('Sleep Stage Transition Matrices (After Augmentation)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved figure to {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  default='augmented_graphs.pkl',
                        help='augmented_graphs.pkl from step4')
    parser.add_argument('--output', default='augmented_graphs_hodge.pkl',
                        help='Updated graphs with full Hodge components')
    parser.add_argument('--figure', default='transition_heatmap_augmented.png',
                        help='Output heatmap figure')
    args = parser.parse_args()

    # Load
    with open(args.input, 'rb') as f:
        graphs = pickle.load(f)

    print(f"Loaded {len(graphs)} subjects")
    print(f"  Narcolepsy : {sum(1 for s in graphs if graphs[s]['label']==1)}")
    print(f"  Normal     : {sum(1 for s in graphs if graphs[s]['label']==0)}")
    print("\nRecomputing Hodge decomposition on all subjects...\n")

    # Recompute Hodge for all subjects
    summary = []
    for sid, data in graphs.items():
        T = data['transition_matrix']
        grad_flow, curl_flow, soremp_edge = hodge_decomposition(T)

        # Update graph data with full Hodge components
        graphs[sid]['grad_flow']   = grad_flow
        graphs[sid]['curl_flow']   = curl_flow
        graphs[sid]['soremp_edge'] = soremp_edge

        summary.append({
            'subject_id'  : sid,
            'label'       : data['label'],
            'soremp_edge' : round(soremp_edge, 4),
        })

        tag = 'narco' if data['label'] == 1 else 'normal'
        print(f"  {sid:15s}  [{tag}]  soremp_edge={soremp_edge:.4f}")

    # Save updated graphs
    with open(args.output, 'wb') as f:
        pickle.dump(graphs, f)
    print(f"\nSaved updated graphs to {args.output}")

    # Summary
    sdf = pd.DataFrame(summary)
    print("\n── SOREMP edge weight by group (after augmentation) ──")
    print(sdf.groupby('label')['soremp_edge'].agg(['mean','std','min','max']).round(4))

    # Regenerate heatmap
    plot_heatmaps(graphs, args.figure)


if __name__ == '__main__':
    main()
