"""
step3_visualize.py
------------------
Visualize transition matrices for narcolepsy vs normal.
Run after step3_graphs.py

Usage:
    python step3_visualize.py --input graphs.pkl --output transition_heatmap.png
"""

import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  default='graphs.pkl',             help='graphs.pkl')
    parser.add_argument('--output', default='transition_heatmap.png', help='Output figure')
    args = parser.parse_args()

    with open(args.input, 'rb') as f:
        graphs = pickle.load(f)

    # Average transition matrix for each group
    narco_T = []
    normal_T = []
    for sid, data in graphs.items():
        if data['label'] == 1:
            narco_T.append(data['transition_matrix'])
        else:
            normal_T.append(data['transition_matrix'])

    narco_mean  = np.mean(narco_T,  axis=0)
    normal_mean = np.mean(normal_T, axis=0)
    diff        = narco_mean - normal_mean

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    vmin, vmax = 0, 0.6

    sns.heatmap(normal_mean, ax=axes[0], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='Blues', vmin=vmin, vmax=vmax)
    axes[0].set_title('Normal (mean, n=16)', fontsize=13)
    axes[0].set_xlabel('To Stage')
    axes[0].set_ylabel('From Stage')

    sns.heatmap(narco_mean, ax=axes[1], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='Blues', vmin=vmin, vmax=vmax)
    axes[1].set_title('Narcolepsy (mean, n=5)', fontsize=13)
    axes[1].set_xlabel('To Stage')
    axes[1].set_ylabel('From Stage')

    sns.heatmap(diff, ax=axes[2], annot=True, fmt='.2f',
                xticklabels=STAGES, yticklabels=STAGES,
                cmap='RdBu_r', center=0)
    axes[2].set_title('Difference (Narco - Normal)', fontsize=13)
    axes[2].set_xlabel('To Stage')
    axes[2].set_ylabel('From Stage')

    plt.suptitle('Sleep Stage Transition Matrices', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"Saved figure to {args.output}")

if __name__ == '__main__':
    main()
