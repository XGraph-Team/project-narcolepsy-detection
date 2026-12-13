"""
step3_graphs.py
---------------
Build sleep stage transition graphs and apply Hodge decomposition.

Input : subjects.csv
Output: graphs.pkl         — transition matrices + Hodge features per subject
        graphs_summary.csv — scalar features per subject for inspection

What this script does:
    1. Build a 5x5 directed weighted transition graph per subject
       Nodes  : W, N1, N2, N3, REM
       Edges  : T[i,j] = P(stage_j | currently in stage_i)

    2. Apply Hodge decomposition on the edge flow
       f = grad(s) + curl(A) + harmonic
       - Gradient flow : flow explained by a node potential (ordered sleep)
       - Curl flow     : residual cyclic flow

    3. Extract SOREMP edge weight from transition matrix
       soremp_edge = T[W->REM] + T[N1->REM]
       This is the clinical narcolepsy signature edge — direct jump to REM.
       Narcolepsy mean = 0.056, Normal mean = 0.014 (4x separation)

    4. Save full transition matrix as GCN input + scalar features

Usage:
    python step3_graphs.py --input subjects.csv --output graphs.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd


# ── Stage setup ───────────────────────────────────────────────────────────────
STAGES   = ['W', 'N1', 'N2', 'N3', 'REM']
N_STAGES = len(STAGES)
S2I      = {s: i for i, s in enumerate(STAGES)}


# ── Transition matrix ─────────────────────────────────────────────────────────

def build_transition_matrix(seq):
    """
    Build 5x5 row-normalized transition probability matrix.
    T[i][j] = P(go to stage j | currently in stage i)
    """
    T = np.zeros((N_STAGES, N_STAGES), dtype=float)
    for k in range(1, len(seq)):
        s_prev, s_curr = seq[k-1], seq[k]
        if s_prev in S2I and s_curr in S2I:
            T[S2I[s_prev], S2I[s_curr]] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return T / row_sums


# ── Hodge decomposition ───────────────────────────────────────────────────────

def hodge_decomposition(T):
    """
    Decompose edge flow f into gradient + curl components.

    f = grad(s) + curl

    grad(s) : flow explained by node potentials (ordered progression)
    curl    : residual cyclic flow (looping patterns)

    Returns:
        grad_flow    : 5x5 gradient component
        curl_flow    : 5x5 curl component
        soremp_edge  : T[W->REM] + T[N1->REM] — narcolepsy signature
    """
    n = T.shape[0]

    # Build edges list and incidence matrix
    edges  = [(i, j) for i in range(n) for j in range(n) if T[i, j] > 0]
    n_edges = len(edges)

    if n_edges == 0:
        return np.zeros((n, n)), np.zeros((n, n)), 0.0

    # Incidence matrix B: shape (n_nodes, n_edges)
    # B[tail, e] = -1,  B[head, e] = +1
    B     = np.zeros((n, n_edges))
    f_vec = np.zeros(n_edges)
    for e, (i, j) in enumerate(edges):
        B[i, e]  = -1.0
        B[j, e]  = +1.0
        f_vec[e] = T[i, j]

    # Solve for node potentials: B^T s ≈ f
    BT          = B.T
    s, _, _, _  = np.linalg.lstsq(BT, f_vec, rcond=None)
    grad_f_vec  = BT @ s

    # Reconstruct gradient matrix
    grad_flow = np.zeros((n, n))
    for e, (i, j) in enumerate(edges):
        grad_flow[i, j] = grad_f_vec[e]

    # Curl = total flow - gradient flow
    curl_flow = T - grad_flow

    # SOREMP edge weight: direct W->REM and N1->REM transitions
    soremp_edge = float(T[S2I['W'], S2I['REM']] + T[S2I['N1'], S2I['REM']])

    return grad_flow, curl_flow, soremp_edge


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',   default='subjects.csv',      help='Input CSV')
    parser.add_argument('--output',  default='graphs.pkl',        help='Output pickle')
    parser.add_argument('--summary', default='graphs_summary.csv', help='Summary CSV')
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} subjects\n")

    graphs  = {}
    summary = []

    for _, row in df.iterrows():
        sid   = row['subject_id']
        label = row['label']
        seq   = [s.strip() for s in row['stage_sequence'].split(',')]

        # Build transition matrix
        T = build_transition_matrix(seq)

        # Hodge decomposition
        grad_flow, curl_flow, soremp_edge = hodge_decomposition(T)

        # Store everything needed for GCN
        graphs[sid] = {
            'label'             : label,
            'transition_matrix' : T,          # 5x5 — GCN input
            'grad_flow'         : grad_flow,   # 5x5 — Hodge gradient
            'curl_flow'         : curl_flow,   # 5x5 — Hodge curl
            'soremp_edge'       : soremp_edge, # scalar — narcolepsy biomarker
        }

        summary.append({
            'subject_id'  : sid,
            'label'       : label,
            'soremp_edge' : round(soremp_edge, 4),
        })

        print(f"  {sid:10s}  label={label}  soremp_edge={soremp_edge:.4f}")

    # Save
    with open(args.output, 'wb') as f:
        pickle.dump(graphs, f)
    print(f"\nSaved graphs to {args.output}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(args.summary, index=False)
    print(f"Saved summary to {args.summary}")

    # Group means
    print("\n── SOREMP edge weight by group ──────────────────────")
    print(summary_df.groupby('label')['soremp_edge'].mean().round(4))
    print("\n  label=0: Normal | label=1: Narcolepsy")
    print("  Narcolepsy expected ~4x higher than Normal")


if __name__ == '__main__':
    main()
