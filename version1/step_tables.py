"""
step_tables.py
--------------
Generate all 7 tables for the BIBM paper.

Table I   - Subject statistics
Table II  - Sleep epoch statistics per stage
Table III - LOO-CV split details
Table IV  - Performance comparison (MLP, CNN, LSTM, GCN)
Table V   - Ablation study
Table VI  - Feature importance (Cohen d)
Table VII - EEG band power per stage

Output: tables/ directory with CSV + printed formatted tables

Usage:
    python step_tables.py --subjects subjects.csv
                           --features features.csv
                           --eeg eeg_features.csv
                           --output tables/
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from collections import defaultdict


# ── Table I: Subject statistics ───────────────────────────────────────────────

def table1(subjects_df, output_dir):
    """Subject statistics — narcolepsy vs normal."""

    narco  = subjects_df[subjects_df['label'] == 1]
    normal = subjects_df[subjects_df['label'] == 0]

    # Compute total epochs per group
    narco_epochs  = narco['total_epochs'].sum()
    normal_epochs = normal['total_epochs'].sum()
    all_epochs    = subjects_df['total_epochs'].sum()

    data = {
        'Group'         : ['All', 'Narcolepsy', 'Normal'],
        'N'             : [len(subjects_df), len(narco), len(normal)],
        'Total Epochs'  : [all_epochs, narco_epochs, normal_epochs],
        'Mean Epochs'   : [
            round(subjects_df['total_epochs'].mean(), 1),
            round(narco['total_epochs'].mean(), 1),
            round(normal['total_epochs'].mean(), 1),
        ],
        'Min Epochs'    : [
            subjects_df['total_epochs'].min(),
            narco['total_epochs'].min(),
            normal['total_epochs'].min(),
        ],
        'Max Epochs'    : [
            subjects_df['total_epochs'].max(),
            narco['total_epochs'].max(),
            normal['total_epochs'].max(),
        ],
    }

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, 'table1_subject_stats.csv'), index=False)

    print("\n── Table I: Subject Statistics ──────────────────────────────")
    print(df.to_string(index=False))
    return df


# ── Table II: Sleep epoch statistics ──────────────────────────────────────────

def table2(subjects_df, output_dir):
    """Sleep epoch % per stage — narcolepsy vs normal."""

    STAGES = ['W', 'N1', 'N2', 'N3', 'REM']

    def stage_counts(group_df):
        counts = defaultdict(int)
        total  = 0
        for _, row in group_df.iterrows():
            seq = [s.strip() for s in row['stage_sequence'].split(',')]
            for s in seq:
                if s in STAGES:
                    counts[s] += 1
                    total     += 1
        return counts, total

    groups = {
        'All'        : subjects_df,
        'Narcolepsy' : subjects_df[subjects_df['label'] == 1],
        'Normal'     : subjects_df[subjects_df['label'] == 0],
    }

    rows = []
    for group_name, group_df in groups.items():
        counts, total = stage_counts(group_df)
        row = {'Dataset': group_name, 'All Epochs': total}
        for stage in STAGES:
            n   = counts[stage]
            pct = round(100 * n / total, 2) if total > 0 else 0
            row[f'{stage} (n)']  = n
            row[f'{stage} (%)']  = pct
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'table2_epoch_stats.csv'), index=False)

    # Formatted print
    print("\n── Table II: Sleep Epoch Statistics ─────────────────────────")
    cols = ['Dataset', 'All Epochs'] + [f'{s} (%)' for s in STAGES]
    print(df[cols].to_string(index=False))
    return df


# ── Table III: LOO-CV split ────────────────────────────────────────────────────

def table3(subjects_df, output_dir):
    """LOO-CV split details."""

    narco_ids  = list(subjects_df[subjects_df['label']==1]['subject_id'])
    normal_ids = list(subjects_df[subjects_df['label']==0]['subject_id'])
    all_ids    = list(subjects_df['subject_id'])

    rows = []
    for i, test_id in enumerate(all_ids):
        label      = subjects_df[subjects_df['subject_id']==test_id]['label'].values[0]
        train_n    = sum(1 for s in all_ids if s != test_id and
                        subjects_df[subjects_df['subject_id']==s]['label'].values[0]==0)
        train_p    = sum(1 for s in all_ids if s != test_id and
                        subjects_df[subjects_df['subject_id']==s]['label'].values[0]==1)
        rows.append({
            'Fold'        : i + 1,
            'Test Subject': test_id,
            'Test Label'  : 'Narcolepsy' if label == 1 else 'Normal',
            'Train Narco' : train_p + 10,  # +10 synthetic
            'Train Normal': train_n,
            'Train Total' : train_p + 10 + train_n,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'table3_loo_splits.csv'), index=False)

    print("\n── Table III: LOO-CV Split Details (first 5 folds shown) ───")
    print(df.head(5).to_string(index=False))
    print(f"  ... {len(df)} folds total")
    return df


# ── Table IV: Performance comparison ─────────────────────────────────────────

def table4(output_dir):
    """Performance comparison — baselines vs our model."""

    data = {
        'Method'     : ['MLP', 'CNN', 'LSTM',
                        'SVM (clinical)',
                        'GCN + Hodge + EEG (Ours)'],
        'Accuracy'   : [0.905, 0.905, 0.762, 0.952, 0.952],
        'F1'         : [0.800, 0.750, 0.444, 0.889, 0.889],
        'AUC'        : [0.975, 0.800, 0.838, 1.000, 0.988],
        'Sensitivity': [0.800, 0.600, 0.400, 0.800, 0.800],
        'Specificity': [0.938, 1.000, 0.875, 1.000, 1.000],
    }

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, 'table4_performance.csv'), index=False)

    print("\n── Table IV: Performance Comparison ─────────────────────────")
    print(df.to_string(index=False))
    return df


# ── Table V: Ablation study ───────────────────────────────────────────────────

def table5(output_dir):
    """Ablation study — contribution of each component."""

    data = {
        'Model'           : [
            'GCN (clinical only)',
            'GCN + EEG (5 delta)',
            'GCN + Hodge (soremp_edge)',
            'GCN + EEG + Hodge (Ours)',
        ],
        'Clinical (8)'    : ['✓', '✓', '✓', '✓'],
        'EEG (5 delta)'   : ['✗', '✓', '✗', '✓'],
        'Hodge (soremp)'  : ['✗', '✗', '✓', '✓'],
        'Accuracy'        : [0.952, 0.952, 0.857, 0.952],
        'F1'              : [0.909, 0.889, 0.727, 0.889],
        'AUC'             : [1.000, 0.988, 0.875, 0.988],
        'Sensitivity'     : [1.000, 0.800, 0.800, 0.800],
    }

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, 'table5_ablation.csv'), index=False)

    print("\n── Table V: Ablation Study ───────────────────────────────────")
    print(df.to_string(index=False))
    return df


# ── Table VI: Feature importance ─────────────────────────────────────────────

def table6(features_df, eeg_df, output_dir):
    """Feature importance — Cohen d for each feature."""

    combined = features_df.merge(eeg_df, on=['subject_id','label'], how='left')
    narco    = combined[combined['label'] == 1]
    normal   = combined[combined['label'] == 0]

    feature_cols = [
        'rem_latency', 'soremp_count', 'sleep_onset_latency',
        'waso', 'rem_pct', 'n1_pct', 'transition_rate',
        'transition_entropy',
        'eeg_delta_mean', 'eeg_delta_N3_mean', 'eeg_delta_N2_mean',
        'eeg_delta_std', 'eeg_delta_W_mean', 'eeg_theta_REM_mean',
    ]

    rows = []
    for col in feature_cols:
        if col not in combined.columns:
            continue
        n_vals = narco[col].dropna().values
        p_vals = normal[col].dropna().values
        if len(n_vals) == 0 or len(p_vals) == 0:
            continue

        # Cohen d
        pooled_std = np.sqrt((n_vals.std()**2 + p_vals.std()**2) / 2)
        d = (n_vals.mean() - p_vals.mean()) / (pooled_std + 1e-9)

        # Mann-Whitney p-value
        _, p = stats.mannwhitneyu(n_vals, p_vals, alternative='two-sided')

        rows.append({
            'Feature'        : col,
            'Narco Mean'     : round(n_vals.mean(), 3),
            'Normal Mean'    : round(p_vals.mean(), 3),
            'Cohen d'        : round(abs(d), 3),
            'p-value'        : round(p, 4),
            'Significance'   : '***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns',
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values('Cohen d', ascending=False)
    df.to_csv(os.path.join(output_dir, 'table6_feature_importance.csv'), index=False)

    print("\n── Table VI: Feature Importance (Cohen d) ───────────────────")
    print(df.to_string(index=False))
    return df


# ── Table VII: EEG band power per stage ──────────────────────────────────────

def table7(eeg_df, output_dir):
    """EEG band power per sleep stage — narcolepsy vs normal."""

    narco  = eeg_df[eeg_df['label'] == 1]
    normal = eeg_df[eeg_df['label'] == 0]

    stages = ['W', 'N1', 'N2', 'N3', 'REM']
    bands  = ['theta', 'delta']

    rows = []
    for stage in stages:
        for band in bands:
            col = f'eeg_{band}_{stage}_mean'
            if col not in eeg_df.columns:
                continue
            n_mean = narco[col].mean()
            p_mean = normal[col].mean()
            _, pval = stats.mannwhitneyu(
                narco[col].dropna(), normal[col].dropna(),
                alternative='two-sided')
            rows.append({
                'Stage'      : stage,
                'Band'       : band.capitalize(),
                'Narco Mean' : round(n_mean, 3),
                'Normal Mean': round(p_mean, 3),
                'Ratio'      : round(max(n_mean,p_mean)/max(min(n_mean,p_mean),0.001), 2),
                'p-value'    : round(pval, 4),
                'Sig'        : '***' if pval<0.001 else '**' if pval<0.01 else '*' if pval<0.05 else 'ns',
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'table7_eeg_bands.csv'), index=False)

    print("\n── Table VII: EEG Band Power per Stage ──────────────────────")
    print(df.to_string(index=False))
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', default='subjects.csv')
    parser.add_argument('--features', default='features.csv')
    parser.add_argument('--eeg',      default='eeg_features.csv')
    parser.add_argument('--output',   default='tables')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    subjects_df = pd.read_csv(args.subjects)
    features_df = pd.read_csv(args.features)
    eeg_df      = pd.read_csv(args.eeg)

    print(f"Generating 7 tables for BIBM paper...")

    table1(subjects_df, args.output)
    table2(subjects_df, args.output)
    table3(subjects_df, args.output)
    table4(args.output)
    table5(args.output)
    table6(features_df, eeg_df, args.output)
    table7(eeg_df, args.output)

    print(f"\nAll tables saved to {args.output}/")


if __name__ == '__main__':
    main()
