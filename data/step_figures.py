"""
step_figures.py
---------------
Produce analysis figures for the BIBM paper.

Figure 1 — Raw PSG signal plot (EEG, EOG, EMG) for one narcolepsy subject
Figure 2 — Significance test boxplots per feature (narco vs normal)
Figure 3 — Hypnogram comparison: one narcolepsy vs one normal subject

Input:
    --data_dir   : folder containing EDF and txt files (default: ~/cap_data)
    --features   : features.csv from step2
    --subjects   : subjects.csv
    --output_dir : folder to save figures (default: ./)

Usage:
    python step_figures.py --data_dir ~/cap_data
                            --features features.csv
                            --subjects subjects.csv
                            --output_dir figures/
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import mne
mne.set_log_level('WARNING')


# ── Stage setup ───────────────────────────────────────────────────────────────
STAGE2NUM = {'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'REM': 4}
NUM2STAGE = {0: 'W', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
STAGE_COLORS = {
    'W':   '#E74C3C',
    'N1':  '#F39C12',
    'N2':  '#3498DB',
    'N3':  '#2ECC71',
    'REM': '#9B59B6'
}


# ── Figure 1: Raw PSG signals ─────────────────────────────────────────────────

def plot_figure1(data_dir, output_path):
    """
    Plot raw EEG, EOG, EMG signals for one narcolepsy subject.
    Shows 120 seconds (4 epochs) spanning N2→N1→REM transition.
    Similar to Wang 2023 Figure 1.
    """
    edf_path = os.path.join(data_dir, 'narco1.edf')
    if not os.path.exists(edf_path):
        print(f"  [!] EDF not found: {edf_path}. Skipping Figure 1.")
        return

    print("  Reading narco1.edf...")
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    sfreq  = raw.info['sfreq']
    ch_names = raw.ch_names
    print(f"  Channels: {ch_names}")

    # Pick one EEG, one EOG, one EMG channel
    eeg_ch  = next((c for c in ch_names if 'C4' in c or 'F4' in c or 'EEG' in c.upper()), ch_names[0])
    eog_ch  = next((c for c in ch_names if 'EOG' in c.upper() or 'LOC' in c or 'ROC' in c), None)
    emg_ch  = next((c for c in ch_names if 'EMG' in c.upper() or 'Chin' in c), None)

    picks = [eeg_ch]
    labels = ['EEG']
    if eog_ch:
        picks.append(eog_ch)
        labels.append('EOG')
    if emg_ch:
        picks.append(emg_ch)
        labels.append('EMG')

    # Extract 120 seconds starting from epoch 17 (N2→REM transition in narco1)
    start_sec = 17 * 30
    end_sec   = start_sec + 120
    start_samp = int(start_sec * sfreq)
    end_samp   = int(end_sec   * sfreq)

    data, times = raw[picks, start_samp:end_samp]
    times = times - times[0]

    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 2.5 * len(picks)), sharex=True)
    if len(picks) == 1:
        axes = [axes]

    colors = ['#2C3E50', '#16A085', '#C0392B']
    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        signal = data[i] * 1e6 if 'EEG' in label or 'EOG' in label else data[i] * 1e6
        ax.plot(times, signal, color=color, linewidth=0.6, alpha=0.9)
        ax.set_ylabel(f'{label}\n(μV)', fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(np.percentile(signal, 1), np.percentile(signal, 99))

        # Add epoch boundaries
        for e in range(5):
            ax.axvline(x=e*30, color='gray', linestyle='--', alpha=0.4, linewidth=0.8)

    # Add stage labels at top
    stages = ['N2', 'N1', 'N1', 'REM']  # approximate for narco1 epochs 17-20
    for e, stage in enumerate(stages):
        axes[0].text(e*30 + 15, axes[0].get_ylim()[1]*0.85, stage,
                    ha='center', fontsize=9, color=STAGE_COLORS.get(stage, 'black'),
                    fontweight='bold')

    axes[-1].set_xlabel('Time (seconds)', fontsize=11)
    axes[-1].set_xticks([0, 30, 60, 90, 120])

    fig.suptitle('Figure 1: Raw PSG Signals — Narcolepsy Subject (narco1)',
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 1 → {output_path}")


# ── Figure 2: Significance boxplots ──────────────────────────────────────────

def plot_figure2(feat_df, output_path):
    """
    Boxplots with Mann-Whitney U significance test for each feature.
    Similar to Wang 2023 Figure 2.
    """
    features = [
        ('rem_latency',        'REM Latency\n(epochs)'),
        ('soremp_count',       'SOREMP\nCount'),
        ('waso',               'WASO\n(epochs)'),
        ('rem_pct',            'REM %'),
        ('n1_pct',             'N1 %'),
        ('transition_entropy', 'Transition\nEntropy'),
    ]

    narco  = feat_df[feat_df['label'] == 1]
    normal = feat_df[feat_df['label'] == 0]

    fig, axes = plt.subplots(1, len(features), figsize=(14, 4))

    for ax, (col, label) in zip(axes, features):
        data_n = normal[col].values
        data_p = narco[col].values

        bp = ax.boxplot(
            [data_n, data_p],
            patch_artist=True,
            widths=0.5,
            medianprops=dict(color='black', linewidth=2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
            flierprops=dict(marker='o', markersize=4, alpha=0.5)
        )

        bp['boxes'][0].set_facecolor('#3498DB')
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor('#E74C3C')
        bp['boxes'][1].set_alpha(0.7)

        # Mann-Whitney U test
        stat, p = stats.mannwhitneyu(data_n, data_p, alternative='two-sided')

        # Significance label
        if p < 0.001:
            sig = '***'
        elif p < 0.01:
            sig = '**'
        elif p < 0.05:
            sig = '*'
        else:
            sig = 'ns'

        # Draw significance bar
        y_max = max(np.percentile(data_n, 95), np.percentile(data_p, 95)) * 1.1
        ax.plot([1, 1, 2, 2], [y_max, y_max*1.05, y_max*1.05, y_max],
                color='black', linewidth=1)
        ax.text(1.5, y_max*1.07, f'p={p:.3f}\n{sig}',
                ha='center', va='bottom', fontsize=8)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Normal', 'Narco'], fontsize=9)
        ax.set_title(label, fontsize=9, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Legend
    normal_patch = mpatches.Patch(color='#3498DB', alpha=0.7, label='Normal (n=16)')
    narco_patch  = mpatches.Patch(color='#E74C3C', alpha=0.7, label='Narcolepsy (n=5)')
    fig.legend(handles=[normal_patch, narco_patch],
               loc='upper center', ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 1.02))

    fig.suptitle('Figure 2: Feature Distribution — Narcolepsy vs Normal',
                 fontsize=12, fontweight='bold', y=1.08)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 2 → {output_path}")


# ── Figure 3: Hypnogram comparison ───────────────────────────────────────────

def plot_figure3(subjects_df, output_path):
    """
    Hypnogram for one narcolepsy vs one normal subject.
    Similar to Wang 2023 Figure 3.
    """
    narco_row  = subjects_df[subjects_df['subject_id'] == 'narco1'].iloc[0]
    normal_row = subjects_df[subjects_df['subject_id'] == 'n1'].iloc[0]

    def parse_seq(row):
        seq = row['stage_sequence'].split(',')
        return [s.strip() for s in seq]

    narco_seq  = parse_seq(narco_row)
    normal_seq = parse_seq(normal_row)

    # Map stages to y-axis values (inverted: REM at top, W at bottom)
    STAGE_Y = {'W': 0, 'REM': 1, 'N1': 2, 'N2': 3, 'N3': 4}
    YTICKS  = [0, 1, 2, 3, 4]
    YLABELS = ['W', 'REM', 'N1', 'N2', 'N3']

    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=False)

    for ax, seq, title, color in zip(
        axes,
        [narco_seq, normal_seq],
        ['(a) Narcolepsy Patient (narco1)', '(b) Normal Subject (n1)'],
        ['#E74C3C', '#3498DB']
    ):
        x = np.arange(len(seq))
        y = [STAGE_Y.get(s, 0) for s in seq]

        ax.step(x, y, where='post', color=color, linewidth=1.2, alpha=0.9)
        ax.fill_between(x, y, step='post', alpha=0.15, color=color)

        ax.set_yticks(YTICKS)
        ax.set_yticklabels(YLABELS, fontsize=10)
        ax.set_ylabel('Sleep Stage', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', loc='left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Add hour markers (120 epochs = 1 hour)
        max_epochs = len(seq)
        hour_ticks = list(range(0, max_epochs, 120))
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f'{i}h' for i in range(len(hour_ticks))], fontsize=9)
        ax.set_xlabel('Time (hours)', fontsize=10)
        ax.set_xlim(0, max_epochs)

    fig.suptitle('Figure 3: Hypnogram Comparison — Narcolepsy vs Normal',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 3 → {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   default=os.path.expanduser('~/cap_data'),
                        help='Directory with EDF files')
    parser.add_argument('--features',   default='features.csv')
    parser.add_argument('--subjects',   default='subjects.csv')
    parser.add_argument('--output_dir', default='figures')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    feat_df    = pd.read_csv(args.features)
    subjects_df = pd.read_csv(args.subjects)

    print("\n── Generating Figure 1: Raw PSG Signals ─────────────")
    plot_figure1(
        args.data_dir,
        os.path.join(args.output_dir, 'figure1_psg_signals.png')
    )

    print("\n── Generating Figure 2: Significance Boxplots ───────")
    plot_figure2(
        feat_df,
        os.path.join(args.output_dir, 'figure2_significance.png')
    )

    print("\n── Generating Figure 3: Hypnograms ──────────────────")
    plot_figure3(
        subjects_df,
        os.path.join(args.output_dir, 'figure3_hypnogram.png')
    )

    print(f"\nAll figures saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
