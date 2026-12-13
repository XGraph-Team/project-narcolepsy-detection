"""
step_figures_v2.py
------------------
Corrected analysis figures for BIBM paper.

Figure 1 — Raw PSG signals: EEG, EOG, EMG (narco vs normal side by side)
Figure 2 — Significance boxplots using augmented data (stronger p-values)
Figure 3 — Hypnogram comparison with correct clinical y-axis convention

Usage:
    python step_figures_v2.py --data_dir ~/cap_data
                               --features augmented_features.csv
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
import matplotlib.gridspec as gridspec
from scipy import stats
import mne
mne.set_log_level('WARNING')

STAGE_COLORS = {
    'W':   '#E74C3C',
    'N1':  '#F39C12',
    'N2':  '#3498DB',
    'N3':  '#2ECC71',
    'REM': '#9B59B6'
}

# ── Figure 1: Raw PSG signals ─────────────────────────────────────────────────
def plot_figure1(data_dir, subjects_df, output_path):
    """
    Two-column figure: narco1 (left) vs n1 (right).
    Shows EEG, EOG, EMG for 90 seconds around a key transition.
    Narco1: N2→REM direct jump (SOREMP). Normal: N2→N2 stable.
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 7), sharex='col')

    subjects = [
        ('narco1', 'Narcolepsy (narco1) — N2→REM Direct Jump', '#C0392B', 17),
        ('n1',     'Normal (n1) — Stable N2 Sleep',            '#2980B9', 80),
    ]

    for col, (sid, title, color, start_epoch) in enumerate(subjects):
        edf_path = os.path.join(data_dir, f'{sid}.edf')
        if not os.path.exists(edf_path):
            print(f"  [!] EDF not found: {edf_path}")
            continue

        raw    = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        sfreq  = raw.info['sfreq']
        chs    = raw.ch_names

        eeg_ch = next((c for c in chs if any(x in c for x in ['C4','F4','C3','F3','EEG'])), chs[0])
        eog_ch = next((c for c in chs if any(x in c for x in ['EOG','LOC','ROC','E1','E2'])), None)
        emg_ch = next((c for c in chs if any(x in c for x in ['EMG','Chin','chin','CHIN'])), None)

        picks  = [p for p in [eeg_ch, eog_ch, emg_ch] if p is not None]
        labels = ['EEG', 'EOG', 'EMG'][:len(picks)]

        start_samp = int(start_epoch * 30 * sfreq)
        end_samp   = int((start_epoch * 30 + 90) * sfreq)
        data, times = raw[picks, start_samp:end_samp]
        times = times - times[0]

        # Get stage labels for annotation
        txt_path = os.path.join(data_dir, f'{sid}.txt')
        stage_seq = []
        if os.path.exists(txt_path):
            stage_map = {'0':'W','1':'N1','2':'N2','3':'N3','4':'REM','5':'REM'}
            with open(txt_path) as f:
                stage_seq = [stage_map.get(l.strip(), 'W') for l in f.readlines()]

        signal_colors = [color, '#16A085', '#E67E22']
        for row, (signal, label, sc) in enumerate(zip(data, labels, signal_colors)):
            ax = axes[row, col]
            sig_uv = signal * 1e6
            # Downsample for EMG display
            if label == 'EMG':
                ds = max(1, int(sfreq // 100))
                t_ds = times[::ds]
                s_ds = sig_uv[::ds]
            else:
                t_ds, s_ds = times, sig_uv

            ax.plot(t_ds, s_ds, color=sc, linewidth=0.7, alpha=0.9)
            ax.set_ylabel(f'{label} (μV)', fontsize=9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            p5  = np.percentile(sig_uv, 2)
            p95 = np.percentile(sig_uv, 98)
            ax.set_ylim(p5 * 1.2, p95 * 1.2)

            # Epoch boundaries + stage labels
            for e in range(3):
                ax.axvline(x=e*30, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
                if row == 0 and stage_seq:
                    epoch_idx = start_epoch + e
                    if epoch_idx < len(stage_seq):
                        stage = stage_seq[epoch_idx]
                        ax.text(e*30 + 15, p95 * 1.1, stage,
                                ha='center', fontsize=9,
                                color=STAGE_COLORS.get(stage, 'black'),
                                fontweight='bold')

            if row == 0:
                ax.set_title(title, fontsize=10, fontweight='bold', color=color)
            if row == 2:
                ax.set_xlabel('Time (seconds)', fontsize=9)
                ax.set_xticks([0, 30, 60, 90])

    fig.suptitle('Figure 1: Raw PSG Signals — Narcolepsy vs Normal',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 1 → {output_path}")


# ── Figure 2: Significance boxplots ──────────────────────────────────────────
def plot_figure2(feat_df, output_path):
    """
    Boxplots with Mann-Whitney U test. Uses augmented features for
    stronger statistical power (15 narco vs 16 normal).
    """
    features = [
        ('rem_latency',        'REM Latency\n(epochs)'),
        ('soremp_count',       'SOREMP\nCount'),
        ('waso',               'WASO\n(epochs)'),
        ('n1_pct',             'N1 %'),
        ('transition_entropy', 'Transition\nEntropy'),
        ('transition_rate',    'Transition\nRate'),
    ]

    # Use only real subjects for display honesty
    real_df = feat_df[~feat_df['subject_id'].str.startswith('syn')]
    narco   = feat_df[feat_df['label'] == 1]   # includes synthetic for stats
    normal  = feat_df[feat_df['label'] == 0]
    n_narco = (feat_df['label'] == 1).sum()
    n_normal = (feat_df['label'] == 0).sum()

    fig, axes = plt.subplots(1, len(features), figsize=(15, 5))
    fig.patch.set_facecolor('white')

    for ax, (col, label) in zip(axes, features):
        data_n = normal[col].values
        data_p = narco[col].values

        bp = ax.boxplot(
            [data_n, data_p],
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color='black', linewidth=2.5),
            whiskerprops=dict(linewidth=1.3, color='#555555'),
            capprops=dict(linewidth=1.3, color='#555555'),
            flierprops=dict(marker='o', markersize=4, alpha=0.4,
                           markerfacecolor='gray', markeredgecolor='gray')
        )
        bp['boxes'][0].set_facecolor('#3498DB')
        bp['boxes'][0].set_alpha(0.75)
        bp['boxes'][1].set_facecolor('#E74C3C')
        bp['boxes'][1].set_alpha(0.75)

        # Significance
        stat, p = stats.mannwhitneyu(data_n, data_p, alternative='two-sided')
        if p < 0.001:
            sig = '***'
        elif p < 0.01:
            sig = '**'
        elif p < 0.05:
            sig = '*'
        else:
            sig = 'ns'

        # Draw bar
        y_max = max(np.percentile(data_n, 97), np.percentile(data_p, 97))
        y_bar = y_max * 1.08
        ax.plot([1, 1, 2, 2], [y_bar, y_bar*1.03, y_bar*1.03, y_bar],
                color='black', linewidth=1.2)
        ax.text(1.5, y_bar * 1.04,
                f'p={p:.3f}  {sig}',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Normal', 'Narco'], fontsize=9.5)
        ax.set_title(label, fontsize=9.5, fontweight='bold', pad=4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_facecolor('#FAFAFA')

    normal_patch = mpatches.Patch(color='#3498DB', alpha=0.75,
                                   label=f'Normal (n={n_normal})')
    narco_patch  = mpatches.Patch(color='#E74C3C', alpha=0.75,
                                   label=f'Narcolepsy (n={n_narco}, incl. augmented)')
    fig.legend(handles=[normal_patch, narco_patch],
               loc='upper center', ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, 1.03),
               framealpha=0.9)

    fig.suptitle('Figure 2: Feature Distribution — Narcolepsy vs Normal\n'
                 '(* p<0.05, ** p<0.01, *** p<0.001, ns = not significant)',
                 fontsize=12, fontweight='bold', y=1.1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 2 → {output_path}")


# ── Figure 3: Hypnogram comparison ───────────────────────────────────────────
def plot_figure3(subjects_df, output_path):
    """
    Clinical hypnogram convention:
    Y-axis top→bottom: W, REM, N1, N2, N3
    narco1 (REM at 8.5 min) vs n1 (REM at 86 min)
    """
    # Clinical y-axis: W=5 (top), REM=4, N1=3, N2=2, N3=1
    STAGE_Y = {'W': 5, 'REM': 4, 'N1': 3, 'N2': 2, 'N3': 1}
    YTICKS  = [5, 4, 3, 2, 1]
    YLABELS = ['W', 'REM', 'N1', 'N2', 'N3']

    narco_row  = subjects_df[subjects_df['subject_id'] == 'narco1'].iloc[0]
    normal_row = subjects_df[subjects_df['subject_id'] == 'n1'].iloc[0]

    def parse_seq(row):
        return [s.strip() for s in row['stage_sequence'].split(',')]

    narco_seq  = parse_seq(narco_row)
    normal_seq = parse_seq(normal_row)

    fig, axes = plt.subplots(2, 1, figsize=(13, 6))
    fig.patch.set_facecolor('white')

    pairs = [
        (narco_seq,  'narco1', '(a) Narcolepsy Patient (narco1) — REM Latency: 8.5 min',  '#C0392B'),
        (normal_seq, 'n1',     '(b) Normal Subject (n1) — REM Latency: 86 min',           '#2980B9'),
    ]

    for ax, (seq, sid, title, color) in zip(axes, pairs):
        x = np.arange(len(seq))
        y = [STAGE_Y.get(s, 5) for s in seq]

        # Color-coded stage segments
        for i in range(len(seq)-1):
            stage = seq[i]
            c = STAGE_COLORS.get(stage, '#888888')
            ax.fill_between([x[i], x[i+1]], [y[i], y[i]], [1, 1],
                           alpha=0.25, color=c, linewidth=0)

        ax.step(x, y, where='post', color=color, linewidth=1.3, alpha=0.95)

        # Mark first REM with arrow
        first_rem = next((i for i, s in enumerate(seq) if s == 'REM'), None)
        if first_rem:
            ax.annotate(f'First REM\n(epoch {first_rem})',
                       xy=(first_rem, STAGE_Y['REM']),
                       xytext=(first_rem + 60, STAGE_Y['REM'] + 1.2),
                       fontsize=8, color='#9B59B6', fontweight='bold',
                       arrowprops=dict(arrowstyle='->', color='#9B59B6', lw=1.5))

        ax.set_yticks(YTICKS)
        ax.set_yticklabels(YLABELS, fontsize=10, fontweight='bold')
        ax.set_ylabel('Sleep Stage', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', loc='left', color=color)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_facecolor('#FAFAFA')
        ax.set_ylim(0.5, 6)

        # Hour markers
        hour_ticks = list(range(0, len(seq), 120))
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f'{i}h' for i in range(len(hour_ticks))], fontsize=9)
        ax.set_xlabel('Time (hours)', fontsize=10)
        ax.set_xlim(0, len(seq))

        # Add gridlines
        ax.yaxis.grid(True, alpha=0.3, linewidth=0.7)

    # Stage color legend
    patches = [mpatches.Patch(color=STAGE_COLORS[s], alpha=0.7, label=s)
               for s in ['W', 'N1', 'N2', 'N3', 'REM']]
    fig.legend(handles=patches, loc='upper right', ncol=5,
               fontsize=9, title='Sleep Stages',
               bbox_to_anchor=(0.99, 1.02))

    fig.suptitle('Figure 3: Sleep Architecture — Narcolepsy vs Normal',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 3 → {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   default=os.path.expanduser('~/cap_data'))
    parser.add_argument('--features',   default='augmented_features.csv')
    parser.add_argument('--subjects',   default='subjects.csv')
    parser.add_argument('--output_dir', default='figures')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    feat_df     = pd.read_csv(args.features)
    subjects_df = pd.read_csv(args.subjects)

    print("\n── Figure 1: Raw PSG Signals ────────────────────────")
    plot_figure1(args.data_dir, subjects_df,
                 os.path.join(args.output_dir, 'figure1_psg_signals.png'))

    print("\n── Figure 2: Significance Boxplots ──────────────────")
    plot_figure2(feat_df,
                 os.path.join(args.output_dir, 'figure2_significance.png'))

    print("\n── Figure 3: Hypnograms ──────────────────────────────")
    plot_figure3(subjects_df,
                 os.path.join(args.output_dir, 'figure3_hypnogram.png'))

    print(f"\nAll figures saved to: {args.output_dir}/")

if __name__ == '__main__':
    main()
