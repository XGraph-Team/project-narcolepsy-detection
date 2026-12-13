"""
fix_figure1.py
--------------
Fixed Figure 1: Raw PSG signals with correct stage labels.

narco1: starts at epoch 15 → shows N2, N2, REM (direct jump to REM)
n1:     starts at epoch 16 → shows N2, N2, N3 (orderly deepening)

This clearly shows the narcolepsy signature vs normal deep sleep progression.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
mne.set_log_level('WARNING')

STAGE_COLORS = {
    'W':   '#E74C3C',
    'N1':  '#F39C12',
    'N2':  '#3498DB',
    'N3':  '#2ECC71',
    'REM': '#9B59B6'
}

# Correct stage sequences for each subject at chosen window
NARCO1_STAGES = ['N2', 'N2', 'REM']   # epoch 15,16,17 — N2→REM direct jump
N1_STAGES     = ['N2', 'N2', 'N3']    # epoch 16,17,18 — N2→N3 orderly deepening

def plot_figure1(data_dir, output_path):
    subjects = [
        ('narco1', 'Narcolepsy (narco1) — N2 → REM Direct Jump (SOREMP)',
         '#C0392B', 15, NARCO1_STAGES),
        ('n1',     'Normal (n1) — Orderly N2 → N3 Deepening',
         '#2980B9', 16, N1_STAGES),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 7))
    fig.patch.set_facecolor('white')

    for col, (sid, title, color, start_epoch, stages) in enumerate(subjects):
        edf_path = os.path.join(data_dir, f'{sid}.edf')
        if not os.path.exists(edf_path):
            print(f"  [!] EDF not found: {edf_path}")
            continue

        raw   = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        sfreq = raw.info['sfreq']
        chs   = raw.ch_names

        eeg_ch = next((c for c in chs if any(x in c for x in ['C4','F4','C3','F3','EEG'])), chs[0])
        eog_ch = next((c for c in chs if any(x in c for x in ['EOG','LOC','ROC','E1','E2'])), None)
        emg_ch = next((c for c in chs if any(x in c for x in ['EMG','Chin','chin','CHIN'])), None)

        picks  = [p for p in [eeg_ch, eog_ch, emg_ch] if p is not None]
        labels = ['EEG', 'EOG', 'EMG'][:len(picks)]

        start_samp = int(start_epoch * 30 * sfreq)
        end_samp   = int((start_epoch * 30 + 90) * sfreq)
        data, times = raw[picks, start_samp:end_samp]
        times = times - times[0]

        signal_colors = [color, '#16A085', '#E67E22']

        for row, (signal, label, sc) in enumerate(zip(data, labels, signal_colors)):
            ax = axes[row, col]
            sig_uv = signal * 1e6

            # Downsample EMG for clean display
            if label == 'EMG':
                ds    = max(1, int(sfreq // 150))
                t_ds  = times[::ds]
                s_ds  = sig_uv[::ds]
            else:
                t_ds, s_ds = times, sig_uv

            ax.plot(t_ds, s_ds, color=sc, linewidth=0.7, alpha=0.9)
            ax.set_ylabel(f'{label}\n(μV)', fontsize=9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_facecolor('#FAFAFA')

            p2  = np.percentile(sig_uv, 2)
            p98 = np.percentile(sig_uv, 98)
            margin = (p98 - p2) * 0.15
            ax.set_ylim(p2 - margin, p98 + margin)

            # Epoch boundaries
            for e in range(3):
                ax.axvline(x=e*30, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)

            # Stage labels at top of EEG row only
            if row == 0:
                ax.set_title(title, fontsize=10, fontweight='bold',
                           color=color, pad=18)
                for e, stage in enumerate(stages):
                    c = STAGE_COLORS.get(stage, 'black')
                    ax.text(e*30 + 15, p98 + margin * 0.7, stage,
                           ha='center', fontsize=11,
                           color=c, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.2',
                                   facecolor=c, alpha=0.15,
                                   edgecolor=c, linewidth=0.8))

            if row == 2:
                ax.set_xlabel('Time (seconds)', fontsize=9)
                ax.set_xticks([0, 30, 60, 90])

    fig.suptitle('Figure 1: Raw PSG Signals — Narcolepsy vs Normal',
                fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(h_pad=0.5, w_pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Figure 1 → {output_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=os.path.expanduser('~/cap_data'))
    parser.add_argument('--output',   default='figures/figure1_psg_signals.png')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plot_figure1(args.data_dir, args.output)
