"""
fix_spectrogram.py
------------------
Fixed spectrogram: first 3 hours only.
Shows early theta burst in narcolepsy clearly.

Usage:
    python fix_spectrogram.py --data_dir ~/cap_data --output figures/eeg_spectrogram_3h.png
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
mne.set_log_level('WARNING')
from scipy.signal import spectrogram

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=os.path.expanduser('~/cap_data'))
    parser.add_argument('--output',   default='figures/eeg_spectrogram_3h.png')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    fig.patch.set_facecolor('white')

    subjects = [
        ('narco1', 'Narcolepsy (narco1) — Early Theta Burst at ~8 min (SOREMP)', '#C0392B'),
        ('n1',     'Normal (n1) — No Early Theta, Organized Delta Progression',   '#2980B9'),
    ]

    for ax, (sid, title, color) in zip(axes, subjects):
        edf_path = os.path.join(args.data_dir, f'{sid}.edf')
        raw   = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        sfreq = raw.info['sfreq']
        chs   = raw.ch_names

        eeg_ch = next((i for i,c in enumerate(chs)
                      if any(x in c.upper().replace('-','')
                             for x in ['C4A1','F4A1','C4'])), 0)

        # First 3 hours only
        three_hours = int(3 * 3600 * sfreq)
        signal = raw.get_data()[eeg_ch, :three_hours]

        if np.max(np.abs(signal)) < 0.01:
            signal = signal * 1e6

        # Downsample to 100Hz
        ds = int(sfreq // 100)
        signal_ds = signal[::ds]
        sfreq_ds  = sfreq / ds

        nperseg  = int(sfreq_ds * 30)
        noverlap = int(nperseg * 0.75)  # 75% overlap for smoother plot

        f, t, Sxx = spectrogram(signal_ds, sfreq_ds,
                                nperseg=nperseg, noverlap=noverlap)

        freq_mask = f <= 30
        f   = f[freq_mask]
        Sxx = Sxx[freq_mask, :]

        Sxx_log = 10 * np.log10(Sxx + 1e-10)
        t_hours = t / 3600

        im = ax.pcolormesh(t_hours, f, Sxx_log,
                          shading='gouraud',
                          cmap='inferno',
                          vmin=np.percentile(Sxx_log, 10),
                          vmax=np.percentile(Sxx_log, 95))

        # Frequency band boundaries
        for freq, label, lcolor, ls in [
            (4,  'δ/θ (4Hz)', 'white',   '--'),
            (8,  'θ/α (8Hz)', '#88CCFF', '--'),
            (13, 'α/σ (13Hz)','#AAFFAA', '--'),
        ]:
            ax.axhline(y=freq, color=lcolor, linestyle=ls,
                      alpha=0.6, linewidth=1.0)
            ax.text(2.95, freq+0.4, label,
                   color=lcolor, fontsize=8, ha='right', alpha=0.9)

        # Annotate SOREMP for narcolepsy
        if sid == 'narco1':
            # First REM at epoch 17 = 17*30s = 510s = 0.1417 hours
            rem_time = 17 * 30 / 3600
            ax.axvline(x=rem_time, color='yellow', linestyle='-',
                      alpha=0.9, linewidth=2)
            ax.annotate('First REM\n(SOREMP)\n8.5 min',
                       xy=(rem_time, 6),
                       xytext=(rem_time+0.15, 12),
                       color='yellow', fontsize=9, fontweight='bold',
                       arrowprops=dict(arrowstyle='->', color='yellow', lw=1.5))

        # Annotate normal first REM
        if sid == 'n1':
            rem_time = 172 * 30 / 3600  # epoch 172
            if rem_time <= 3.0:
                ax.axvline(x=rem_time, color='cyan', linestyle='-',
                          alpha=0.9, linewidth=2)
                ax.annotate('First REM\n86 min',
                           xy=(rem_time, 6),
                           xytext=(rem_time+0.15, 12),
                           color='cyan', fontsize=9, fontweight='bold',
                           arrowprops=dict(arrowstyle='->', color='cyan', lw=1.5))

        plt.colorbar(im, ax=ax, label='Power (dB)', fraction=0.02, pad=0.01)
        ax.set_ylabel('Frequency (Hz)', fontsize=10)
        ax.set_xlabel('Time (hours) — First 3 hours', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold', color=color, loc='left')
        ax.set_ylim(0, 30)
        ax.set_xlim(0, 3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Figure 5: Time-Frequency Spectrogram (First 3 Hours)\n'
                'Yellow line = first REM onset. Narcolepsy enters REM within 8.5 min vs 86 min for normal.',
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved → {args.output}")

if __name__ == '__main__':
    main()
