"""
step2b_eeg_features.py
----------------------
Extract EEG spectral features from raw EDF files per subject.

For each subject:
    - Read EDF file
    - Segment into 30-second epochs (matching annotation)
    - For each epoch compute power in 5 frequency bands:
        delta: 0.5-4 Hz
        theta: 4-8 Hz
        alpha: 8-13 Hz
        sigma: 13-16 Hz (sleep spindles — narcolepsy specific)
        beta:  16-30 Hz
    - Aggregate per subject: mean + std of each band = 10 EEG features
    - Also extract EOG activity and EMG tone = 4 more features
    - Total: 14 signal-based features per subject

Output: eeg_features.csv

Usage:
    python step2b_eeg_features.py --data_dir ~/cap_data
                                   --subjects subjects.csv
                                   --output eeg_features.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import mne
mne.set_log_level('WARNING')
from scipy.signal import welch

EPOCH_SEC  = 30
BANDS = {
    'delta': (0.5, 4),
    'theta': (4,   8),
    'alpha': (8,  13),
    'sigma': (13, 16),
    'beta':  (16, 30),
}


# ── Spectral power ────────────────────────────────────────────────────────────

def band_power(signal, sfreq, fmin, fmax):
    """Compute average power in a frequency band using Welch's method."""
    nperseg = min(int(sfreq * 4), len(signal))
    freqs, psd = welch(signal, sfreq, nperseg=nperseg)
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    if idx.sum() == 0:
        return 0.0
    return float(np.mean(psd[idx]))


def extract_epoch_features(epoch_data, sfreq, ch_names):
    """
    Extract features from one 30-second epoch.
    Returns dict of band powers for EEG, EOG activity, EMG tone.
    """
    features = {}

    # Find channel indices
    eeg_ch  = next((i for i,c in enumerate(ch_names)
                   if any(x in c for x in ['C4','F4','C3','F3','EEG'])), 0)
    eog_ch  = next((i for i,c in enumerate(ch_names)
                   if any(x in c for x in ['EOG','LOC','ROC','E1','E2'])), None)
    emg_ch  = next((i for i,c in enumerate(ch_names)
                   if any(x in c for x in ['EMG','Chin','chin','CHIN'])), None)

    # EEG band powers
    eeg_sig = epoch_data[eeg_ch]
    for band, (fmin, fmax) in BANDS.items():
        features[f'eeg_{band}'] = band_power(eeg_sig, sfreq, fmin, fmax)

    # EOG activity (RMS)
    if eog_ch is not None:
        features['eog_activity'] = float(np.sqrt(np.mean(epoch_data[eog_ch]**2)))
    else:
        features['eog_activity'] = 0.0

    # EMG tone (RMS of high-frequency content 30-100Hz)
    if emg_ch is not None:
        features['emg_tone'] = band_power(epoch_data[emg_ch], sfreq, 30, 100)
    else:
        features['emg_tone'] = 0.0

    return features


# ── Process one subject ───────────────────────────────────────────────────────

def process_subject(sid, data_dir, stage_seq):
    """Extract EEG features for one subject."""
    edf_path = os.path.join(data_dir, f'{sid}.edf')
    if not os.path.exists(edf_path):
        print(f"  [!] EDF not found: {edf_path}")
        return None

    raw    = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    sfreq  = raw.info['sfreq']
    data   = raw.get_data()
    chs    = raw.ch_names

    epoch_samples = int(EPOCH_SEC * sfreq)
    n_epochs      = min(len(stage_seq), data.shape[1] // epoch_samples)

    epoch_feats = []
    for i in range(n_epochs):
        start = i * epoch_samples
        end   = start + epoch_samples
        if end > data.shape[1]:
            break
        epoch_data = data[:, start:end]
        feats = extract_epoch_features(epoch_data, sfreq, chs)
        feats['stage'] = stage_seq[i] if i < len(stage_seq) else 'W'
        epoch_feats.append(feats)

    if not epoch_feats:
        return None

    df = pd.DataFrame(epoch_feats)

    # Aggregate: mean + std per band across all epochs
    feature_cols = [c for c in df.columns if c != 'stage']
    result = {}
    for col in feature_cols:
        result[f'{col}_mean'] = df[col].mean()
        result[f'{col}_std']  = df[col].std()

    # Per-stage aggregation for key bands
    for stage in ['W', 'N1', 'N2', 'N3', 'REM']:
        stage_df = df[df['stage'] == stage]
        if len(stage_df) > 0:
            result[f'eeg_theta_{stage}_mean'] = stage_df['eeg_theta'].mean()
            result[f'eeg_delta_{stage}_mean'] = stage_df['eeg_delta'].mean()
        else:
            result[f'eeg_theta_{stage}_mean'] = 0.0
            result[f'eeg_delta_{stage}_mean'] = 0.0

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=os.path.expanduser('~/cap_data'))
    parser.add_argument('--subjects', default='subjects.csv')
    parser.add_argument('--output',   default='eeg_features.csv')
    args = parser.parse_args()

    subjects_df = pd.read_csv(args.subjects)
    print(f"Processing {len(subjects_df)} subjects...\n")

    records = []
    for _, row in subjects_df.iterrows():
        sid      = row['subject_id']
        label    = row['label']
        seq      = [s.strip() for s in row['stage_sequence'].split(',')]

        print(f"  Processing {sid}...")
        feats = process_subject(sid, args.data_dir, seq)

        if feats is None:
            print(f"  [!] Skipping {sid}")
            continue

        feats['subject_id'] = sid
        feats['label']      = label
        records.append(feats)

    out_df = pd.DataFrame(records)

    # Move subject_id and label to front
    cols = ['subject_id', 'label'] + [c for c in out_df.columns
                                       if c not in ['subject_id','label']]
    out_df = out_df[cols]
    out_df.to_csv(args.output, index=False)

    print(f"\nExtracted {len(out_df.columns)-2} features for {len(out_df)} subjects")
    print(f"Saved to {args.output}")

    # Quick group comparison
    narco  = out_df[out_df['label']==1]
    normal = out_df[out_df['label']==0]
    print("\n── Key EEG features by group ────────────────────────")
    key_cols = ['eeg_theta_mean', 'eeg_delta_mean', 'eeg_sigma_mean',
                'eeg_theta_REM_mean', 'eeg_theta_W_mean']
    available = [c for c in key_cols if c in out_df.columns]
    for col in available:
        print(f"  {col:30s}: narco={narco[col].mean():.4f}, "
              f"normal={normal[col].mean():.4f}")


if __name__ == '__main__':
    main()
