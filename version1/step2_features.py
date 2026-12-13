"""
step2_features.py
-----------------
Extract clinical features from subjects.csv for narcolepsy detection.

Input : subjects.csv  (subject_id, label, total_epochs, stage_sequence)
Output: features.csv  (subject_id, label, + 8 clinical features)

Features extracted:
    1. rem_latency        - epochs from sleep onset to first REM (x30s = minutes)
    2. soremp_count       - # times REM appears within 15 min (30 epochs) of sleep onset
    3. sleep_onset_latency- epochs from start to first non-Wake epoch
    4. waso               - Wake epochs after sleep onset
    5. rem_pct            - % of total epochs in REM
    6. n1_pct             - % of total epochs in N1
    7. transition_rate    - total stage transitions / total epochs
    8. transition_entropy - Shannon entropy of transition probability matrix

Usage:
    python step2_features.py --input subjects.csv --output features.csv
"""

import argparse
import numpy as np
import pandas as pd
from collections import defaultdict


# ── Stage mapping ────────────────────────────────────────────────────────────
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
STAGE2IDX = {s: i for i, s in enumerate(STAGES)}

# 30 epochs = 15 minutes (each epoch = 30 seconds)
SOREMP_WINDOW = 30


# ── Feature extraction functions ─────────────────────────────────────────────

def find_sleep_onset(seq):
    """First epoch that is not Wake."""
    for i, s in enumerate(seq):
        if s != 'W':
            return i
    return len(seq)  # never slept


def rem_latency(seq):
    """
    Epochs from sleep onset to first REM.
    Clinical threshold: <2 epochs (~1 min) = SOREMP.
    Normal = ~170 epochs (~85 min).
    """
    onset = find_sleep_onset(seq)
    if onset == len(seq):
        return len(seq)  # never slept, return max
    for i in range(onset, len(seq)):
        if seq[i] == 'REM':
            return i - onset
    return len(seq)  # no REM at all


def soremp_count(seq):
    """
    Count Sleep-Onset REM Periods (SOREMPs).
    A SOREMP = REM within 30 epochs (15 min) of sleep onset.
    We detect each distinct REM bout that starts within window of any wake->sleep transition.
    """
    count = 0
    in_wake = True
    window_start = None

    i = 0
    while i < len(seq):
        if in_wake and seq[i] != 'W':
            # sleep onset detected
            in_wake = False
            window_start = i
        if not in_wake and window_start is not None:
            # check if REM occurs within SOREMP_WINDOW epochs of this onset
            window_end = min(window_start + SOREMP_WINDOW, len(seq))
            # scan for REM in window
            rem_in_window = any(seq[j] == 'REM' for j in range(window_start, window_end))
            if rem_in_window:
                count += 1
            # reset: look for next wake->sleep transition
            in_wake = True
            window_start = None
            # advance past this sleep bout
            while i < len(seq) and seq[i] != 'W':
                i += 1
            continue
        i += 1
    return count


def sleep_onset_latency(seq):
    """Epochs from recording start to first non-Wake epoch."""
    return find_sleep_onset(seq)


def waso(seq):
    """Wake After Sleep Onset — Wake epochs after first sleep onset."""
    onset = find_sleep_onset(seq)
    if onset == len(seq):
        return 0
    return sum(1 for s in seq[onset:] if s == 'W')


def stage_percentage(seq, stage):
    """Percentage of total epochs in given stage."""
    if len(seq) == 0:
        return 0.0
    return 100.0 * sum(1 for s in seq if s == stage) / len(seq)


def transition_rate(seq):
    """Total stage changes divided by total epochs."""
    if len(seq) < 2:
        return 0.0
    changes = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i-1])
    return changes / len(seq)


def transition_entropy(seq):
    """
    Shannon entropy of the stage transition probability matrix.
    High entropy = chaotic, fragmented sleep (narcolepsy signature).
    Low entropy  = ordered, predictable sleep (normal).
    """
    if len(seq) < 2:
        return 0.0

    # Build 5x5 transition count matrix
    counts = defaultdict(int)
    for i in range(1, len(seq)):
        if seq[i-1] in STAGE2IDX and seq[i] in STAGE2IDX:
            counts[(seq[i-1], seq[i])] += 1

    # Convert to probabilities row-wise
    row_totals = defaultdict(int)
    for (s1, s2), c in counts.items():
        row_totals[s1] += c

    entropy = 0.0
    for (s1, s2), c in counts.items():
        if row_totals[s1] > 0:
            p = c / row_totals[s1]
            if p > 0:
                entropy -= p * np.log2(p)

    return entropy


# ── Main ─────────────────────────────────────────────────────────────────────

def extract_features(row):
    """Extract all features for one subject."""
    seq = row['stage_sequence'].split(',')
    seq = [s.strip() for s in seq]

    return {
        'subject_id'          : row['subject_id'],
        'label'               : row['label'],
        'total_epochs'        : row['total_epochs'],
        'rem_latency'         : rem_latency(seq),
        'soremp_count'        : soremp_count(seq),
        'sleep_onset_latency' : sleep_onset_latency(seq),
        'waso'                : waso(seq),
        'rem_pct'             : stage_percentage(seq, 'REM'),
        'n1_pct'              : stage_percentage(seq, 'N1'),
        'transition_rate'     : transition_rate(seq),
        'transition_entropy'  : transition_entropy(seq),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  default='subjects.csv', help='Input CSV')
    parser.add_argument('--output', default='features.csv', help='Output CSV')
    args = parser.parse_args()

    # Load
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} subjects from {args.input}")
    print(f"  Narcolepsy : {df['label'].sum()}")
    print(f"  Normal     : {(df['label'] == 0).sum()}")

    # Extract features
    records = []
    for _, row in df.iterrows():
        feat = extract_features(row)
        records.append(feat)
        print(f"  {feat['subject_id']:10s}  label={feat['label']}  "
              f"rem_lat={feat['rem_latency']:4d}  "
              f"soremp={feat['soremp_count']}  "
              f"entropy={feat['transition_entropy']:.3f}")

    # Save
    out = pd.DataFrame(records)
    out.to_csv(args.output, index=False)
    print(f"\nSaved features to {args.output}")

    # Quick summary
    print("\n── Feature means by group ──────────────────────────────")
    feature_cols = ['rem_latency', 'soremp_count', 'sleep_onset_latency',
                    'waso', 'rem_pct', 'n1_pct', 'transition_rate', 'transition_entropy']
    print(out.groupby('label')[feature_cols].mean().round(2).to_string())


if __name__ == '__main__':
    main()
