"""
Replot feature importance as lollipop chart — loads saved CSV, no retraining.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

OUT_DIR = os.path.expanduser("~/interpretability")

# Clean feature labels for display
LABEL_MAP = {
    'n1_pct':               'N1 Sleep %',
    'waso':                 'WASO',
    'soremp_count':         'SOREMP Count',
    'rem_pct':              'REM Sleep %',
    'eeg_delta_N2_mean':    'Delta Power (N2)',
    'rem_latency':          'REM Latency',
    'sleep_onset_latency':  'Sleep Onset Latency',
    'transition_entropy':   'Transition Entropy',
    'eeg_delta_mean':       'Delta Power (Mean)',
    'eeg_delta_N3_mean':    'Delta Power (N3)',
    'eeg_delta_W_mean':     'Delta Power (Wake)',
    'eeg_delta_std':        'Delta Power (Std)',
    'transition_rate':      'Transition Rate',
    'soremp_edge':          'SOREMP Edge (Hodge)',
}

# Features directly tied to Hodge biomarker — highlight these
HODGE_FEATURES = {'soremp_edge', 'soremp_count', 'transition_entropy', 'transition_rate'}


def plot_lollipop(df, path):
    # Sort by narco importance descending
    df = df.sort_values("narco_importance", ascending=True).reset_index(drop=True)
    df["label"] = df["feature"].map(LABEL_MAP).fillna(df["feature"])
    df["is_hodge"] = df["feature"].isin(HODGE_FEATURES)

    fig, ax = plt.subplots(figsize=(10, 8), facecolor="white")
    y = np.arange(len(df))

    for i, row in df.iterrows():
        color_narco  = "#c0392b" if not row["is_hodge"] else "#8e44ad"  # purple for Hodge features
        color_normal = "#2980b9" if not row["is_hodge"] else "#9b59b6"

        # Horizontal lines connecting dots
        ax.plot([row["normal_importance"], row["narco_importance"]],
                [i, i], color="grey", linewidth=0.8, alpha=0.5, zorder=1)

        # Dots
        ax.scatter(row["narco_importance"],  i, color=color_narco,
                   s=120, zorder=3, label="Narcolepsy" if i == 0 else "")
        ax.scatter(row["normal_importance"], i, color=color_normal,
                   s=120, zorder=3, marker="D",
                   label="Normal" if i == 0 else "", alpha=0.85)

        # Star marker for Hodge features
        if row["is_hodge"]:
            ax.text(max(row["narco_importance"], row["normal_importance"]) + 0.002,
                    i, "★", fontsize=10, color="#8e44ad", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=11)
    ax.set_xlabel("Normalized Gradient Importance", fontsize=12)
    ax.set_title("GCN Feature Importance (Gradient)\nNarcolepsy vs Normal",
                 fontsize=14, fontweight="bold", pad=12)

    ax.axvline(x=0, color="grey", linewidth=0.5, linestyle="--")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    legend_elements = [
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#c0392b',
                      markersize=10, label='Narcolepsy'),
        mlines.Line2D([0], [0], marker='D', color='w', markerfacecolor='#2980b9',
                      markersize=10, label='Normal'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#8e44ad',
                      markersize=10, label='Narcolepsy (Hodge feature ★)'),
        mlines.Line2D([0], [0], marker='D', color='w', markerfacecolor='#9b59b6',
                      markersize=10, label='Normal (Hodge feature ★)'),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


if __name__ == "__main__":
    csv_path = os.path.join(OUT_DIR, "feature_importance.csv")
    df = pd.read_csv(csv_path)
    out_path = os.path.join(OUT_DIR, "fig_feature_importance_final.png")
    plot_lollipop(df, out_path)
    print("Done.")
