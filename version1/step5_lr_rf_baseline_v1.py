"""
Step 5 Extension: LR and RF classical feature baselines
- Same LOO-CV setup as SVM baseline in step5
- Uses augmented_features.csv (31 subjects for training)
- Tests on real subjects only (21)
- Appends results to results/final_results.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import RobustScaler
from sklearn.metrics         import (accuracy_score, f1_score,
                                     roc_auc_score, confusion_matrix)

DATA_DIR    = os.path.expanduser("~")
RESULTS_DIR = os.path.join(DATA_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Same 14 features as winning GCN config
CLINICAL_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate',
    'transition_entropy', 'soremp_edge'
]
EEG_DELTA_COLS = [
    'eeg_delta_N3_mean', 'eeg_delta_mean', 'eeg_delta_N2_mean',
    'eeg_delta_std', 'eeg_delta_W_mean',
]
FEATURE_COLS = CLINICAL_COLS + EEG_DELTA_COLS   # 14 features


def load_data():
    # Use combined_features.csv — has all 14 features, 21 real subjects
    df = pd.read_csv(os.path.join(DATA_DIR, "augmented_features.csv"))
    # Real subjects only — no synthetic
    real_df = pd.read_csv(os.path.join(DATA_DIR, "combined_features.csv"))
    real_ids = set(real_df["subject_id"].tolist())
    return df, real_ids


def loo_cv(df, real_ids, model_fn, model_name):
    """LOO-CV: train on all 31 except test subject, test on real subject."""
    real_df   = df[df["subject_id"].isin(real_ids)].reset_index(drop=True)
    all_X     = df[FEATURE_COLS].values.astype(np.float32)
    all_y     = df["label"].values.astype(int)
    all_ids   = df["subject_id"].values

    preds, trues, probs = [], [], []

    for sid in sorted(real_ids):
        test_mask  = df["subject_id"] == sid
        train_mask = ~test_mask

        X_train = all_X[train_mask]
        y_train = all_y[train_mask]
        X_test  = all_X[test_mask]
        y_test  = all_y[test_mask]

        scaler  = RobustScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        clf = model_fn()
        clf.fit(X_train, y_train)

        pred = clf.predict(X_test)[0]
        prob = clf.predict_proba(X_test)[0][1]

        preds.append(pred)
        trues.append(y_test[0])
        probs.append(prob)

    preds  = np.array(preds)
    trues  = np.array(trues)
    probs  = np.array(probs)

    acc  = accuracy_score(trues, preds)
    f1   = f1_score(trues, preds, zero_division=0)
    auc  = roc_auc_score(trues, probs)
    tn, fp, fn, tp = confusion_matrix(trues, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"\n{model_name}:")
    print(f"  Acc={acc:.3f}  F1={f1:.3f}  AUC={auc:.3f}  Sens={sens:.3f}  Spec={spec:.3f}")

    return {
        "Model":       model_name,
        "Accuracy":    round(acc,  3),
        "F1":          round(f1,   3),
        "AUC":         round(auc,  3),
        "Sensitivity": round(sens, 3),
        "Specificity": round(spec, 3),
    }


if __name__ == "__main__":
    print("Loading data ...")
    df, real_ids = load_data()
    print(f"  Total subjects: {len(df)}  Real: {len(real_ids)}")

    results = []

    # Logistic Regression
    results.append(loo_cv(
        df, real_ids,
        lambda: LogisticRegression(max_iter=1000, C=1.0,
                                   solver="lbfgs", random_state=42),
        "Logistic Regression"
    ))

    # Random Forest
    results.append(loo_cv(
        df, real_ids,
        lambda: RandomForestClassifier(n_estimators=100, max_depth=5,
                                       random_state=42),
        "Random Forest"
    ))

    # Save / append to existing results CSV
    new_df = pd.DataFrame(results)
    out_path = os.path.join(RESULTS_DIR, "final_results.csv")

    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        # Remove old LR/RF rows if re-running
        existing = existing[~existing["Model"].isin(["Logistic Regression", "Random Forest"])]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(out_path, index=False)
    print(f"\nResults saved -> {out_path}")
    print("\nFull results table:")
    print(combined.to_string(index=False))
