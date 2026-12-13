"""
Step 5 Extension: LR and RF classical feature baselines
- Same setup as SVM: augmented_features.csv (31 subjects for training)
- LOO-CV on 21 real subjects only
- Clinical features only (same as SVM)
- RobustScaler (same as SVM)
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics       import (accuracy_score, f1_score,
                                   roc_auc_score, confusion_matrix)

DATA_DIR    = os.path.expanduser("~")
RESULTS_DIR = os.path.join(DATA_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Same clinical features as SVM baseline
FEATURE_COLS = [
    'rem_latency', 'soremp_count', 'sleep_onset_latency',
    'waso', 'rem_pct', 'n1_pct', 'transition_rate', 'transition_entropy'
]


def load_data():
    aug_df  = pd.read_csv(os.path.join(DATA_DIR, "augmented_features.csv"))
    real_df = pd.read_csv(os.path.join(DATA_DIR, "combined_features.csv"))
    real_ids = set(real_df["subject_id"].tolist())
    return aug_df, real_ids


def loo_cv(aug_df, real_ids, model_fn, model_name):
    all_X   = aug_df[FEATURE_COLS].values.astype(np.float32)
    all_y   = aug_df["label"].values.astype(int)
    all_ids = aug_df["subject_id"].values

    preds, trues, probs = [], [], []

    for sid in sorted(real_ids):
        test_mask  = aug_df["subject_id"] == sid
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

    preds = np.array(preds)
    trues = np.array(trues)
    probs = np.array(probs)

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
    aug_df, real_ids = load_data()
    print(f"  Augmented subjects: {len(aug_df)}  Real: {len(real_ids)}")

    results = []

    results.append(loo_cv(
        aug_df, real_ids,
        lambda: LogisticRegression(max_iter=1000, C=1.0,
                                   solver="lbfgs", random_state=42),
        "Logistic Regression"
    ))

    results.append(loo_cv(
        aug_df, real_ids,
        lambda: RandomForestClassifier(n_estimators=100, max_depth=5,
                                       random_state=42),
        "Random Forest"
    ))

    # Build clean final results table
    existing_path = os.path.join(RESULTS_DIR, "final_results.csv")
    new_df = pd.DataFrame(results)

    if os.path.exists(existing_path):
        existing = pd.read_csv(existing_path)
        # Keep only rows that are not LR or RF
        if "Model" in existing.columns:
            existing = existing[~existing["Model"].isin(
                ["Logistic Regression", "Random Forest"])]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(existing_path, index=False)
    print(f"\nSaved -> {existing_path}")
    print("\nFull results:")
    print(combined.to_string(index=False))
