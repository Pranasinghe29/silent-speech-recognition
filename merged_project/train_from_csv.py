"""Legacy experiment for the archived feature CSVs, not the live model.

Augmented variants of one recording stay together during cross-validation so
near-duplicate versions of the same clip cannot leak across train/validation.
The independent test CSV is used only after C has been selected.
"""
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRAIN_CSV = "train_features.csv"
TEST_CSV = "test_features.csv"
MODEL_OUT = "lipreading_model_from_legacy_csv.pkl"
REPORT_OUT = "training_report_from_legacy_csv.txt"
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
_AUG_SUFFIX = re.compile(r"_(?:flip|rot-5|rot\+5|brt0\.85|brt1\.15|blur3)$")


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if not feature_cols or "label_id" not in df or "instance_id" not in df:
        raise ValueError(f"{csv_path} must contain label_id, instance_id, and f_* columns")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["label_id"].to_numpy(dtype=np.int64)
    ids = df["instance_id"].astype(str).to_numpy()
    label_map = {int(k): str(v) for k, v in zip(df.label_id, df.label_text)}
    if not np.isfinite(X).all():
        raise ValueError(f"{csv_path} contains non-finite feature values")
    return X, y, ids, label_map


def _groups(ids):
    return np.asarray([_AUG_SUFFIX.sub("", value) for value in ids])


def _pipeline(c, probability=False):
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="linear", C=c, class_weight="balanced",
            probability=probability, random_state=42),
    )


def main():
    X, y, ids, labels = load_data(TRAIN_CSV)
    groups = _groups(ids)
    is_original = ids == groups
    counts = pd.Series(y[is_original]).value_counts()
    folds_n = min(5, int(counts.min()))
    if folds_n < 2:
        raise ValueError("Need at least two original recordings per phrase for validation")

    splitter = StratifiedGroupKFold(n_splits=folds_n, shuffle=True, random_state=42)
    folds = list(splitter.split(X, y, groups=groups))
    print(f"Training rows: {len(y)} ({len(np.unique(groups))} recordings; {len(labels)} phrases)")
    print(f"Using {folds_n}-fold recording-grouped validation; scoring original clips only.")

    scores = {}
    for c in C_VALUES:
        fold_scores = []
        for train_idx, val_idx in folds:
            val_idx = val_idx[is_original[val_idx]]
            model = _pipeline(c)
            model.fit(X[train_idx], y[train_idx])
            fold_scores.append(accuracy_score(y[val_idx], model.predict(X[val_idx])))
        scores[c] = fold_scores
        print(f"C={c:g}: mean {np.mean(fold_scores):.1%} | "
              f"folds {[f'{v:.1%}' for v in fold_scores]}")

    # Prefer the more regularized (smaller C) model when validation scores tie.
    best_c = max(C_VALUES, key=lambda c: (float(np.mean(scores[c])), -c))
    X_test, y_test, test_ids, _ = load_data(TEST_CSV)
    overlap = set(groups) & set(_groups(test_ids))
    if overlap:
        raise ValueError(f"Training/test recordings overlap: {sorted(overlap)[:5]}")

    model = _pipeline(best_c, probability=True)
    model.fit(X, y)
    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, labels=sorted(labels),
        target_names=[labels[k] for k in sorted(labels)], zero_division=0,
    )
    print(f"\nSelected linear SVM C={best_c:g} by grouped validation.")
    print(f"Independent held-out test: {int((y_pred == y_test).sum())}/{len(y_test)} = {test_acc:.1%}")
    print("Confusion matrix (labels in sorted-ID order):\n", confusion_matrix(y_test, y_pred, labels=sorted(labels)))
    print(report)

    joblib.dump({"model": model, "labels": labels, "best_C": best_c}, MODEL_OUT)
    lines = [
        "SVM / HOG training report", "=" * 60,
        f"Training rows (including variants): {len(y)}",
        f"Training recordings: {len(np.unique(groups))}",
        f"Held-out test recordings: {len(y_test)}",
        f"Feature dimensions: {X.shape[1]}",
        f"Grouped validation folds: {folds_n}",
        "Grouped validation accuracies:",
        *[f"  C={c:g}: mean {np.mean(scores[c]):.1%}; folds {scores[c]}" for c in C_VALUES],
        f"Selected C: {best_c:g}",
        f"Independent held-out accuracy: {test_acc:.1%}",
        "Confusion matrix (sorted label IDs):", str(confusion_matrix(y_test, y_pred, labels=sorted(labels))),
        "Classification report:", report,
    ]
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved model -> {MODEL_OUT}")
    print(f"Saved report -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
