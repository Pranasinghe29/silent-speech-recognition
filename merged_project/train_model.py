"""Train the live phrase model from the lip-crop recordings in manifest.csv.

Features are built from every available manifest frame using the same preprocessing as
/api/predict. Hyperparameters are selected with recording-level stratified
cross-validation before the final model is fit on every active recording.
"""
import os
import sys
import joblib
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(HERE, "manifest.csv")
MODEL_OUT_PATH = os.path.join(HERE, "lipreading_model.pkl")
REPORT_OUT_PATH = os.path.join(HERE, "training_report.txt")
ACTIVE_LABEL_IDS = [11, 13, 14, 20, 21]
TEMPORAL_BINS = 6
C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0]
CONFIDENCE_CUTOFF = 0.0

sys.path.insert(0, HERE)
from feature_extractor import extract_crop_features, aggregate_sequence_features  # noqa: E402


def build_recording_features():
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["label_id"].isin(ACTIVE_LABEL_IDS)]
    if "source_dataset" in df.columns:
        df = df[df["source_dataset"].isin(["custom_addition", "uploaded_video"])]
    X, y, group_ids, labels = [], [], [], {}
    total_frames_used = 0
    clip_frame_counts = []
    for (label_id, instance), group in df.groupby(["label_id", "instance"]):
        paths = [p if os.path.isabs(p) else os.path.join(HERE, p) for p in group["filepath"]]
        paths = sorted(paths)
        features = []
        for path in paths:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            feature = extract_crop_features(image)
            if feature is not None:
                features.append(feature)
        if len(features) < 8:
            print(f"Skipping {label_id}_{instance}: only {len(features)} readable lip frames")
            continue
        total_frames_used += len(features)
        clip_frame_counts.append(len(features))
        X.append(aggregate_sequence_features(features, TEMPORAL_BINS))
        y.append(int(label_id))
        group_ids.append(f"{label_id}_{instance}")
        labels[int(label_id)] = str(group["label_text"].iloc[0]).rstrip(".")
        print(f"Prepared {labels[int(label_id)]}, recording {instance}: {len(features)} frames")
    if not X:
        raise RuntimeError("No usable recordings found; existing model was left untouched.")
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if X.shape[1] != 1770 * TEMPORAL_BINS:
        raise RuntimeError(f"Expected {1770 * TEMPORAL_BINS} temporal features, got {X.shape[1]}; existing model was left untouched.")
    return X, y, np.asarray(group_ids), labels, total_frames_used, clip_frame_counts


def make_model(c, probability=True):
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="linear", C=c, class_weight="balanced",
            probability=probability, random_state=42),
    )


def main():
    X, y, group_ids, labels, total_frames_used, clip_frame_counts = build_recording_features()
    class_counts = pd.Series(y).value_counts()
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise RuntimeError("Need at least two recordings for every phrase.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(cv.split(X, y))
    scores = {}
    print(f"\nCross-validating {len(y)} real recordings ({len(labels)} phrases) in {n_splits} folds.")
    for c in C_VALUES:
        fold_scores = []
        for train_idx, val_idx in folds:
            model = make_model(c, probability=False)
            model.fit(X[train_idx], y[train_idx])
            fold_scores.append(accuracy_score(y[val_idx], model.predict(X[val_idx])))
        scores[c] = fold_scores
        print(f"C={c:g}: mean {np.mean(fold_scores):.1%}; folds {[f'{x:.1%}' for x in fold_scores]}")
    best_c = max(C_VALUES, key=lambda c: (float(np.mean(scores[c])), -c))

    # The live page always displays the SVM's top class, so held-out evaluation
    # uses the same decision method as production instead of probability rank.
    oof_y, oof_pred = [], []
    for train_idx, val_idx in folds:
        model = make_model(best_c, probability=False)
        model.fit(X[train_idx], y[train_idx])
        fold_pred = model.predict(X[val_idx])
        oof_y.extend(y[val_idx])
        oof_pred.extend(fold_pred)
    oof_y, oof_pred = np.asarray(oof_y), np.asarray(oof_pred)
    accepted = np.ones(len(oof_y), dtype=bool)
    accepted_acc = accuracy_score(oof_y, oof_pred)
    labels_ordered = sorted(labels)
    full_cm = confusion_matrix(oof_y, oof_pred, labels=labels_ordered)
    print(f"Selected C={best_c:g}; recording-level OOF accuracy={accuracy_score(oof_y, oof_pred):.1%}")
    print(f"At {CONFIDENCE_CUTOFF:.0f}% confidence: {int(accepted.sum())}/{len(y)} accepted, {accepted_acc:.1%} correct")
    print("OOF confusion matrix, labels in ID order:\n", full_cm)

    final_model = make_model(best_c, probability=True)
    final_model.fit(X, y)
    phrase_accuracy = {}
    for idx, label_id in enumerate(labels_ordered):
        total = int((oof_y == label_id).sum())
        correct = int(((oof_y == label_id) & (oof_pred == label_id)).sum())
        phrase_accuracy[int(label_id)] = round(100.0 * correct / total) if total else 0
    joblib.dump({
        "model": final_model,
        "labels": labels,
        "best_C": best_c,
        "training_source": "all active manifest and uploaded video recordings",
        "recordings": int(len(y)),
        "feature_sampling_frames": "all",
        "training_frames": int(total_frames_used),
        "temporal_bins": TEMPORAL_BINS,
        "feature_dimensions": int(X.shape[1]),
        "cv_accuracy": float(accuracy_score(oof_y, oof_pred)),
        "phrase_accuracy": phrase_accuracy,
        "confidence_cutoff": CONFIDENCE_CUTOFF,
        "accepted_recordings": int(accepted.sum()),
        "accepted_accuracy": float(accepted_acc),
    }, MODEL_OUT_PATH)

    report = [
        "Live phrase model — active manifest recordings",
        "=" * 58,
        f"Training recordings: {len(y)}",
        f"Phrases: {len(labels)}",
        f"Feature dimensions: {X.shape[1]} ({TEMPORAL_BINS} ordered temporal bins × 1,770 per-frame features)",
        f"All readable frames used: {total_frames_used} across {len(clip_frame_counts)} recordings; per-recording range {min(clip_frame_counts)}–{max(clip_frame_counts)}",
        f"Grouped recording-level folds: {n_splits}",
        "Cross-validation accuracy by C:",
        *[f"  C={c:g}: mean {np.mean(scores[c]):.1%}; folds {[round(v, 4) for v in scores[c]]}" for c in C_VALUES],
        f"Selected C: {best_c:g}",
        f"OOF accuracy across all recordings: {accuracy_score(oof_y, oof_pred):.1%}",
        f"At {CONFIDENCE_CUTOFF:.0f}% confidence: {int(accepted.sum())}/{len(y)} accepted; {accepted_acc:.1%} accuracy on accepted recordings",
        "OOF confusion matrix (sorted label IDs):",
        str(full_cm),
        "OOF classification report:",
        classification_report(oof_y, oof_pred, labels=labels_ordered,
                              target_names=[labels[k] for k in labels_ordered], zero_division=0),
        "Live camera accuracy can differ; cross-validation is not a guarantee for new speakers/devices.",
    ]
    with open(REPORT_OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"Saved model -> {MODEL_OUT_PATH}")
    print(f"Saved report -> {REPORT_OUT_PATH}")


if __name__ == "__main__":
    main()
