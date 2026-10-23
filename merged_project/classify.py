"""Recording-level validation for the website's shared HOG+SVM pipeline."""
import os
import sys
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from feature_extractor import extract_crop_features  # noqa: E402

MANIFEST_PATH = os.path.join(HERE, "manifest.csv")
LABEL_IDS_TO_USE = [11, 13, 14, 20, 21]
SVM_C = 0.01


def main():
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df.label_id.isin(LABEL_IDS_TO_USE)]
    X, y, labels = [], [], {}
    skipped = 0
    for (label_id, instance), group in df.groupby(["label_id", "instance"]):
        feats = []
        for relpath in group.filepath:
            path = relpath if os.path.isabs(relpath) else os.path.join(HERE, relpath)
            if not os.path.isfile(path):
                continue
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is not None:
                feats.append(extract_crop_features(image))
        if not feats:
            skipped += 1
            continue
        X.append(np.mean(feats, axis=0))
        y.append(int(label_id))
        labels[int(label_id)] = str(group.label_text.iloc[0]).rstrip(".")

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
    if not len(y) or len(np.unique(y)) < 2:
        raise RuntimeError("Need readable recordings from at least two phrases to validate")
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="linear", C=SVM_C, class_weight="balanced", random_state=42),
    )
    pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
    order = sorted(labels)
    print(f"Recordings: {len(y)}; skipped empty/missing recordings: {skipped}")
    print(f"Feature size: {X.shape[1]} (expected 1,770: HOG + geometry)")
    print(f"Leave-one-recording-out accuracy: {accuracy_score(y, pred):.1%}")
    print("Confusion matrix (sorted label IDs):\n", confusion_matrix(y, pred, labels=order))
    print(classification_report(y, pred, labels=order,
                               target_names=[labels[k] for k in order], zero_division=0))


if __name__ == "__main__":
    main()
