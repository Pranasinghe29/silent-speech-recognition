"""
Shared feature extraction module.
Used by BOTH training and prediction to guarantee identical preprocessing.

Pipeline per frame:
  raw BGR frame
  → MediaPipe lip crop (64×64 BGR)
  → grayscale
  → Gaussian blur (denoise)
  → CLAHE (contrast normalisation)
  → HOG descriptor  (1764-d)
  → geometric features (mouth measurements + landmark coords)
  → combined feature vector
"""

import cv2
import numpy as np
from skimage.feature import hog

# ──────────────────────────────────────────────────────────────────────
# HOG parameters – keep these in ONE place so train & predict stay in sync
# ──────────────────────────────────────────────────────────────────────
HOG_PARAMS = dict(
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    orientations=9,
    feature_vector=True,
)

# Output size for the lip crop (must match lip_region.LIP_CROP_SIZE)
LIP_CROP_SIZE = (64, 64)

# ──────────────────────────────────────────────────────────────────────
# CLAHE instance – reused so we don't recreate it every call
# ──────────────────────────────────────────────────────────────────────
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


# =====================================================================
# 1.  Preprocessing
# =====================================================================

def preprocess_crop(crop_bgr):
    """
    Preprocess an ALREADY-CROPPED lip image (BGR, any size):
    resize to 64×64 → grayscale → blur.
    Used for training frames that are already stored as lip crops.

    NOTE: CLAHE is intentionally omitted.  Training JPEGs were saved
    as grayscale (all BGR channels identical), so CLAHE was already
    applied during the original recording.  The live pipeline
    (preprocess_frame) also omits CLAHE to match.
    """
    resized = cv2.resize(crop_bgr, LIP_CROP_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # NO CLAHE — already baked into training JPEGs
    return gray


def preprocess_frame(frame_bgr):
    """
    Take a raw BGR frame, detect + crop lips, convert to enhanced
    grayscale.  Returns a 64×64 uint8 numpy array or None.

    NOTE: CLAHE is intentionally omitted here to match the training
    pipeline.  Training JPEGs are grayscale (all BGR channels identical),
    so CLAHE was already applied at recording time.  Applying CLAHE
    again here would produce different features from training.
    """
    # Import here to avoid circular import at module level
    from lip_region import crop_lips

    lip_crop = crop_lips(frame_bgr)          # 64×64 BGR or None
    if lip_crop is None:
        return None

    gray = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # NO CLAHE — training data already had it baked in
    return gray


# =====================================================================
# 2.  HOG features
# =====================================================================

def extract_hog(gray_img):
    """Return the 1-D HOG feature vector for a single grayscale image."""
    return hog(gray_img, **HOG_PARAMS)


# =====================================================================
# 3.  Geometric features  (mouth measurements from a preprocessed crop)
# =====================================================================

def extract_geometric_features(gray_img):
    """
    Compute simple geometric measurements from the 64×64 grayscale crop.

    Because the crop is always the same size we can estimate mouth
    dimensions by looking at non-zero pixel rows / columns (the lip
    region is brighter than the surrounding dark background after
    preprocessing).

    Returns a 1-D numpy array of 6 values:
      [mouth_width, mouth_height, aspect_ratio,
       top_lip_prominence, bottom_lip_prominence, lip_area_ratio]
    All values are normalised to [0, 1] relative to the 64-pixel frame.
    """
    h, w = gray_img.shape[:2]

    # Binarise – lips are the bright region
    _, binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Bounding box of the bright region
    coords = cv2.findNonZero(binary)
    if coords is None:
        return np.zeros(6, dtype=np.float32)

    x, y, bw, bh = cv2.boundingRect(coords)

    mouth_width  = bw / w
    mouth_height = bh / h
    aspect_ratio = mouth_height / (mouth_width + 1e-6)

    # Vertical prominence (how far the lip extends above / below centre)
    top_lip_prom    = y / h
    bottom_lip_prom = (h - (y + bh)) / h

    # Area ratio (fraction of frame occupied by lip region)
    lip_area_ratio = (bw * bh) / (w * h)

    return np.array([
        mouth_width, mouth_height, aspect_ratio,
        top_lip_prom, bottom_lip_prom, lip_area_ratio
    ], dtype=np.float32)


# =====================================================================
# 4.  Combined feature vector for a single frame
# =====================================================================

def extract_frame_features(frame_bgr):
    """
    Full pipeline for ONE frame: preprocess → HOG + geometric.
    Returns a 1-D numpy vector or None if lip detection failed.
    """
    gray = preprocess_frame(frame_bgr)
    if gray is None:
        return None
    return _features_from_gray(gray)


def extract_crop_features(crop_bgr):
    """
    Pipeline for an ALREADY-CROPPED lip image (training frames).
    Skips face detection (frames are already lip crops).
    """
    gray = preprocess_crop(crop_bgr)
    return _features_from_gray(gray)


def _features_from_gray(gray):
    """Shared: HOG + geometric features from a 64×64 grayscale image."""
    hog_feat = extract_hog(gray)                       # (1764,)
    geo_feat = extract_geometric_features(gray)         # (6,)
    return np.concatenate([hog_feat, geo_feat])         # (1770,)


# =====================================================================
# 5.  Instance-level aggregation  (multiple frames → one vector)
# =====================================================================

def instance_features(frame_list, strategy="mean"):
    """
    Aggregate per-frame features across a list of BGR frames.

    Parameters
    ----------
    frame_list : list of BGR numpy arrays (one recording attempt)
    strategy   : "mean" | "mean_std" | "concat"

    Returns
    -------
    1-D numpy feature vector for the entire instance, or None.
    """
    per_frame = []
    for f in frame_list:
        feat = extract_frame_features(f)
        if feat is not None:
            per_frame.append(feat)

    if not per_frame:
        return None

    arr = np.array(per_frame)

    if strategy == "mean":
        return np.mean(arr, axis=0)

    if strategy == "mean_std":
        return np.concatenate([np.mean(arr, axis=0),
                               np.std(arr, axis=0)])

    if strategy == "concat":
        # Pad / truncate to exactly 10 frames
        target = 10
        if len(arr) >= target:
            idx = np.linspace(0, len(arr) - 1, target, dtype=int)
            arr = arr[idx]
        else:
            pad = np.zeros((target - len(arr), arr.shape[1]), dtype=arr.dtype)
            arr = np.vstack([arr, pad])
        return arr.ravel()

    raise ValueError(f"Unknown strategy: {strategy}")


# =====================================================================
# 6.  Utility: feature dimension info
# =====================================================================

FRAME_DIMS = 1770   # 1764 HOG + 6 geometric

def describe():
    """Print the feature layout (useful for reports / debugging)."""
    print(f"HOG features per frame : {1764}")
    print(f"Geometric features     : {6}")
    print(f"Total per frame        : {FRAME_DIMS}")
    print(f"HOG params             : {HOG_PARAMS}")
    print(f"CLAHE                  : clipLimit=2.0, tileGridSize=(8,8)")
    print(f"Lip crop size          : {LIP_CROP_SIZE}")


def aggregate_sequence_features(frame_features, bins=6):
    """Preserve coarse mouth-motion order with equal temporal pooling bins."""
    features = np.asarray(frame_features, dtype=np.float32)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("Expected a non-empty sequence of frame feature vectors")
    bins = max(1, min(int(bins), len(features)))
    chunks = np.array_split(features, bins)
    return np.concatenate([chunk.mean(axis=0) for chunk in chunks])
