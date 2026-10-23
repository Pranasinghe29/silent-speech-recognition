"""
Lip region extraction helper.

Uses MediaPipe FaceMesh to locate the mouth/lip landmarks and crops the
frame down to a tight bounding box around the lips (plus a small margin).
This is what makes the classifier focus on the LIP REGION instead of the
whole face, which dramatically improves phrase recognition accuracy.

If MediaPipe is unavailable, falls back to OpenCV's Haar-cascade face
detector and crops the lower-center (mouth) portion of the detected face.

All consumers (record_training_data.py, train_model.py, live_detect.py,
gui_app.py, classify.py) import `crop_lips` from here so the behaviour is
identical everywhere.
"""

import cv2
import numpy as np

try:
    import mediapipe as mp

    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    HAS_MEDIAPIPE = False


# MediaPipe FaceMesh landmark indices for the lips (outer + inner contour).
_LIP_IDX = [
    61, 146, 312, 402, 317, 14, 87, 178, 181, 182, 183, 184, 214,
    321, 320, 319, 318, 317, 402, 312, 311, 310, 308, 309, 307,
    306, 409, 291, 287, 288, 289, 290, 291, 409,
    78, 95, 88, 178, 87, 14, 31, 40, 317, 291, 409, 271,
]

# Margin (as a fraction of the lip bbox size) added around the detected lips
# so the crop is not pixel-perfect tight.
_MARGIN = 0.35

# Output size for the cropped lip region.
LIP_CROP_SIZE = (64, 64)


class LipRegionExtractor:
    """Stateful extractor: keeps a face mesh / cascade alive across calls."""

    def __init__(self):
        self._face_mesh = None
        self._face_cascade = None
        if HAS_MEDIAPIPE:
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(cascade_path)

    def _crop_from_landmarks(self, landmarks, img_w, img_h):
        xs = [landmarks[i].x * img_w for i in _LIP_IDX]
        ys = [landmarks[i].y * img_h for i in _LIP_IDX]
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))

        bw = max(x_max - x_min, 1)
        bh = max(y_max - y_min, 1)
        mx = int(bw * _MARGIN)
        my = int(bh * _MARGIN)

        x1 = max(0, x_min - mx)
        y1 = max(0, y_min - my)
        x2 = min(img_w, x_max + mx)
        y2 = min(img_h, y_max + my)
        return x1, y1, x2, y2

    def extract(self, frame_bgr):
        """
        Return a cropped BGR image of the lip region, or None if no face/lips
        could be detected in this frame.
        """
        h, w = frame_bgr.shape[:2]

        if HAS_MEDIAPIPE and self._face_mesh is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb)
            if results.multi_face_landmarks:
                lms = results.multi_face_landmarks[0].landmark
                x1, y1, x2, y2 = self._crop_from_landmarks(lms, w, h)
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    return cv2.resize(crop, LIP_CROP_SIZE)
            return None

        # Fallback: face cascade -> lower-center (mouth) crop
        if self._face_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                # Mouth is roughly in the lower half of the face
                mx1 = fx + int(fw * 0.15)
                my1 = fy + int(fh * 0.55)
                mx2 = fx + int(fw * 0.85)
                my2 = fy + int(fh * 0.95)
                x1, y1, x2, y2 = mx1, my1, mx2, my2
                crop = frame_bgr[y1:y2, x1:x2]
                if crop.size > 0:
                    return cv2.resize(crop, LIP_CROP_SIZE)
        return None


# Module-level singleton so we don't recreate the mesh on every call.
_extractor = None


def get_extractor():
    global _extractor
    if _extractor is None:
        _extractor = LipRegionExtractor()
    return _extractor


def crop_lips(frame_bgr):
    """
    Crop `frame_bgr` (a BGR numpy image) to the lip region.

    Returns a BGR image of size LIP_CROP_SIZE, or None when no lips are found.
    """
    return get_extractor().extract(frame_bgr)