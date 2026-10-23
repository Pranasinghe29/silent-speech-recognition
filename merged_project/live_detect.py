"""
Live webcam lip-reading detection with voice-over.

How it works:
- Opens your webcam.
- Press SPACE to start recording a phrase attempt.
- Press SPACE again to stop recording -> predicts the phrase and speaks it out loud.
- Press 'q' to quit.

Run this AFTER running train_model.py at least once:
    python train_model.py
    python live_detect.py
"""

import cv2
import numpy as np
import joblib
import pyttsx3
import os
from skimage.feature import hog

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

MODEL_PATH = "lipreading_model.pkl"

# Import MediaPipe lip detection
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    HAS_MEDIAPIPE = False
    print("WARNING: MediaPipe not available. Using OpenCV face cascade fallback.")


# LIP CROP SIZE (must match what train_model.py uses)
LIP_CROP_SIZE = (64, 64)

# MediaPipe FaceMesh indices for the lips
_LIP_IDX = [
    61, 146, 312, 402, 317, 14, 87, 178, 181, 182, 183, 184, 214,
    321, 320, 319, 318, 317, 402, 312, 311, 310, 308, 309, 307,
    306, 409, 291, 287, 288, 289, 290, 291, 409,
    78, 95, 88, 178, 87, 14, 31, 40, 317, 291, 409, 271,
]

# Initialize face mesh or cascade
_face_mesh = None
_face_cascade = None

def _init_face_detector():
    global _face_mesh, _face_cascade
    if HAS_MEDIAPIPE and _face_mesh is None:
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    elif _face_cascade is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)

def _crop_from_landmarks(landmarks, img_w, img_h):
    xs = [landmarks[i].x * img_w for i in _LIP_IDX]
    ys = [landmarks[i].y * img_h for i in _LIP_IDX]
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))

    bw = max(x_max - x_min, 1)
    bh = max(y_max - y_min, 1)
    mx = int(bw * 0.35)
    my = int(bh * 0.35)

    x1 = max(0, x_min - mx)
    y1 = max(0, y_min - my)
    x2 = min(img_w, x_max + mx)
    y2 = min(img_h, y_max + my)
    return x1, y1, x2, y2

def crop_lips(frame_bgr):
    """
    Crop `frame_bgr` (BGR numpy image) to the lip region.
    Returns a grayscale resized lip crop, or None if no lips detected.
    """
    _init_face_detector()
    h, w = frame_bgr.shape[:2]

    if HAS_MEDIAPIPE and _face_mesh is not None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = _face_mesh.process(rgb)
        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark
            x1, y1, x2, y2 = _crop_from_landmarks(lms, w, h)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                crop_bgr = cv2.resize(crop, LIP_CROP_SIZE)
                crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                return crop_gray
        return None

    # Fallback: face cascade -> lower-center (mouth) crop
    if _face_cascade is not None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = _face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            mx1 = fx + int(fw * 0.15)
            my1 = fy + int(fh * 0.55)
            mx2 = fx + int(fw * 0.85)
            my2 = fy + int(fh * 0.95)
            crop = frame_bgr[my1:my2, mx1:mx2]
            if crop.size > 0:
                crop_bgr = cv2.resize(crop, LIP_CROP_SIZE)
                crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                return crop_gray
        return None
    return None

def extract_hog(color_frame):
    """Process a color frame to extract HOG features from lip region"""
    lip_gray = crop_lips(color_frame)
    if lip_gray is None:
        return None
    return hog(lip_gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)

def speak(text):
    # Fresh engine each call to avoid Windows SAPI5 issues
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

def main():
    saved = joblib.load(MODEL_PATH)
    clf = saved["model"]
    labels = saved["labels"]
    # Convert np.int64 keys to int for easy lookup
    labels = {int(k): v for k, v in labels.items()}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera connection/permissions.")
        return

    recording = False
    recorded_frames = []

    print("\nControls: SPACE = start/stop recording a phrase | q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break

        display = frame.copy()
        status_text = "RECORDING..." if recording else "Press SPACE to record a phrase"
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(display, status_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Silent Speech Recognition - Live", display)

        if recording:
            recorded_frames.append(frame.copy())

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if not recording:
                recording = True
                recorded_frames = []
                print("Recording started...")
            else:
                recording = False
                print(f"Recording stopped. Captured {len(recorded_frames)} frames.")

                if len(recorded_frames) < 3:
                    print("Too few frames captured, try again with a longer recording.")
                    continue

                # Extract HOG features from each frame
                feats = []
                for f in recorded_frames:
                    feat = extract_hog(f)
                    if feat is not None:
                        feats.append(feat)

                if not feats:
                    print("No valid lip detections. Ensure lips are clearly visible.")
                    continue

                avg_feat = np.mean(feats, axis=0).reshape(1, -1)

                pred_id = int(clf.predict(avg_feat)[0])
                pred_text = labels.get(pred_id, "Unknown")

                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(avg_feat)[0]
                    confidence = max(probs) * 100
                    print(f"Predicted: '{pred_text}'  (label_id={pred_id}, confidence: {confidence:.1f}%)")
                else:
                    print(f"Predicted: '{pred_text}'  (label_id={pred_id})")

                speak(pred_text)

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()