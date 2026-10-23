"""
test_model.py
─────────────
Live webcam testing for the model produced by train_from_csv.py.

Controls
--------
  SPACE  – start / stop recording a phrase attempt
  q      – quit

After stopping recording the system predicts the phrase and (optionally)
speaks it aloud via pyttsx3.

Run after train_from_csv.py:
    python test_model.py
"""

import cv2
import numpy as np
import joblib
import os
import sys

# ── CONFIG ────────────────────────────────────────────────────────────
MODEL_PATH = "lipreading_model.pkl"
MIN_FRAMES = 3          # ignore recordings with fewer valid frames
SPEAK      = True       # set False to disable text-to-speech
# ──────────────────────────────────────────────────────────────────────

# Ensure we can import project modules
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from feature_extractor import extract_frame_features   # shared module


def speak(text):
    """Text-to-speech (optional)."""
    if not SPEAK:
        return
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"  [TTS unavailable: {e}]")


def main():
    # ── 1. Load saved model ──────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: '{MODEL_PATH}' not found. Run train_from_csv.py first.")
        return

    saved = joblib.load(MODEL_PATH)
    clf    = saved["model"]
    labels = {int(k): v for k, v in saved["labels"].items()}
    print(f"Loaded model  : {MODEL_PATH}")
    print(f"Phrases       : {list(labels.values())}\n")

    # ── 2. Open webcam ────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    recording = False
    recorded_frames = []

    print("Controls:  SPACE = start/stop recording  |  q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # ── Display ───────────────────────────────────────────────────
        display = frame.copy()
        if recording:
            status = "RECORDING..."
            color  = (0, 0, 255)
        else:
            status = "Press SPACE to record a phrase"
            color  = (0, 255, 0)

        cv2.putText(display, status, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Silent Speech Recognition – Live Test", display)

        # ── Collect frames while recording ────────────────────────────
        if recording:
            recorded_frames.append(frame.copy())

        # ── Keyboard handling ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            if not recording:
                # START recording
                recording = True
                recorded_frames = []
                print("Recording started ...")

            else:
                # STOP recording → predict
                recording = False
                n_raw = len(recorded_frames)
                print(f"Recording stopped.  Raw frames captured: {n_raw}")

                if n_raw < MIN_FRAMES:
                    print("Too few frames — try again.\n")
                    continue

                # ── Feature extraction (same pipeline as training!) ──
                feats = []
                for f in recorded_frames:
                    feat = extract_frame_features(f)
                    if feat is not None:
                        feats.append(feat)

                if not feats:
                    print("No lips detected in any frame. Ensure your lips are visible.\n")
                    continue

                avg_feat = np.mean(feats, axis=0).reshape(1, -1)
                print(f"Valid frames : {len(feats)}  |  Feature vector : {avg_feat.shape}")

                # ── Predict ───────────────────────────────────────────
                pred_id = int(clf.predict(avg_feat)[0])
                pred_text = labels.get(pred_id, "Unknown")

                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(avg_feat)[0]
                    confidence = max(probs) * 100
                    print(f"Prediction   : '{pred_text}'  "
                          f"(id={pred_id}, confidence {confidence:.1f}%)\n")
                else:
                    print(f"Prediction   : '{pred_text}'  (id={pred_id})\n")

                speak(pred_text)

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Exited.")


if __name__ == "__main__":
    main()
