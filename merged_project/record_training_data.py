"""
Standalone webcam recording tool for collecting NEW training data using
your laptop webcam, capturing ONLY the lip region.

How it works:
- Tell it which phrase you're recording (existing or new)
- It automatically figures out the next instance number for that phrase
- Press SPACE to start recording a phrase attempt
- It automatically crops to the lip region and saves
- Press 'n' to move on to the next instance of the SAME phrase
- Press 'q' to quit

Run it, then re-run train_model.py afterward to retrain on the new data:
    python3 record_training_data.py
    python3 train_model.py
"""

import cv2
import os
import csv
import glob

SPEAKER = "F12"
MANIFEST_PATH = "manifest.csv"
FRAMES_ROOT = f"{SPEAKER}/phrases"

from lip_region import crop_lips, LIP_CROP_SIZE


def get_next_instance_number(label_id):
    label_dir = f"{FRAMES_ROOT}/{label_id}"
    if not os.path.exists(label_dir):
        return 1
    existing = [d for d in os.listdir(label_dir) if d.isdigit()]
    if not existing:
        return 1
    return max(int(d) for d in existing) + 1


def append_manifest_rows(label_id, label_text, instance_str, frame_dir):
    # Support both .png (new lossless format) and .jpg (legacy JPEG)
    frames = sorted(glob.glob(f"{frame_dir}/color_*.png") +
                    glob.glob(f"{frame_dir}/color_*.jpg"))
    rows = []
    for fp in frames:
        base = os.path.basename(fp)
        num_str = base.replace("color_", "").split(".")[0]  # remove prefix + ext
        frame_num = int(num_str)
        rows.append([
            f"././{fp}",
            SPEAKER,
            "phrase",
            label_id,
            label_text,
            instance_str,
            "color",
            frame_num,
            "webcam_addition"
        ])

    file_exists = os.path.exists(MANIFEST_PATH)
    mode = "a" if file_exists else "w"
    with open(MANIFEST_PATH, mode, newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "filepath", "speaker", "label_type", "label_id",
                "label_text", "instance", "modality", "frame_number", "source_dataset"
            ])
        writer.writerows(rows)

    print(f"Appended {len(rows)} rows to {MANIFEST_PATH} for instance {instance_str}.")


def record_one_instance(cap, label_id, label_text, instance_num):
    instance_str = f"{instance_num:02d}"
    frame_dir = f"{FRAMES_ROOT}/{label_id}/{instance_str}"
    os.makedirs(frame_dir, exist_ok=True)

    recording = False
    frame_count = 0

    print(f"\n--- Phrase '{label_text}' (id {label_id}), instance {instance_str} ---")
    print("SPACE = start/stop recording this instance | n = next instance | q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            return "quit"

        display = frame.copy()
        status = "RECORDING..." if recording else "Press SPACE to start recording"
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(display, f"Phrase: {label_text} | Instance {instance_str}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(display, status, (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Record Training Data (Lip Region Only)", display)

        if recording:
            # CRITICAL: Crop to lip region BEFORE saving
            lip_crop = crop_lips(frame)
            if lip_crop is None:
                print("Warning: Could not detect lips in this frame, skipping...")
            else:
                # Save as PNG (lossless) — the SAME 64x64 BGR crop that
                # the live prediction pipeline processes. No JPEG artifacts.
                # Preprocessing (grayscale -> blur -> CLAHE) is applied
                # IDENTICALLY in both training and live paths via
                # feature_extractor.preprocess_crop / preprocess_frame.
                frame_count += 1
                fname = f"{frame_dir}/color_{frame_count:03d}.png"
                cv2.imwrite(fname, lip_crop)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if not recording:
                recording = True
                frame_count = 0
                print("Recording started... (showing lip regions only)")
            else:
                recording = False
                print(f"Recording stopped. {frame_count} lip frames saved.")
                if frame_count < 3:
                    print("Too few frames -- this instance will likely be unusable. Consider redoing it.")
                append_manifest_rows(label_id, label_text, instance_str, frame_dir)
                return "done"

        elif key == ord('n'):
            print("Skipping to next instance without saving (no SPACE press registered).")
            return "skip"

        elif key == ord('q'):
            return "quit"


def main():
    print("=== Webcam Training Data Recorder (Lip Region Only) ===")
    label_id = input("Enter the phrase's label_id (e.g. 11, 13, 14, 20, 21, or a new number): ").strip()
    label_text = input("Enter the phrase text (e.g. 'Good morning'): ").strip()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera connection/permissions.")
        return

    instance_num = get_next_instance_number(label_id)
    print(f"\nStarting at instance {instance_num:02d} for this phrase.")
    print("Tip: speak clearly, lips should be visible and within the crop area.\n")

    while True:
        result = record_one_instance(cap, label_id, label_text, instance_num)
        if result == "quit":
            break
        instance_num += 1

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone. Run 'python3 train_model.py' to retrain on the updated data.")


if __name__ == "__main__":
    main()