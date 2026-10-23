"""
restore_manifest.py
───────────────────
Rebuild webcam_addition entries in manifest.csv from existing JPEG files
on disk. The old entries were removed during cleanup; this restores them
so we can recompute features and retrain without re-recording.
"""
import os, csv, glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "manifest.csv")
FRAMES_ROOT = os.path.join(SCRIPT_DIR, "F12", "phrases")
SPEAKER = "F12"

LABEL_TEXTS = {
    11: "See you tomorrow",
    13: "Can you help me",
    14: "Thank you",
    20: "Good morning",
    21: "I need water",
}

def main():
    rows = []
    for label_id, label_text in LABEL_TEXTS.items():
        phrase_dir = os.path.join(FRAMES_ROOT, str(label_id))
        if not os.path.isdir(phrase_dir):
            print(f"  Skipping {label_id}: directory not found")
            continue
        instances = sorted([d for d in os.listdir(phrase_dir) if d.isdigit()])
        for inst in instances:
            inst_dir = os.path.join(phrase_dir, inst)
            frames = sorted(glob.glob(os.path.join(inst_dir, "color_*.jpg")))
            for fp in frames:
                fname = os.path.basename(fp)
                num_str = fname.replace("color_", "").split(".")[0]
                try:
                    frame_num = int(num_str)
                except ValueError:
                    continue  # skip files with non-standard names
                rel_path = f"././F12/phrases/{label_id}/{inst}/{fname}"
                rows.append([
                    rel_path, SPEAKER, "phrase", label_id,
                    label_text, inst, "color", frame_num, "webcam_addition"
                ])
        print(f"  Label {label_id} ({label_text}): {len(instances)} instances")

    # Read existing manifest
    existing = []
    header = None
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
            existing = list(reader)

    # Write combined manifest
    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        writer.writerows(existing)
        writer.writerows(rows)

    print(f"\nRestored {len(rows)} webcam_addition rows to {MANIFEST_PATH}")
    print(f"Total rows now: {len(existing) + len(rows)}")


if __name__ == "__main__":
    main()
