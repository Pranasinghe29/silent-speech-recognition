"""
rerecord_all.py
───────────────
One-stop script to re-record ALL 5 phrases and retrain the model.

This script:
1. Clears old webcam entries from manifest.csv
2. Opens webcam for recording
3. Guides you through recording each phrase (15 instances each)
4. Generates new feature CSVs
5. Retrains the model

Run:
    python rerecord_all.py
"""
import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

PHRASES = [
    (11, "See you tomorrow"),
    (13, "Can you help me"),
    (14, "Thank you"),
    (20, "Good morning"),
    (21, "I need water"),
]

INSTANCES_PER_PHRASE = 15


def step1_clean_manifest():
    """Remove old webcam_addition entries from manifest.csv so only new recordings are used."""
    manifest = "manifest.csv"
    if not os.path.exists(manifest):
        print("[Step 1] No manifest.csv found. Will be created during recording.")
        return

    import pandas as pd
    df = pd.read_csv(manifest)
    before = len(df)

    # Keep only non-webcam entries (old MIRACL data, if any)
    df_clean = df[df["source_dataset"] != "webcam_addition"].copy()
    after = len(df_clean)

    df_clean.to_csv(manifest, index=False)
    print(f"[Step 1] Cleaned manifest: removed {before - after} old webcam entries ({after} remaining)")


def step2_record():
    """Launch the recording script for each phrase."""
    print(f"\n[Step 2] Starting recording for {len(PHRASES)} phrases")
    print(f"         {INSTANCES_PER_PHRASE} instances per phrase\n")

    for label_id, phrase_text in PHRASES:
        print(f"\n{'='*50}")
        print(f"  Ready to record: '{phrase_text}' (id={label_id})")
        print(f"  You will record {INSTANCES_PER_PHRASE} instances.")
        print(f"  Press ENTER when ready to start...")
        print(f"{'='*50}")
        input()

        # Run record_training_data.py with pre-filled inputs
        # We pass the label_id and phrase text via stdin
        inputs = f"{label_id}\n{phrase_text}\n"
        # After the main loop, we need to quit. The script runs until 'q' is pressed.
        # We'll let the user control this manually.
        proc = subprocess.Popen(
            [sys.executable, "record_training_data.py"],
            stdin=subprocess.PIPE,
            text=True,
            cwd=SCRIPT_DIR,
        )
        # Send label_id and phrase text
        proc.stdin.write(f"{label_id}\n")
        proc.stdin.write(f"{phrase_text}\n")
        proc.stdin.flush()

        # Wait for the recording to finish (user presses 'q')
        proc.wait()
        print(f"  Finished recording '{phrase_text}'.")


def step3_generate_csv():
    """Run generate_csv.py to create feature CSVs from new recordings."""
    print(f"\n[Step 3] Generating feature CSVs...")
    result = subprocess.run(
        [sys.executable, "generate_csv.py"],
        cwd=SCRIPT_DIR,
    )
    return result.returncode == 0


def step4_train():
    """Run train_from_csv.py to retrain the model."""
    print(f"\n[Step 4] Training model...")
    result = subprocess.run(
        [sys.executable, "train_from_csv.py"],
        cwd=SCRIPT_DIR,
    )
    return result.returncode == 0


def main():
    print("=" * 60)
    print("  RE-RECORD ALL PHRASES & RETRAIN")
    print("=" * 60)
    print()
    print("This will:")
    print("  1. Clean old training data from manifest")
    print("  2. Open webcam to record 5 phrases x 15 instances each")
    print("  3. Generate feature CSVs from new recordings")
    print("  4. Retrain the SVM model")
    print()
    print("Time estimate: ~20 minutes for recording + ~2 min for training")
    print()

    confirm = input("Continue? (y/n): ").strip().lower()
    if confirm != "y":
        print("Aborted.")
        return

    # Step 1: Clean manifest
    step1_clean_manifest()

    # Step 2: Record all phrases
    step2_record()

    # Step 3: Generate CSVs
    if not step3_generate_csv():
        print("ERROR: CSV generation failed. Check the output above.")
        return

    # Step 4: Retrain
    if not step4_train():
        print("ERROR: Training failed. Check the output above.")
        return

    print("\n" + "=" * 60)
    print("  DONE! Model retrained with new color training data.")
    print("  Restart the server and test live prediction.")
    print("=" * 60)


if __name__ == "__main__":
    main()
