# Silent Speech Recognition — updated project package

Package date: 2026-10-23. This remains a Flask-backed website and is installable on Android as a PWA; it is not an APK.

## Recent changes included
- PWA installation support: web manifest, standalone display, Android icons and a service worker. API/prediction requests are never cached.
- Prediction model rebuilt from the original 50 recordings plus the 100 uploaded color videos: 30 clips per phrase (150 total). Every readable video frame was lip-cropped and added to the manifest, for 16,705 training frames total. The model pools frames into six ordered time bins per clip. Live prediction processes every captured frame and asks for a full 2–3 second phrase. The previous packaged model came from archived feature CSVs for different clip IDs and only recognized 6/50 active recordings in our direct check.
- Five-fold recording-held-out validation on the 150 clips reached 88% overall accuracy. “Good morning” was correct on 27/30 held-out clips (90% recall, 96% precision); one held-out “Good morning” was still classified as “See you tomorrow.” The app displays the SVM-selected phrase without a confidence cutoff; confidence remains visible as context. The larger guide cards show real start/middle/finish mouth frames above each phrase’s instructions. Live results can differ by speaker, camera, framing, and lighting.
- The live practice panel now uses large real start/middle/finish mouth frames from the included recordings, with short phrase-specific movement cues. Sample images are cropped to emphasize the mouth and are bundled as frontend assets for online and installed PWA use.
- Dashboard and recognition usability polish: prominent Start Recognition action, improved focus/touch targets, keyboard-operable Auto Voiceover, and camera-ready status.
- Local sign-in remembers the username on that device (not the password), and its signed session lasts 30 days so returning users remain signed in across browser restarts. Browser autocomplete is enabled for username/password fields.
- Emergency assistance UI and alarm audio are included with contact selection, call and SMS actions, and optional location link support.
- `merged_project/training_report.txt` contains the current recording-level validation metrics. The archived `train_features.csv` and `test_features.csv` came from the previous model data; `train_from_csv.py` now writes separate legacy artifacts and will not overwrite the live model.
- OAuth uses Render's automatically provided public URL when `BASE_URL` is not set, and enables secure session cookies for HTTPS. Google and GitHub sign-in still require provider client IDs/secrets and matching callback URLs configured in Render and each provider console.

## Preserved
- Existing Flask API, SQLite-backed account/history/contact code, frontend design, active manifest, F12/phrases recordings, and training scripts. The model was rebuilt from those active recordings.
- The active predictor is a linear SVM over six ordered temporal bins of 1,770-dimensional per-frame HOG/geometric features (10,620 values per clip), trained from all available frames per recording. On the same five-fold recording-held-out split, overall accuracy remains 78%, and “Good morning” recall is 9/10; other phrases labeled as “Good morning” decreased from 3 to 2 compared with whole-clip averaging. This is a small validation set and does not guarantee live-camera accuracy. The package contains no CNN+LSTM code, weights, or runtime dependency.

## Privacy and omitted local files
- The real `.env`, `app_data.db` (accounts, contacts and history), cookies, virtual environment, debug recordings/logs, backup model files, editor backups, and quarantined wrong frames are omitted. `.env.example` is included. The app creates a fresh database on first run; saved contacts/history are not transferred in this zip.

## Run on Windows
Python 3.11 is recommended because the project pins MediaPipe 0.10.10:

```cmd
cd merged_project
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
python server.py
```

To rebuild the production model from the active phrase clips, run `python train_model.py` from `merged_project`. It uses recording-level cross-validation, samples up to 24 frames per clip to match live predictions, then writes `lipreading_model.pkl` and `training_report.txt`. `train_features.csv` and `test_features.csv` are archived data from the previous model; `train_from_csv.py` writes separate legacy artifacts and does not replace the production model.

The website runs at `http://127.0.0.1:5000`. For Android installation, open the public HTTPS site in Chrome and choose **Install app** from the menu. Keep Flask and the HTTPS tunnel/host running: predictions require the backend online, and camera/location need a secure HTTPS origin on the phone. A stable HTTPS domain is needed for a lasting installation; changing tunnel URLs may require reinstalling. OAuth providers require credentials and matching redirect URLs in `.env`.

An APK and physical Android installation test are not included.
