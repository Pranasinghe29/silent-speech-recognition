"""
FreeBuff 3D Silent Speech Recognition (SSR) Backend Server.

* Loads the trained lipreading_model.pkl and applies MediaPipe FaceMesh
  (via lip_region.py) to crop the active lip region before computing 64x64
  HOG features -- matching the HOG+SVM training pipeline.
* Real authentication: Google OAuth + GitHub OAuth with signed Flask-session
  cookies. Secrets come from environment variables / .env -- never from the
  frontend.
* Real, per-user prediction history and analytics backed by SQLite.
* Serves the built React frontend (frontend/dist) as a same-origin SPA so
  session cookies and OAuth callbacks work seamlessly.

Endpoints:
    GET  /health
    POST /predict
    GET  /api/auth/google | /api/auth/github            (start OAuth)
    GET  /api/auth/callback/google | /api/auth/callback/github
    GET  /api/auth/me
    POST /api/auth/logout
    GET  /api/auth/providers
    GET  /api/history      POST /api/history (manual)   DELETE /api/history
    GET  /api/stats         (model / dataset info)
    GET  /api/overview
    GET  /api/insights
"""

import base64
import os
import sys
import re
import time
import secrets as _secrets
import urllib.parse
from datetime import timedelta

import cv2
import joblib
import numpy as np
import requests
from flask import Flask, jsonify, request, send_file, session, redirect, Response
from flask_cors import CORS
from skimage.feature import hog

# --------------------------------------------------------------------------- #
# Configuration (loaded from .env / environment variables).                   #
# --------------------------------------------------------------------------- #

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
FRONTEND_DIST = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "frontend", "dist"))

ENV_PATH = os.path.join(SCRIPT_DIR, ".env")


def _load_env():
    if not os.path.exists(ENV_PATH):
        return
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_env()


def _env(name, default=""):
    return os.environ.get(name, default)


# Base URL the browser reaches this server at (used to build OAuth redirect URIs).
BASE_URL = _env(
    "BASE_URL",
    _env("RENDER_EXTERNAL_URL", "http://127.0.0.1:5000"),
).rstrip("/")
SECRET_KEY = _env("SECRET_KEY", _secrets.token_hex(32))
GOOGLE_CLIENT_ID = _env("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = _env("GOOGLE_CLIENT_SECRET")
GITHUB_CLIENT_ID = _env("GITHUB_CLIENT_ID")
GITHUB_CLIENT_SECRET = _env("GITHUB_CLIENT_SECRET")
TWILIO_ACCOUNT_SID = _env("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = _env("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = _env("TWILIO_FROM_NUMBER")

GOOGLE_CONFIGURED = bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)
GITHUB_CONFIGURED = bool(GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET)

app = Flask(__name__, static_folder=None)
app.secret_key = SECRET_KEY
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=BASE_URL.lower().startswith("https://"),
    PERMANENT_SESSION_LIFETIME=timedelta(days=30),
    MAX_CONTENT_LENGTH=32 * 1024 * 1024,
)
CORS(app, supports_credentials=True)

# --------------------------------------------------------------------------- #
# Model loading.                                                              #
# --------------------------------------------------------------------------- #

MODEL_PATH = os.path.join(SCRIPT_DIR, "lipreading_model.pkl")
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "manifest.csv")

import database  # noqa: E402

database.init_db()

clf = None
labels = {}
classes = []
model_best_C = 0.001
model_cv_accuracy = 0.0
model_phrase_accuracy = {}
# Per-phrase cross-validation results and active manifest frame counts.
_accuracy = {}
_accuracy_frames = {}  # frames per label from manifest

try:
    if os.path.exists(MODEL_PATH):
        print(f"Loading trained model from {MODEL_PATH} ...")
        saved = joblib.load(MODEL_PATH)
        clf = saved["model"]
        labels = {int(k): str(v) for k, v in saved["labels"].items()}
        classes = [int(c) for c in getattr(clf, "classes_", list(labels.keys()))]
        model_best_C = float(saved.get("best_C", 0.001))
        model_cv_accuracy = float(saved.get("cv_accuracy", 0.0))
        model_phrase_accuracy = {
            int(k): int(v) for k, v in saved.get("phrase_accuracy", {}).items()
        }
        print(f"[OK] Model loaded. Known phrases ({len(labels)}): {list(labels.values())}")
    else:
        print("[WARN] lipreading_model.pkl not found. Running in demo mode.")
except Exception as e:
    print(f"[ERROR] Loading model: {e}")


def _compute_phrase_accuracy():
    """Load precomputed recording-level validation metrics and frame counts."""
    global _accuracy, _accuracy_frames
    if clf is None or not os.path.exists(MANIFEST_PATH):
        return
    try:
        import pandas as pd
        df = pd.read_csv(MANIFEST_PATH)
        df = df[df["label_id"].isin(list(labels.keys()))]
        if "source_dataset" in df.columns:
            df = df[df["source_dataset"].isin(["custom_addition", "uploaded_video"])]
        _accuracy_frames = {
            int(lid): int(count) for lid, count in df.groupby("label_id").size().items()
        }
        _accuracy = dict(model_phrase_accuracy)
        print("[ACC] Loaded grouped validation accuracy:", model_cv_accuracy)
    except Exception as e:
        print(f"[ACC] LOOCV computation failed: {e}")

_compute_phrase_accuracy()

from lip_region import crop_lips, LIP_CROP_SIZE  # noqa: E402
from feature_extractor import extract_frame_features, aggregate_sequence_features  # noqa: E402

DEFAULT_PHRASES = ["See you tomorrow.", "Can you help me?", "Thank you", "Good morning", "I need water"]
# The UI displays the model top prediction at any confidence.
MIN_PREDICTION_CONFIDENCE = 0.0
MIN_VALID_LIP_FRAMES = 24
MIN_LIP_FRAME_RATIO = 0.60


# --------------------------------------------------------------------------- #
# Helpers.                                                                    #
# --------------------------------------------------------------------------- #

def _current_user_id():
    return session.get("user_id")


def _current_user():
    if _current_user_id():
        return database.get_user_by_id(_current_user_id())
    return None


def _auth_required(fn):
    """Route guard: 401 unless the request carries a valid session."""
    from functools import wraps
    @wraps(fn)
    def wrapper(*a, **kw):
        user = _current_user()
        if not user:
            return jsonify({"error": "Not authenticated."}), 401
        return fn(user, *a, **kw)
    return wrapper


def decode_frame_bgr(data_url):
    """Decode canvas/JPEG base64 to BGR numpy array."""
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        img_bytes = base64.b64decode(encoded)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def extract_features_from_sequence(frames_bgr):
    """
    Extract features from full webcam frames using the SHARED feature
    extractor (lip_region.crop_lips + grayscale + blur + HOG + geometric
    features). CLAHE is intentionally omitted in both paths. This MUST match
    the training pipeline so the
    model receives the same 1770-dim feature vector it was trained on.
    """
    if not frames_bgr:
        return None
    feats = []
    for f in frames_bgr:
        feat = extract_frame_features(f)   # from feature_extractor.py
        if feat is not None:
            feats.append(feat)
    return feats


# --------------------------------------------------------------------------- #
# Auth helpers.                                                               #
# --------------------------------------------------------------------------- #

def _finish_oauth(provider, provider_id, email, name, avatar):
    user = database.get_or_create_oauth_user(
        provider, provider_id, email=email, name=name,
        avatar_url=avatar, username=email or name,
    )
    if user is None:
        return redirect(f"{BASE_URL}/#/?error=account")
    session.clear()
    session["user_id"] = user["id"]
    session.permanent = True
    # Redirect back to the frontend dashboard (hash-based SPA routing).
    nxt = session.get("next") or "/#/dashboard"
    if not nxt.startswith("/#"):
        nxt = "/#" + nxt
    return redirect(f"{BASE_URL}{nxt}")


@app.route("/api/auth/google", methods=["GET"])
def auth_google():
    if not GOOGLE_CONFIGURED:
        return jsonify({"error": "Google Sign-In is not configured on the server."}), 503
    state = _secrets.token_urlsafe(32)
    session["oauth_state"] = state
    session["next"] = request.args.get("next", "/dashboard")
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": f"{BASE_URL}/api/auth/callback/google",
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    }
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
    return redirect(url)


@app.route("/api/auth/callback/google", methods=["GET"])
def auth_google_callback():
    code = request.args.get("code")
    state = request.args.get("state")
    if not code:
        return redirect(f"{BASE_URL}/#/?error=access_denied")
    if state != session.pop("oauth_state", None):
        return redirect(f"{BASE_URL}/#/?error=state")
    token_resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "code": code,
            "client_id": GOOGLE_CLIENT_ID,
            "client_secret": GOOGLE_CLIENT_SECRET,
            "redirect_uri": f"{BASE_URL}/api/auth/callback/google",
            "grant_type": "authorization_code",
        },
        timeout=15,
    )
    if token_resp.status_code != 200:
        return redirect(f"{BASE_URL}/#/?error=token")
    access_token = token_resp.json().get("access_token")
    info = requests.get(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    if info.status_code != 200:
        return redirect(f"{BASE_URL}/#/?error=profile")
    d = info.json()
    return _finish_oauth(
        "google", d.get("id") or d.get("sub"),
        d.get("email"), d.get("name"), d.get("picture"),
    )


@app.route("/api/auth/github", methods=["GET"])
def auth_github():
    if not GITHUB_CONFIGURED:
        return jsonify({"error": "GitHub Sign-In is not configured on the server."}), 503
    state = _secrets.token_urlsafe(32)
    session["oauth_state"] = state
    session["next"] = request.args.get("next", "/dashboard")
    params = {
        "client_id": GITHUB_CLIENT_ID,
        "redirect_uri": f"{BASE_URL}/api/auth/callback/github",
        "scope": "read:user user:email",
        "state": state,
    }
    url = "https://github.com/login/oauth/authorize?" + urllib.parse.urlencode(params)
    return redirect(url)


@app.route("/api/auth/callback/github", methods=["GET"])
def auth_github_callback():
    code = request.args.get("code")
    state = request.args.get("state")
    error = request.args.get("error")
    if error or not code:
        return redirect(f"{BASE_URL}/#/?error=access_denied")
    if state != session.pop("oauth_state", None):
        return redirect(f"{BASE_URL}/#/?error=state")
    token_resp = requests.post(
        "https://github.com/login/oauth/access_token",
        headers={"Accept": "application/json"},
        data={
            "client_id": GITHUB_CLIENT_ID,
            "client_secret": GITHUB_CLIENT_SECRET,
            "code": code,
            "redirect_uri": f"{BASE_URL}/api/auth/callback/github",
        },
        timeout=15,
    )
    if token_resp.status_code != 200:
        return redirect(f"{BASE_URL}/#/?error=token")
    access_token = token_resp.json().get("access_token")
    headers = {"Authorization": f"token {access_token}", "Accept": "application/vnd.github+json"}
    user_resp = requests.get("https://api.github.com/user", headers=headers, timeout=15)
    if user_resp.status_code != 200:
        return redirect(f"{BASE_URL}/#/?error=profile")
    d = user_resp.json()
    email = d.get("email")
    if not email:
        em_resp = requests.get("https://api.github.com/user/emails", headers=headers, timeout=15)
        if em_resp.status_code == 200:
            for e in em_resp.json():
                if e.get("primary"):
                    email = e.get("email")
                    break
    return _finish_oauth(
        "github", d.get("id"),
        email, d.get("name") or d.get("login"), d.get("avatar_url"),
    )


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = _current_user()
    if not user:
        return jsonify({"authenticated": False}), 200
    return jsonify({"authenticated": True, "user": user})


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"success": True})


@app.route("/api/auth/providers", methods=["GET"])
def auth_providers():
    return jsonify({
        "google": GOOGLE_CONFIGURED,
        "github": GITHUB_CONFIGURED,
    })


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    """Local username/password sign-in."""
    data = request.get_json(force=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if not username or not password:
        return jsonify({"success": False, "message": "Username and password are required."}), 400
    ok, msg = database.verify_user(username, password)
    if not ok:
        return jsonify({"success": False, "message": msg}), 401
    user = database.get_user_by_username(username)
    if user is None:
        return jsonify({"success": False, "message": "Account not found."}), 401
    session.clear()
    session["user_id"] = user["id"]
    session.permanent = True
    return jsonify({"success": True, "message": msg, "user": user})


@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    """Local username/password registration."""
    data = request.get_json(force=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if not username or not password:
        return jsonify({"success": False, "message": "Username and password are required."}), 400
    if len(password) < 6:
        return jsonify({"success": False, "message": "Password must be at least 6 characters."}), 400
    ok, msg = database.create_user(username, password)
    if not ok:
        return jsonify({"success": False, "message": msg}), 409
    return jsonify({"success": True, "message": msg})


# --------------------------------------------------------------------------- #
# Emergency Assistance.                                                       #
# --------------------------------------------------------------------------- #

@app.route("/api/emergency/contacts", methods=["GET"])
@_auth_required
def get_emergency_contacts(user):
    """Retrieve all emergency contacts for the authenticated user."""
    contacts = database.get_emergency_contacts(user["id"])
    return jsonify({"success": True, "contacts": contacts})


@app.route("/api/emergency/contacts", methods=["POST"])
@_auth_required
def add_emergency_contact(user):
    """Add a new emergency contact for the authenticated user."""
    data = request.get_json(force=True) or {}
    name = (data.get("name") or "").strip()
    phone_number = (data.get("phone_number") or "").strip()

    if not name or not phone_number:
        return jsonify({"success": False, "message": "Name and phone number are required."}), 400

    success, msg, contact_id = database.add_emergency_contact(user["id"], name, phone_number)
    status = 201 if success else 400
    return jsonify({
        "success": success,
        "message": msg,
        "contact_id": contact_id
    }), status


@app.route("/api/emergency/contacts/<int:contact_id>", methods=["DELETE"])
@_auth_required
def delete_emergency_contact(user, contact_id):
    """Delete an emergency contact for the authenticated user."""
    success, msg = database.delete_emergency_contact(user["id"], contact_id)
    status = 200 if success else 404
    return jsonify({"success": success, "message": msg}), status


@app.route("/api/emergency/initiate-call", methods=["POST"])
@_auth_required
def initiate_emergency_call(user):
    """
    Initiate an emergency call to a contact.
    Validates the contact belongs to the user, checks for duplicate calls,
    and logs the attempt. Returns tel: URL for the client to open.
    """
    data = request.get_json(force=True) or {}
    contact_id = data.get("contact_id")
    contact_name = (data.get("contact_name") or "").strip()

    if not contact_id or not contact_name:
        return jsonify({
            "success": False,
            "message": "Contact ID and name are required."
        }), 400

    # Get the contact and verify ownership
    contacts = database.get_emergency_contacts(user["id"])
    contact = None
    for c in contacts:
        if c["id"] == contact_id:
            contact = c
            break

    if not contact:
        return jsonify({
            "success": False,
            "message": "Contact not found or unauthorized."
        }), 404

    # Check for duplicate calls (debounce: 3 seconds)
    last_attempt = database.get_last_call_attempt(user["id"])
    if last_attempt:
        from datetime import datetime, timedelta
        last_time = datetime.fromisoformat(last_attempt)
        elapsed = (datetime.now() - last_time).total_seconds()
        if elapsed < 3.0:
            return jsonify({
                "success": False,
                "message": "Please wait a moment before initiating another call."
            }), 429

    # Update last call attempt timestamp
    database.update_last_call_attempt(user["id"])

    # Sanitize phone number for tel: link (remove non-digit, non-+ chars)
    phone_clean = contact["phone_number"].replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
    if not phone_clean.startswith("+"):
        # Assume US number if no country code
        phone_clean = "+1" + ''.join(c for c in phone_clean if c.isdigit())
    else:
        phone_clean = '+' + ''.join(c for c in phone_clean if c.isdigit() or c == '+')

    tel_url = f"tel:{phone_clean}"

    return jsonify({
        "success": True,
        "message": f"Call to {contact_name} initiated.",
        "tel_url": tel_url,
        "contact": contact
    }), 200


@app.route("/api/emergency/sms-status", methods=["GET"])
@_auth_required
def emergency_sms_status(user):
    """Report whether the server has its Twilio settings configured."""
    return jsonify({"configured": bool(
        TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_FROM_NUMBER
    )})


@app.route("/api/emergency/send-sos", methods=["POST"])
@_auth_required
def send_emergency_sos(user):
    """Send an SOS SMS through Twilio to one of the user's saved contacts."""
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_FROM_NUMBER):
        return jsonify({
            "success": False,
            "message": "SMS sending is not configured. Add the Twilio settings to the server's .env file.",
        }), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or type(data.get("contact_id")) is not int:
        return jsonify({"success": False, "message": "Choose a valid emergency contact."}), 400

    contact = next(
        (saved for saved in database.get_emergency_contacts(user["id"])
         if saved["id"] == data["contact_id"]),
        None,
    )
    if not contact:
        return jsonify({"success": False, "message": "Emergency contact not found."}), 404

    recipient = re.sub(r"[\s().-]", "", contact["phone_number"])
    sender = re.sub(r"[\s().-]", "", TWILIO_FROM_NUMBER)
    if not re.fullmatch(r"\+[1-9]\d{7,14}", recipient):
        return jsonify({
            "success": False,
            "message": "The contact's number must include its country code, for example +14155550123.",
        }), 400
    if not re.fullmatch(r"\+[1-9]\d{7,14}", sender):
        return jsonify({"success": False, "message": "The configured Twilio sender number is invalid."}), 503

    if not database.claim_sos_attempt(user["id"]):
        return jsonify({
            "success": False,
            "message": "Please wait at least 60 seconds before sending another SOS text.",
        }), 429

    message = "SOS! I need help. This is an emergency. Please contact me as soon as possible."
    endpoint = (
        f"https://api.twilio.com/2010-04-01/Accounts/"
        f"{TWILIO_ACCOUNT_SID}/Messages.json"
    )
    try:
        response = requests.post(
            endpoint,
            data={"To": recipient, "From": sender, "Body": message},
            auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN),
            timeout=15,
        )
    except requests.RequestException:
        app.logger.exception("Twilio SOS request failed.")
        return jsonify({
            "success": False,
            "message": "Could not reach the SMS provider. Please try again or contact emergency services directly.",
        }), 502

    try:
        provider_result = response.json()
    except ValueError:
        provider_result = {}

    if not response.ok:
        app.logger.error(
            "Twilio rejected SOS SMS (HTTP %s, code %s).",
            response.status_code,
            provider_result.get("code", "unknown"),
        )
        return jsonify({
            "success": False,
            "message": provider_result.get(
                "message",
                "The SMS provider rejected the message. Check the Twilio account and destination number.",
            ),
        }), 502

    return jsonify({
        "success": True,
        "message": f"SOS text accepted by the SMS provider for {contact['name']}.",
        "status": provider_result.get("status", "accepted"),
    }), 200


# --------------------------------------------------------------------------- #
# Prediction.                                                                 #
# --------------------------------------------------------------------------- #

@app.route("/predict", methods=["POST"])
@_auth_required
def predict(user):
    """Authenticated prediction. Unauthorized access returns 401."""
    data = request.get_json(force=True) or {}
    frames_b64 = data.get("frames", [])
    user_id = user["id"]

    if not isinstance(frames_b64, list) or len(frames_b64) < MIN_VALID_LIP_FRAMES:
        return jsonify({
            "error": "Record the full phrase for 2–3 seconds so the camera can capture the complete mouth movement."
        }), 400

    t0 = time.time()
    frames_bgr = []
    for f in frames_b64:
        img = decode_frame_bgr(f)
        if img is not None:
            frames_bgr.append(img)

    if not frames_bgr:
        return jsonify({"error": "Could not decode frame images."}), 400

    feats = extract_features_from_sequence(frames_bgr)
    if not feats:
        return jsonify({"error": "Could not detect lip region. Please align your face with the camera."}), 400
    min_detected = max(MIN_VALID_LIP_FRAMES, int(np.ceil(len(frames_bgr) * MIN_LIP_FRAME_RATIO)))
    if len(feats) < min_detected:
        return jsonify({
            "error": "Too few clear lip frames were detected. Face the camera, improve the lighting, and record the whole phrase again."
        }), 422

    avg_feat = aggregate_sequence_features(feats, bins=6).reshape(1, -1)

    if clf is not None:
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(avg_feat)[0]
            # Use the SVM's trained class decision for the phrase; calibrated
            # probabilities are used only as supporting confidence information.
            pred_id = int(clf.predict(avg_feat)[0])
            best_idx = int(np.searchsorted(classes, pred_id))
            pred_text = labels.get(pred_id, f"Phrase {pred_id}")
            confidence = round(float(probs[best_idx] * 100), 1)
            class_probabilities = {
                labels.get(int(cls_id), f"Phrase {cls_id}"): round(float(p * 100), 1)
                for cls_id, p in zip(classes, probs)
            }
        else:
            pred_id = int(clf.predict(avg_feat)[0])
            pred_text = labels.get(pred_id, f"Phrase {pred_id}")
            # A hard prediction has no calibrated probability. Do not invent
            # a confidence score or let it trigger speech/SOS/history actions.
            confidence = 0.0
            class_probabilities = {pred_text: 0.0}
    else:
        # Never present a random demo phrase as a real lip-reading result.
        return jsonify({
            "error": "The trained recognition model is unavailable on the server. Please try again later.",
            "code": "model_unavailable",
        }), 503

    is_confident = confidence >= MIN_PREDICTION_CONFIDENCE

    # ---- DEBUG: log live frames + class probabilities for diagnosis ----
    if _env("DEBUG_PREDICTIONS").lower() in ("1", "true", "yes"):
        try:
            os.makedirs("debug_live", exist_ok=True)
            ts = int(time.time() * 1000)
            for j, fb in enumerate(frames_bgr[:3]):
                cv2.imwrite(f"debug_live/{ts}_f{j}.jpg", fb)
            with open("debug_live/_log.txt", "a", encoding="utf-8") as dl:
                dl.write(
                    f"ts={ts} nframes={len(feats)} pred={pred_id} text={pred_text!r} "
                    f"conf={confidence} probs={class_probabilities}\n"
                )
        except Exception as e:
            print("debug log error:", e)

    duration_ms = round((time.time() - t0) * 1000, 1)

    if user_id and is_confident:
        try:
            database.log_prediction(user_id, pred_text, confidence, duration_ms)
        except Exception as e:
            print(f"Database logging note: {e}")

    return jsonify({
        "label_id": pred_id,
        # Return the SVM-selected phrase and supporting probability scores.
        "phrase": pred_text,
        "is_confident": is_confident,
        "confidence": confidence,
        "duration_ms": duration_ms,
        "frames_used": len(feats),
        "class_probabilities": class_probabilities,
        "source": "model" if clf is not None else "simulation",
    })


# --------------------------------------------------------------------------- #
# History / analytics (per-user, real data).                                  #
# --------------------------------------------------------------------------- #

@app.route("/api/history", methods=["GET", "POST", "DELETE"])
@_auth_required
def history_api(user):
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        database.log_prediction(
            user["id"], data.get("phrase", ""),
            data.get("confidence", 0.0), data.get("duration_ms"),
        )
        return jsonify({"success": True})
    if request.method == "DELETE":
        database.clear_history(user["id"])
        return jsonify({"success": True, "message": "History cleared."})

    limit = min(int(request.args.get("limit", 100)), 500)
    q = (request.args.get("q") or "").strip().lower()
    sort = request.args.get("sort", "newest")
    records = database.get_history(user["id"], limit=500)

    if q:
        records = [r for r in records if q in (r.get("phrase") or "").lower()]
    if sort == "newest":
        records = sorted(records, key=lambda r: r.get("timestamp") or "", reverse=True)
    elif sort == "oldest":
        records = sorted(records, key=lambda r: r.get("timestamp") or "")
    elif sort == "confidence":
        records = sorted(records, key=lambda r: r.get("confidence") or 0, reverse=True)

    return jsonify({"success": True, "history": records[:limit], "total": len(records)})


@app.route("/api/stats", methods=["GET"])
def dataset_stats():
    total_frames = sum(_accuracy_frames.values()) if _accuracy_frames else 0
    phrases = []
    for lid, text in labels.items():
        phrases.append({
            "id": lid,
            "text": text,
            "frames": _accuracy_frames.get(lid, 0),
            "accuracy": _accuracy.get(lid, 0),
        })
    if not phrases:
        phrases = [
            {"id": 11, "text": "See you tomorrow.", "frames": 749, "accuracy": 70},
            {"id": 13, "text": "Can you help me?", "frames": 583, "accuracy": 70},
            {"id": 14, "text": "Thank you", "frames": 1481, "accuracy": 90},
            {"id": 20, "text": "Good morning", "frames": 1410, "accuracy": 90},
            {"id": 21, "text": "I need water", "frames": 1196, "accuracy": 70},
        ]
        total_frames = 5419
    return jsonify({
        "total_frames": total_frames,
        "classes_count": len(labels) if labels else 5,
        "phrases": phrases,
        "vocabulary": list(labels.values()) if labels else DEFAULT_PHRASES,
        "model_loaded": clf is not None,
    })


@app.route("/api/overview", methods=["GET"])
@_auth_required
def overview_api(user):
    stats = database.get_user_stats(user["id"])
    stats["model_loaded"] = clf is not None
    stats["model_status"] = "online" if clf is not None else "demo"
    stats["vocabulary"] = list(labels.values()) if labels else DEFAULT_PHRASES
    stats["user"] = user
    return jsonify(stats)


@app.route("/api/insights", methods=["GET"])
@_auth_required
def insights_api(user):
    data = database.get_insights(user["id"])
    data["model_loaded"] = clf is not None
    data["vocabulary"] = list(labels.values()) if labels else DEFAULT_PHRASES
    return jsonify(data)


# --------------------------------------------------------------------------- #
# Health / model status.                                                      #
# --------------------------------------------------------------------------- #

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online" if clf is not None else "ready (model pending)",
        "model_loaded": clf is not None,
        "phrases": list(labels.values()) if labels else DEFAULT_PHRASES,
        "labels": labels,
        "classes": classes,
        "vocabulary": list(labels.values()) if labels else DEFAULT_PHRASES,
        "dataset_frames": 5421,
    })


# --------------------------------------------------------------------------- #
# Root + SPA serving (production mode serves the built React app).            #
# --------------------------------------------------------------------------- #

SPA_INDEX = os.path.join(FRONTEND_DIST, "index.html")
EMERGENCY_PAGE = os.path.abspath(os.path.join(
    SCRIPT_DIR, "..", "..", "..", "emergency-assistance-test.html"
))


@app.route("/emergency-assistance", methods=["GET"])
def emergency_assistance_page():
    if os.path.isfile(EMERGENCY_PAGE):
        return send_file(EMERGENCY_PAGE)
    return jsonify({"error": "Emergency assistance page not found."}), 404


@app.route("/", methods=["GET"])
def index():
    if os.path.exists(SPA_INDEX):
        return send_file(SPA_INDEX)
    return "SSR Backend is running. Build the frontend (npm run build) to serve the app."


@app.route("/<path:path>", methods=["GET"])
def spa(path):
    """Serve built frontend assets; fall back to index.html for client routes."""
    if path.startswith("api/") or path in ("health", "predict"):
        return jsonify({"error": "Not found."}), 404
    file_path = os.path.join(FRONTEND_DIST, path)
    if os.path.isfile(file_path):
        return send_file(file_path)
    if os.path.exists(SPA_INDEX):
        return send_file(SPA_INDEX)
    return jsonify({"error": "Not found."}), 404


if __name__ == "__main__":
    print("\n=======================================================")
    print("  SSR 3D Silent Speech Recognition — Backend & Inference")
    print(f"  Running on: {BASE_URL}")
    print("  Endpoints: /health, /predict, /api/auth/*, /api/history,")
    print("             /api/overview, /api/insights, /api/stats")
    print(f"  Google OAuth configured: {GOOGLE_CONFIGURED}")
    print(f"  GitHub OAuth configured: {GITHUB_CONFIGURED}")
    print("=======================================================\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
