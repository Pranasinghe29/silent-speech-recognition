"""
User accounts, OAuth identities and prediction-history storage using a local
SQLite database (a single file, no separate database server needed).

Supports three authentication providers:
  * google  - Google OAuth  (email, name, picture)
  * github  - GitHub OAuth  (email, name, avatar)
  * local   - legacy username/password accounts (kept for backward
              compatibility with the original SSR app)

Passwords are never stored in plain text -- they're hashed with a random
salt per user (PBKDF2, via Python's built-in hashlib, no extra install
needed). OAuth users carry no local password.
"""

import sqlite3
import hashlib
import os
import secrets
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_data.db")


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL DEFAULT 'local',
            provider_id TEXT,
            username TEXT UNIQUE NOT NULL,
            email TEXT,
            name TEXT,
            avatar_url TEXT,
            salt TEXT,
            password_hash TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT NOT NULL,
            phrase TEXT NOT NULL,
            confidence REAL,
            duration_ms REAL,
            timestamp TEXT NOT NULL
        )
    """)
    # Lightweight migrations for databases created by the original app.
    _migrate(conn)
    conn.commit()
    conn.close()


def _migrate(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
    if "user_id" not in cols:
        conn.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")
    if "duration_ms" not in cols:
        conn.execute("ALTER TABLE predictions ADD COLUMN duration_ms REAL")
    ucols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
    for col, ddl in {
        "provider": "ALTER TABLE users ADD COLUMN provider TEXT NOT NULL DEFAULT 'local'",
        "provider_id": "ALTER TABLE users ADD COLUMN provider_id TEXT",
        "email": "ALTER TABLE users ADD COLUMN email TEXT",
        "name": "ALTER TABLE users ADD COLUMN name TEXT",
        "avatar_url": "ALTER TABLE users ADD COLUMN avatar_url TEXT",
        "last_call_attempt": "ALTER TABLE users ADD COLUMN last_call_attempt TEXT",
        "last_sos_attempt": "ALTER TABLE users ADD COLUMN last_sos_attempt TEXT",
    }.items():
        if col not in ucols:
            conn.execute(ddl)

    # Emergency contacts table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS emergency_contacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            phone_number TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)


def _hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 100_000
    ).hex()


# --------------------------------------------------------------------------- #
# Local (username/password) accounts -- retained from the original app.       #
# --------------------------------------------------------------------------- #

def create_user(username, password):
    """Returns (success: bool, message: str).  Local provider account."""
    if not username or not password:
        return False, "Username and password cannot be empty."

    conn = _connect()
    existing = conn.execute(
        "SELECT id FROM users WHERE username = ? COLLATE NOCASE", (username,)
    ).fetchone()
    if existing:
        conn.close()
        return False, "That username is already taken."

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    conn.execute(
        "INSERT INTO users (provider, username, salt, password_hash, created_at) "
        "VALUES ('local', ?, ?, ?, ?)",
        (username, salt, pw_hash, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return True, "Account created successfully."


def verify_user(username, password):
    """Returns (success: bool, message: str).  Local provider account.

    Usernames are matched case-insensitively so a user who signs in with
    different capitalization still reaches the account they created.
    """
    conn = _connect()
    row = conn.execute(
        "SELECT salt, password_hash FROM users WHERE username = ? COLLATE NOCASE",
        (username,),
    ).fetchone()
    conn.close()

    if row is None:
        return False, "No account found with that username."

    computed = _hash_password(password, row["salt"])
    if computed == row["password_hash"]:
        return True, "Login successful."
    return False, "Incorrect password."


# --------------------------------------------------------------------------- #
# OAuth accounts (Google / GitHub).                                           #
# --------------------------------------------------------------------------- #

def get_or_create_oauth_user(provider, provider_id, email=None, name=None,
                             avatar_url=None, username=None):
    """
    Find an existing OAuth user by (provider, provider_id) or create one.

    Returns a dict of the user row (with sensitive fields stripped) or None
    on failure.
    """
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM users WHERE provider = ? AND provider_id = ?",
        (provider, str(provider_id)),
    ).fetchone()

    if row is None:
        base = (username or email or name or "").strip() or f"{provider}-{provider_id}"
        candidate = base
        n = 1
        while conn.execute("SELECT id FROM users WHERE username = ? COLLATE NOCASE",
                           (candidate,)).fetchone() is not None:
            candidate = f"{base}{n}"
            n += 1
        cur = conn.execute(
            "INSERT INTO users (provider, provider_id, username, email, name, "
            "avatar_url, salt, password_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, '', '', ?)",
            (provider, str(provider_id), candidate, email or "", name or "",
             avatar_url or "", datetime.now().isoformat()),
        )
        user_id = cur.lastrowid
    else:
        user_id = row["id"]
        # Refresh profile details on each sign-in.
        conn.execute(
            "UPDATE users SET email = COALESCE(?, email), name = COALESCE(?, name), "
            "avatar_url = COALESCE(?, avatar_url) WHERE id = ?",
            (email or "", name or "", avatar_url or "", user_id),
        )

    conn.commit()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return _public_user(row)


def get_user_by_id(user_id):
    conn = _connect()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return _public_user(row) if row else None


def get_user_by_username(username):
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username,)
    ).fetchone()
    conn.close()
    return _public_user(row) if row else None


def _public_user(row):
    return {
        "id": row["id"],
        "provider": row["provider"],
        "provider_id": row["provider_id"],
        "username": row["username"],
        "email": row["email"],
        "name": row["name"] or row["username"],
        "avatar_url": row["avatar_url"],
        "created_at": row["created_at"],
    }


# --------------------------------------------------------------------------- #
# Predictions / history.                                                      #
# --------------------------------------------------------------------------- #

def log_prediction(user_id, phrase, confidence, duration_ms=None):
    conn = _connect()
    row = conn.execute(
        "SELECT username FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    name = row["username"] if row else "guest"
    conn.execute(
        "INSERT INTO predictions (user_id, username, phrase, confidence, "
        "duration_ms, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, name, phrase, confidence, duration_ms,
         datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def get_history(user_id, limit=100):
    conn = _connect()
    rows = conn.execute(
        "SELECT id, phrase, confidence, duration_ms, timestamp FROM predictions "
        "WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["timestamp"] = _fmt_ts(d["timestamp"])
        out.append(d)
    return out


def clear_history(user_id):
    conn = _connect()
    conn.execute("DELETE FROM predictions WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def get_user_stats(user_id):
    """Aggregate real stats for a single authenticated user."""
    conn = _connect()
    row = conn.execute(
        "SELECT COUNT(*) AS total, AVG(confidence) AS avg_conf, "
        "MAX(timestamp) AS last_ts, "
        "SUM(CASE WHEN duration_ms IS NOT NULL THEN 1 ELSE 0 END) AS sessions "
        "FROM predictions WHERE user_id = ?",
        (user_id,),
    ).fetchone()

    recent = conn.execute(
        "SELECT phrase, confidence, duration_ms, timestamp FROM predictions "
        "WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,),
    ).fetchone()

    today = conn.execute(
        "SELECT COUNT(*) AS c FROM predictions WHERE user_id = ? "
        "AND timestamp >= date('now')", (user_id,),
    ).fetchone()
    conn.close()

    return {
        "total_predictions": row["total"] or 0,
        "sessions": row["sessions"] or 0,
        "avg_confidence": round(row["avg_conf"], 1) if row["avg_conf"] is not None else 0.0,
        "last_timestamp": _fmt_ts(row["last_ts"]) if row["last_ts"] else None,
        "today": today["c"] or 0,
        "recent": _row_basic(recent),
    }


def get_insights(user_id):
    """Time-series breakdown for charts, built from real prediction records."""
    conn = _connect()
    rows = conn.execute(
        "SELECT phrase, confidence, duration_ms, timestamp FROM predictions "
        "WHERE user_id = ? ORDER BY id ASC", (user_id,),
    ).fetchall()
    conn.close()

    by_phrase = {}
    series = []
    for r in rows:
        ts = _fmt_ts(r["timestamp"])
        series.append({
            "ts": ts,
            "phrase": r["phrase"],
            "confidence": r["confidence"],
        })
        by_phrase[r["phrase"]] = by_phrase.get(r["phrase"], 0) + 1

    conf_by_phrase = {}
    for r in rows:
        conf_by_phrase[r["phrase"]] = conf_by_phrase.get(r["phrase"], r["confidence"])

    phrase_dist = [
        {"phrase": p, "count": c}
        for p, c in sorted(by_phrase.items(), key=lambda kv: -kv[1])
    ]
    # Average confidence per phrase (label with available data).
    per_label = []
    seen = {}
    for r in rows:
        if r["phrase"] not in seen:
            seen[r["phrase"]] = r["confidence"]
    per_label = [{"phrase": p, "confidence": c} for p, c in seen.items()]

    return {
        "series": series[-200:],          # recent confidence trend
        "phrase_distribution": phrase_dist,
        "avg_confidence_by_phrase": per_label,
        "avg_processing_ms": round(
            sum((r["duration_ms"] or 0) for r in rows) / len(rows), 1
        ) if rows else 0.0,
        "sample_count": len(rows),
    }


def _fmt_ts(value):
    if not value:
        return None
    try:
        from datetime import datetime as _dt
        return _dt.fromisoformat(str(value)).strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        return str(value)


def _row_basic(row):
    if row is None:
        return None
    return {
        "phrase": row["phrase"],
        "confidence": row["confidence"],
        "duration_ms": row["duration_ms"],
        "timestamp": _fmt_ts(row["timestamp"]),
    }


# --------------------------------------------------------------------------- #
# Emergency Contacts Management                                              #
# --------------------------------------------------------------------------- #

def add_emergency_contact(user_id, name, phone_number):
    """Add an emergency contact for the user. Returns (success, message, contact_id)."""
    if not name or not phone_number:
        return False, "Name and phone number are required.", None

    # Validate phone format (basic: contains digits, reasonable length)
    phone_digits = ''.join(c for c in phone_number if c.isdigit())
    if len(phone_digits) < 7:
        return False, "Phone number must have at least 7 digits.", None

    conn = _connect()
    try:
        cur = conn.execute(
            "INSERT INTO emergency_contacts (user_id, name, phone_number, created_at) "
            "VALUES (?, ?, ?, ?)",
            (user_id, name.strip(), phone_number.strip(), datetime.now().isoformat()),
        )
        contact_id = cur.lastrowid
        conn.commit()
        return True, "Contact added successfully.", contact_id
    except Exception as e:
        return False, f"Error adding contact: {str(e)}", None
    finally:
        conn.close()


def get_emergency_contacts(user_id):
    """Retrieve all emergency contacts for the user."""
    conn = _connect()
    rows = conn.execute(
        "SELECT id, name, phone_number, created_at FROM emergency_contacts "
        "WHERE user_id = ? ORDER BY created_at ASC",
        (user_id,),
    ).fetchall()
    conn.close()

    contacts = []
    for r in rows:
        contacts.append({
            "id": r["id"],
            "name": r["name"],
            "phone_number": r["phone_number"],
            "created_at": _fmt_ts(r["created_at"]),
        })
    return contacts


def delete_emergency_contact(user_id, contact_id):
    """Delete an emergency contact. Returns (success, message)."""
    conn = _connect()
    try:
        # Verify ownership
        row = conn.execute(
            "SELECT user_id FROM emergency_contacts WHERE id = ?", (contact_id,)
        ).fetchone()
        if not row or row["user_id"] != user_id:
            return False, "Contact not found or you don't have permission."

        conn.execute("DELETE FROM emergency_contacts WHERE id = ?", (contact_id,))
        conn.commit()
        return True, "Contact deleted successfully."
    except Exception as e:
        return False, f"Error deleting contact: {str(e)}"
    finally:
        conn.close()


def update_last_call_attempt(user_id):
    """Update the last call attempt timestamp for the user."""
    conn = _connect()
    try:
        conn.execute(
            "UPDATE users SET last_call_attempt = ? WHERE id = ?",
            (datetime.now().isoformat(), user_id),
        )
        conn.commit()
    except Exception as e:
        print(f"Error updating last_call_attempt: {e}")
    finally:
        conn.close()


def claim_sos_attempt(user_id, cooldown_seconds=60):
    """Reserve an SOS send slot, enforcing a per-user cooldown atomically."""
    from datetime import timedelta

    now = datetime.now()
    threshold = (now - timedelta(seconds=cooldown_seconds)).isoformat()
    conn = _connect()
    try:
        cur = conn.execute(
            "UPDATE users SET last_sos_attempt = ? "
            "WHERE id = ? AND (last_sos_attempt IS NULL OR last_sos_attempt <= ?)",
            (now.isoformat(), user_id, threshold),
        )
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


def get_last_call_attempt(user_id):
    """Get the last call attempt timestamp for the user."""
    conn = _connect()
    row = conn.execute(
        "SELECT last_call_attempt FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    conn.close()

    if row and row["last_call_attempt"]:
        return row["last_call_attempt"]
    return None
