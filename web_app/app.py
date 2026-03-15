import os
import sys
import json
import csv
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from src.prediction.predictor import predict

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "authentix-secret-2024")

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS     = os.path.join(ROOT, "datasets")
USERS_FILE   = os.path.join(ROOT, "users.json")
HISTORY_FILE = os.path.join(ROOT, "search_history.csv")

# ── Admin credentials (change these) ──────────────────────────────────────────
ADMIN_USERNAME = "akgupta"
ADMIN_PASSWORD = "its.amit"


# ── User storage ───────────────────────────────────────────────────────────────

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

USERS = load_users()


# ── Search history ─────────────────────────────────────────────────────────────

def save_search(logged_in_user, platform, searched_username, status, fake_pct, real_pct, source):
    file_exists = os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["datetime", "logged_in_user", "platform",
                             "searched_username", "status", "fake_pct", "real_pct", "data_source"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            logged_in_user, platform, searched_username,
            status, fake_pct, real_pct, source
        ])


# ── Dataset lookup ─────────────────────────────────────────────────────────────

def lookup_instagram(username):
    try:
        df = pd.read_csv(os.path.join(DATASETS, "instagram_dataset.csv"))
        df.columns = df.columns.str.strip().str.lower()
        row = df[df["username"].str.lower() == username.lower()]
        if not row.empty:
            r = row.iloc[0]
            return {
                "username":         username,
                "followers":        int(r.get("followers",       0)),
                "following":        int(r.get("following",       1)),
                "posts":            int(r.get("posts",           0)),
                "profile_pic":      int(r.get("profile_pic",     1)),
                "joined_recently":  int(r.get("joined_recently", 0)),
                "private":          int(r.get("private",         0)),
                "found_in_dataset": True
            }
    except Exception as e:
        print(f"[Lookup Error Instagram] {e}")
    return None

def lookup_facebook(username):
    try:
        df = pd.read_csv(os.path.join(DATASETS, "facebook.csv"))
        df.columns = df.columns.str.strip().str.lower()
        row = df[df["username"].str.lower() == username.lower()]
        if not row.empty:
            r = row.iloc[0]
            return {
                "username":                 username,
                "has_profile_pic":          float(r.get("has_profile_pic",          1)),
                "bio_length":               float(r.get("bio_length",               0)),
                "followers":                float(r.get("followers",                0)),
                "following":                float(r.get("following",                1)),
                "follower_following_ratio":  float(r.get("follower_following_ratio", 0)),
                "account_age_days":         float(r.get("account_age_days",        365)),
                "posts":                    float(r.get("posts",                    0)),
                "posts_per_day":            float(r.get("posts_per_day",            0)),
                "verified":                 float(r.get("verified",                 0)),
                "suspicious_links_in_bio":  float(r.get("suspicious_links_in_bio",  0)),
                "username_randomness":      float(r.get("username_randomness",      0)),
                "username_length":          float(r.get("username_length", len(username))),
                "found_in_dataset": True
            }
    except Exception as e:
        print(f"[Lookup Error Facebook] {e}")
    return None

def lookup_twitter(username):
    try:
        df = pd.read_csv(os.path.join(DATASETS, "twitter.csv"))
        row = df[df["Username"].str.lower() == username.lower()]
        if not row.empty:
            r = row.iloc[0]
            try:
                age = max(1, (datetime.now() - pd.to_datetime(r["Created At"]).to_pydatetime().replace(tzinfo=None)).days)
            except:
                age = 365
            try:
                ht = len(str(r["Hashtags"]).strip().split()) if pd.notna(r["Hashtags"]) else 0
            except:
                ht = 0
            return {
                "username":         username,
                "followers":        float(r.get("Follower Count", 0)),
                "verified":         1 if r.get("Verified") in [True, "True", 1] else 0,
                "retweet_count":    float(r.get("Retweet Count",  0)),
                "mention_count":    float(r.get("Mention Count",  0)),
                "account_age_days": float(age),
                "tweet":            str(r.get("Tweet",    "")),
                "hashtags":         str(r.get("Hashtags", "")),
                "hashtag_count":    float(ht),
                "found_in_dataset": True
            }
    except Exception as e:
        print(f"[Lookup Error Twitter] {e}")
    return None

LOOKUP_FUNCTIONS = {
    "instagram": lookup_instagram,
    "facebook":  lookup_facebook,
    "twitter":   lookup_twitter,
}


# ── Auth routes ────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "username" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("dashboard"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        data  = request.get_json()
        uname = data.get("username", "").strip()
        pwd   = data.get("password", "")
        user  = USERS.get(uname)
        if user and check_password_hash(user["password"], pwd):
            session["username"] = uname
            # Save raw password if not already stored (for existing users)
            if not user.get("raw_password"):
                USERS[uname]["raw_password"] = pwd
                save_users(USERS)
            return jsonify({"success": True})
        return jsonify({"success": False, "message": "Invalid credentials"}), 401
    return render_template("login.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        data  = request.get_json()
        uname = data.get("username", "").strip()
        email = data.get("email",    "").strip()
        pwd   = data.get("password", "")
        if not uname or not pwd or not email:
            return jsonify({"success": False, "message": "All fields required"}), 400
        if uname in USERS:
            return jsonify({"success": False, "message": "Username already taken"}), 409
        USERS[uname] = {
            "email":        email,
            "password":     generate_password_hash(pwd),
            "raw_password": pwd,
            "joined":       datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        save_users(USERS)
        session["username"] = uname
        return jsonify({"success": True})
    return render_template("signup.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))
    platform = request.args.get("platform", "instagram")
    return render_template("dashboard.html", platform=platform, user=session["username"])


# ── API ────────────────────────────────────────────────────────────────────────

@app.route("/api/quick-check", methods=["POST"])
def quick_check():
    if "username" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data     = request.get_json()
    username = data.get("username", "").strip()
    platform = data.get("platform", "instagram").lower()

    if not username:
        return jsonify({"error": "Username required"}), 400

    # Step 1 — look up in dataset
    lookup_fn = LOOKUP_FUNCTIONS.get(platform)
    profile   = lookup_fn(username) if lookup_fn else None
    source    = "dataset"

    # Step 2 — use form values or defaults
    if not profile:
        source = "manual" if any([
            data.get("followers"), data.get("following"),
            data.get("posts"),     data.get("account_age_days")
        ]) else "defaults"

        profile = {
            "username":                username,
            "followers":               float(data.get("followers",               0)),
            "following":               float(data.get("following",               1)),
            "posts":                   float(data.get("posts",                   0)),
            "profile_pic":             int(data.get("profile_pic",               1)),
            "joined_recently":         int(data.get("joined_recently",           0)),
            "private":                 int(data.get("private",                   0)),
            "has_profile_pic":         float(data.get("has_profile_pic",         1)),
            "bio_length":              float(data.get("bio_length",              0)),
            "account_age_days":        float(data.get("account_age_days",       180)),
            "verified":                float(data.get("verified",                0)),
            "suspicious_links_in_bio": float(data.get("suspicious_links_in_bio", 0)),
            "username_randomness":     float(data.get("username_randomness",     0)),
            "retweet_count":           float(data.get("retweet_count",           0)),
            "mention_count":           float(data.get("mention_count",           0)),
            "hashtag_count":           float(data.get("hashtag_count",           0)),
            "hashtags":                data.get("hashtags", ""),
            "tweet":                   data.get("tweet",    ""),
        }

    # Step 3 — predict
    try:
        result           = predict(platform, profile)
        result["source"] = source

        # Step 4 — save to history
        save_search(
            logged_in_user    = session["username"],
            platform          = platform,
            searched_username = username,
            status            = result.get("status",   ""),
            fake_pct          = result.get("fake_pct", 0),
            real_pct          = result.get("real_pct", 0),
            source            = source
        )
        return jsonify(result)

    except FileNotFoundError:
        return jsonify({"error": "Model not trained yet. Run: python train_models.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Admin routes ───────────────────────────────────────────────────────────────

@app.route("/admin", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        data = request.get_json()
        if data.get("username") == ADMIN_USERNAME and data.get("password") == ADMIN_PASSWORD:
            session["is_admin"] = True
            return jsonify({"success": True})
        return jsonify({"success": False, "message": "Wrong admin credentials"}), 401
    return render_template("admin_login.html")

@app.route("/admin/dashboard")
def admin_dashboard():
    if not session.get("is_admin"):
        return redirect(url_for("admin_login"))
    users   = load_users()
    history = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            reader  = csv.DictReader(f)
            history = list(reader)
    return render_template("admin_dashboard.html", users=users, history=history)

@app.route("/admin/delete-user/<username>", methods=["POST"])
def admin_delete_user(username):
    if not session.get("is_admin"):
        return jsonify({"error": "Unauthorized"}), 401
    users = load_users()
    if username in users:
        del users[username]
        save_users(users)
        return jsonify({"success": True})
    return jsonify({"error": "User not found"}), 404

@app.route("/admin/clear-history", methods=["POST"])
def admin_clear_history():
    if not session.get("is_admin"):
        return jsonify({"error": "Unauthorized"}), 401
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return jsonify({"success": True})

@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("admin_login"))


# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, port=5000)