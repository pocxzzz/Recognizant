import os
import uuid
from flask import Flask, request, jsonify, session, send_from_directory
from urllib.parse import quote

from config import UPLOADS_DIR, SAMPLES_PER_USER, DATASET_DIR
from database import excel_db
from auth import face_auth
from auth.password_auth import hash_password, verify_password
from vision.similarity_search import find_similar, reload_index
from vision.captioning import describe_image

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.secret_key = "recognizant-dev-secret-change-me"

excel_db.init_db()


# ---------------------------------------------------------------------------
# Frontend page routes
# ---------------------------------------------------------------------------

@app.route("/")
def root():
    return send_from_directory(FRONTEND_DIR, "login.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


# ---------------------------------------------------------------------------
# Auth: signup
# ---------------------------------------------------------------------------

@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json(force=True)
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    frames = data.get("face_frames") or []  # list of base64 data-url strings

    if not username or not password:
        return jsonify({"ok": False, "error": "Username and password are required."}), 400
    if excel_db.username_exists(username):
        return jsonify({"ok": False, "error": "Username already exists."}), 400
    if len(frames) < 5:
        return jsonify({"ok": False, "error": "Please capture at least 5 face frames."}), 400

    face_label = excel_db.next_face_label()
    saved = face_auth.save_face_samples(username, face_label, frames[:SAMPLES_PER_USER])
    if saved < 5:
        return jsonify({"ok": False, "error": "Could not detect a clear face in enough frames. Try again with better lighting."}), 400

    trained = face_auth.train_model()
    if not trained:
        return jsonify({"ok": False, "error": "Face model training failed."}), 500

    excel_db.add_user(username, hash_password(password), face_label)
    return jsonify({"ok": True, "message": "Signup successful. You can now log in."})


# ---------------------------------------------------------------------------
# Auth: login (password or face)
# ---------------------------------------------------------------------------

@app.route("/api/login/password", methods=["POST"])
def login_password():
    data = request.get_json(force=True)
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    user = excel_db.get_user(username)
    if not user or not verify_password(password, user["password_hash"]):
        return jsonify({"ok": False, "error": "Invalid username or password."}), 401

    session["username"] = username
    return jsonify({"ok": True, "username": username})


@app.route("/api/login/face", methods=["POST"])
def login_face():
    data = request.get_json(force=True)
    frame = data.get("face_frame")
    if not frame:
        return jsonify({"ok": False, "error": "No face frame received."}), 400

    label, confidence = face_auth.recognize_face(frame)
    if label is None:
        return jsonify({"ok": False, "error": "Face not recognized. Try again or use password login."}), 401

    user = excel_db.get_user_by_face_label(label)
    if not user:
        return jsonify({"ok": False, "error": "Face matched no known account."}), 401

    session["username"] = user["username"]
    return jsonify({"ok": True, "username": user["username"], "confidence": confidence})


@app.route("/api/logout", methods=["POST"])
def logout():
    session.pop("username", None)
    return jsonify({"ok": True})


@app.route("/api/session", methods=["GET"])
def get_session():
    return jsonify({"username": session.get("username")})


# ---------------------------------------------------------------------------
# Main interface: scan + similarity search
# ---------------------------------------------------------------------------

@app.route("/api/scan", methods=["POST"])
def scan():
    if "username" not in session:
        return jsonify({"ok": False, "error": "Not logged in."}), 401

    file = request.files.get("image")
    if not file:
        return jsonify({"ok": False, "error": "No image uploaded."}), 400

    filename = f"{uuid.uuid4().hex}_{file.filename}"
    save_path = os.path.join(UPLOADS_DIR, filename)
    file.save(save_path)

    matches = find_similar(save_path)
    matches_out = [
        {
            "url": f"/api/dataset_image?path={quote(m['path'])}",
            "category": m["category"],
            "score": round(m["score"], 3),
        }
        for m in matches
    ]

    return jsonify({
        "ok": True,
        "uploaded_image_url": f"/api/uploaded_image?path={save_path}",
        "image_path": save_path,
        "matches": matches_out,
    })


@app.route("/api/uploaded_image")
def uploaded_image():
    path = request.args.get("path")
    if not path or not os.path.abspath(path).startswith(UPLOADS_DIR):
        return "Invalid path", 400
    return send_from_directory(os.path.dirname(path), os.path.basename(path))


@app.route("/api/dataset_image")
def dataset_image():
    path = request.args.get("path")
    if not path or not os.path.abspath(path).startswith(os.path.abspath(DATASET_DIR)):
        return "Invalid path", 400
    return send_from_directory(os.path.dirname(path), os.path.basename(path))


@app.route("/api/reindex", methods=["POST"])
def reindex():
    """Reload the similarity index after running index_builder.py."""
    entries = reload_index()
    return jsonify({"ok": True, "indexed_count": len(entries)})


# ---------------------------------------------------------------------------
# Information interface: description
# ---------------------------------------------------------------------------

@app.route("/api/describe", methods=["POST"])
def describe():
    if "username" not in session:
        return jsonify({"ok": False, "error": "Not logged in."}), 401

    data = request.get_json(force=True)
    image_path = data.get("image_path")
    matches = data.get("matches", [])

    if not image_path or not os.path.exists(image_path):
        return jsonify({"ok": False, "error": "Image not found."}), 400

    top_matches = [{"category": m["category"], "score": m["score"]} for m in matches]
    description = describe_image(image_path, top_matches)

    excel_db.log_scan(session["username"], image_path, top_matches, description)

    return jsonify({"ok": True, "description": description})


@app.route("/api/history", methods=["GET"])
def history():
    if "username" not in session:
        return jsonify({"ok": False, "error": "Not logged in."}), 401
    return jsonify({"ok": True, "history": excel_db.get_history(session["username"])})


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=5000)
