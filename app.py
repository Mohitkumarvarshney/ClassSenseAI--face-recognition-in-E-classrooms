"""
ClassSenseAI — Python backend
------------------------------
Face presence, attention, and emotion analysis using real trained models:

  - Face detection + 478-pt landmarks + head-pose:
      Google MediaPipe FaceLandmarker (models/face_landmarker.task)
  - Emotion classification:
      FER library — MTCNN face detector + a mini-Xception CNN trained on
      FER-2013 (7 classes: angry, disgust, fear, happy, sad, surprise, neutral)

Endpoints:
  POST /api/analyze        {"image": "data:image/jpeg;base64,..."} -> detections
  GET  /api/session        -> running session summary
  POST /api/session/reset  -> clears session stats

Run: python app.py   (see README.md for full setup)
"""

import base64
import time
from collections import defaultdict

import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from fer import FER

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ---------------------------------------------------------------------------
# Model loading (once, at startup)
# ---------------------------------------------------------------------------

FACE_MODEL_PATH = "models/face_landmarker.task"

base_options = mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
landmarker_options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    num_faces=8,
    running_mode=vision.RunningMode.IMAGE,
)
face_landmarker = vision.FaceLandmarker.create_from_options(landmarker_options)

# mtcnn=True -> more accurate face crop for the emotion CNN (slower);
# set False for speed on CPU-only machines.
emotion_detector = FER(mtcnn=True)

ATTENTION_YAW_THRESHOLD = 25.0     # degrees
ATTENTION_PITCH_THRESHOLD = 20.0   # degrees
ABSENCE_GRACE_S = 2.0

# ---------------------------------------------------------------------------
# In-memory session state (swap for a DB/session store in production)
# ---------------------------------------------------------------------------

session_stats = {
    "started_at": None,
    "frames": 0,
    "frames_with_face": 0,
    "frames_attentive": 0,
    "emotion_counts": defaultdict(int),
    "attendance_log": [],
}
_last_seen_at = {"t": None}


def decode_data_url(data_url: str) -> np.ndarray:
    _, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def matrix_to_euler(flat_matrix):
    """Column-major 4x4 -> (pitch, yaw, roll) in degrees."""
    m = lambda i, j: flat_matrix[i + j * 4]
    sy = (m(0, 0) ** 2 + m(1, 0) ** 2) ** 0.5
    singular = sy < 1e-6
    if not singular:
        pitch = np.arctan2(m(2, 1), m(2, 2))
        yaw = np.arctan2(-m(2, 0), sy)
        roll = np.arctan2(m(1, 0), m(0, 0))
    else:
        pitch = np.arctan2(-m(1, 2), m(1, 1))
        yaw = np.arctan2(-m(2, 0), sy)
        roll = 0.0
    to_deg = lambda r: float(r * 180.0 / np.pi)
    return {"pitch": to_deg(pitch), "yaw": to_deg(yaw), "roll": to_deg(roll)}


def bbox_from_landmarks(landmarks, w, h):
    xs = [p.x for p in landmarks]
    ys = [p.y for p in landmarks]
    min_x, max_x = max(0.0, min(xs) - 0.03), min(1.0, max(xs) + 0.03)
    min_y, max_y = max(0.0, min(ys) - 0.03), min(1.0, max(ys) + 0.03)
    return {
        "x": min_x * w, "y": min_y * h,
        "w": (max_x - min_x) * w, "h": (max_y - min_y) * h,
    }


def analyze_frame(img: np.ndarray):
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = face_landmarker.detect(mp_image)

    # Real trained CNN emotion pass over the whole frame (batches internally per face found)
    emotion_results = emotion_detector.detect_emotions(img)

    faces = []
    num_faces = len(result.face_landmarks) if result.face_landmarks else 0

    for i in range(num_faces):
        landmarks = result.face_landmarks[i]
        bbox = bbox_from_landmarks(landmarks, w, h)

        pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        if result.facial_transformation_matrixes:
            pose = matrix_to_euler(result.facial_transformation_matrixes[i])

        attentive = (
            abs(pose["yaw"]) <= ATTENTION_YAW_THRESHOLD
            and abs(pose["pitch"]) <= ATTENTION_PITCH_THRESHOLD
        )

        # Match this face to the closest FER detection by bbox center distance
        emotion_label, emotion_conf = "neutral", 0.0
        if emotion_results:
            cx, cy = bbox["x"] + bbox["w"] / 2, bbox["y"] + bbox["h"] / 2
            best, best_dist = None, float("inf")
            for er in emotion_results:
                ex, ey, ew, eh = er["box"]
                ecx, ecy = ex + ew / 2, ey + eh / 2
                dist = (ecx - cx) ** 2 + (ecy - cy) ** 2
                if dist < best_dist:
                    best, best_dist = er, dist
            if best:
                emotions = best["emotions"]
                emotion_label = max(emotions, key=emotions.get)
                emotion_conf = float(emotions[emotion_label])

        faces.append({
            "bbox": bbox,
            "pose": pose,
            "attentive": attentive,
            "emotion": emotion_label,
            "emotion_confidence": round(emotion_conf, 3),
        })

    return faces


def update_session(faces, now):
    s = session_stats
    if s["started_at"] is None:
        s["started_at"] = now

    s["frames"] += 1
    present = len(faces) > 0

    if present:
        s["frames_with_face"] += 1
        if _last_seen_at["t"] is None:
            s["attendance_log"].append({"type": "present", "t": now})
        _last_seen_at["t"] = now

        if any(f["attentive"] for f in faces):
            s["frames_attentive"] += 1

        for f in faces:
            s["emotion_counts"][f["emotion"]] += 1

    elif _last_seen_at["t"] is not None and (now - _last_seen_at["t"]) > ABSENCE_GRACE_S:
        s["attendance_log"].append({"type": "absent", "t": now})
        _last_seen_at["t"] = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(force=True)
    image_data_url = payload.get("image")
    if not image_data_url:
        return jsonify({"error": "no image provided"}), 400

    img = decode_data_url(image_data_url)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    now = time.time()
    faces = analyze_frame(img)
    update_session(faces, now)

    return jsonify({"t": now, "present": len(faces) > 0, "faces": faces})


@app.route("/api/session", methods=["GET"])
def get_session():
    s = session_stats
    elapsed = (time.time() - s["started_at"]) if s["started_at"] else 0
    presence_pct = (s["frames_with_face"] / s["frames"] * 100) if s["frames"] else 0
    attention_pct = (
        s["frames_attentive"] / s["frames_with_face"] * 100 if s["frames_with_face"] else 0
    )
    return jsonify({
        "elapsed_seconds": round(elapsed, 1),
        "presence_pct": round(presence_pct, 1),
        "attention_pct": round(attention_pct, 1),
        "emotion_breakdown": dict(s["emotion_counts"]),
        "attendance_log": s["attendance_log"],
    })


@app.route("/api/session/reset", methods=["POST"])
def reset_session():
    session_stats.update({
        "started_at": None,
        "frames": 0,
        "frames_with_face": 0,
        "frames_attentive": 0,
        "emotion_counts": defaultdict(int),
        "attendance_log": [],
    })
    _last_seen_at["t"] = None
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
