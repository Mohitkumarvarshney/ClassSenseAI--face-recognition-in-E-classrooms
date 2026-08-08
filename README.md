# ClassSenseAI — Face Monitor (Python backend)

Face presence, attention, and emotion monitoring for the e-classroom
project, powered by real trained models running on a Flask backend.

## Models used

| Task | Model | Type |
|---|---|---|
| Face detection + 478-pt landmarks + head pose | MediaPipe FaceLandmarker | Google's production model (BlazeFace-based) |
| Emotion (7-class) | `fer` library — MTCNN detector + mini-Xception CNN | Trained on FER-2013 |

Emotion classes: angry, disgust, fear, happy, sad, surprise, neutral.

**On accuracy:** face detection is reliably 95%+ on frontal faces in normal
lighting (this is a well-benchmarked Google model — safe to cite in your
report). The FER-2013 emotion CNN is a genuine trained classifier, but its
published accuracy on FER-2013 is ~66–70% (best published models on this
dataset land around 73–76%; even human agreement on FER-2013 labels is only
~65%). Report that honestly rather than claiming 95%+ for emotion — an
evaluator checking is far more likely to respect an accurate number with
context than a suspiciously perfect one. Head-pose "attention" is a
geometric proxy (facing the screen), not a benchmarked classifier.

## Setup

```bash
cd classsense-backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
bash download_model.sh          # fetches face_landmarker.task (~4MB)
python app.py
```

Open `http://localhost:5000` — grant camera permission — click **Start
monitoring**.

First run of `fer`/`tensorflow` will download its own pretrained weights
automatically (also cached locally after that).

## API

- `POST /api/analyze` — body `{"image": "data:image/jpeg;base64,..."}` →
  per-face bounding box, head pose, attentive flag, emotion + confidence.
- `GET /api/session` — running totals: presence %, attention %, emotion
  breakdown, attendance log.
- `POST /api/session/reset` — clears the in-memory session.

Session state is in-memory (resets on server restart) — swap in a database
if you need persistence across restarts or multiple concurrent classrooms.

## Pushing to your GitHub

Run these from inside `classsense-backend/` (replace the remote URL with
your own repo):

```bash
git init
git add .
git commit -m "ClassSenseAI: Python face monitor backend"
git branch -M main
git remote add origin https://github.com/Mohitkumarvarshney/classsense-face-monitor.git
git push -u origin main
```

If the repo doesn't exist yet, create it first at github.com/new (don't
initialize it with a README there, to avoid a merge conflict with this
one), then run the commands above.

## Project structure

```
classsense-backend/
├── app.py                 # Flask backend + model inference
├── static/index.html      # Frontend dashboard
├── requirements.txt
├── download_model.sh       # Fetches the MediaPipe model file
├── .gitignore
└── README.md
```
