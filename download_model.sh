#!/bin/bash
# Downloads Google's MediaPipe FaceLandmarker model (~4MB), required by app.py.
# Not committed to git (see .gitignore) since it's a large binary asset.
mkdir -p models
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
echo "Model downloaded to models/face_landmarker.task"
