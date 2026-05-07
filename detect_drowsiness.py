import cv2
import numpy as np
import pygame
import time
from tensorflow.keras.models import load_model

from config import MODEL_PATH, ALARM_SOUND_PATH

# Load model
model = load_model(MODEL_PATH)

# Load Haar cascades (OpenCV)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Sound
pygame.mixer.init()
pygame.mixer.music.load(ALARM_SOUND_PATH)

# 🔥 NEW: delay variables
closed_start_time = None
ALARM_DELAY = 0.5 # seconds

def preprocess_eye(eye):
    eye = cv2.resize(eye, (64, 64))
    eye = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
    eye = eye / 255.0
    eye = eye.reshape(1, 64, 64, 1)
    return eye

cap = cv2.VideoCapture(0)

print("[INFO] Starting detection... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    status = "AWAKE"

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        gray_face = gray[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(gray_face)

        for (ex, ey, ew, eh) in eyes[:2]:
            eye_img = face[ey:ey+eh, ex:ex+ew]

            if eye_img.size > 0:
                inp = preprocess_eye(eye_img)
                pred = model.predict(inp, verbose=0)

                closed_prob = pred[0][0]

                #  UPDATED LOGIC (delay-based alarm)
                if closed_prob > 0.85:
                    if closed_start_time is None:
                        closed_start_time = time.time()

                    elapsed = time.time() - closed_start_time

                    if elapsed > ALARM_DELAY:
                        status = "DROWSY"

                        if not pygame.mixer.music.get_busy():
                            pygame.mixer.music.play(-1)
                else:
                    closed_start_time = None
                    pygame.mixer.music.stop()

                cv2.rectangle(frame, (x+ex, y+ey),
                              (x+ex+ew, y+ey+eh), (0,255,0), 2)

    cv2.putText(frame, status, (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 0, 255) if status=="DROWSY" else (0,255,0), 3)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()