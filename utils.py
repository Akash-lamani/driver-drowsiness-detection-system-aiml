# utils.py — Shared helper functions used across the project

import cv2
import numpy as np
import csv
import os
from datetime import datetime
from scipy.spatial import distance as dist
from config import IMG_SIZE, LOG_PATH


# ─────────────────────────────────────────────────────────────────────────
# Eye Aspect Ratio  (EAR)
# ─────────────────────────────────────────────────────────────────────────
def eye_aspect_ratio(eye):
    """
    Compute EAR from 6 (x,y) landmark co-ordinates.

    Formula:
        EAR = ( ||p2-p6|| + ||p3-p5|| ) / ( 2 * ||p1-p4|| )

    Open eye  ->  EAR ~= 0.30
    Closed eye ->  EAR <  0.25  (EAR_THRESHOLD in config.py)
    """
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


# ─────────────────────────────────────────────────────────────────────────
# Mouth Aspect Ratio  (MAR)
# ─────────────────────────────────────────────────────────────────────────
def mouth_aspect_ratio(mouth):
    """
    Compute MAR from 8 inner-mouth landmark points (indices 60-67).

    High MAR  ->  mouth open wide  ->  yawning detected
    """
    A = dist.euclidean(mouth[1], mouth[7])
    B = dist.euclidean(mouth[2], mouth[6])
    C = dist.euclidean(mouth[3], mouth[5])
    D = dist.euclidean(mouth[0], mouth[4])
    return (A + B + C) / (3.0 * D)


# ─────────────────────────────────────────────────────────────────────────
# Image pre-processing for the CNN
# ─────────────────────────────────────────────────────────────────────────
def preprocess_eye(eye_img):
    """
    Prepare a cropped BGR eye image for CNN inference.

    Pipeline:
        BGR  ->  grayscale  ->  resize to IMG_SIZE  ->  normalise [0,1]

    Returns:
        numpy array shape (1, 64, 64, 1) float32, or None on failure.
    """
    if eye_img is None or eye_img.size == 0:
        return None
    gray    = (cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
               if len(eye_img.shape) == 3 else eye_img)
    resized = cv2.resize(gray, IMG_SIZE)
    norm    = resized.astype("float32") / 255.0
    return norm.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)


def preprocess_frame(frame):
    """
    Full-frame grayscale preprocessing for the face-crop CNN path.
    Returns shape (1, 64, 64, 1).
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, IMG_SIZE)
    norm    = resized.astype("float32") / 255.0
    return norm.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 1)


# ─────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────
def draw_status(frame, status, confidence, ear, mar, score, fps=None):
    """Overlay detection HUD onto the live video frame."""
    color = (0, 0, 255) if status == "DROWSY" else (0, 255, 0)

    # Dark top banner
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame, f"Status: {status}", (10, 35),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)

    # Metric sidebar (left column)
    metrics = [
        f"Conf : {confidence:.2f}",
        f"EAR  : {ear:.3f}",
        f"MAR  : {mar:.3f}",
        f"Score: {score}",
    ]
    for i, text in enumerate(metrics):
        cv2.putText(frame, text, (10, 90 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    # FPS (top-right)
    if fps:
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (frame.shape[1] - 120, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # DROWSY: red border + bottom warning text
    if status == "DROWSY":
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1] - 1, frame.shape[0] - 1),
                      (0, 0, 255), 4)
        cv2.putText(frame, "!  DROWSY  ALERT  !",
                    (frame.shape[1] // 2 - 160, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)


def draw_eye_roi(frame, eye_points, color=(0, 255, 255)):
    """Draw a convex-hull outline around detected eye landmark points."""
    hull = cv2.convexHull(np.array(eye_points))
    cv2.drawContours(frame, [hull], -1, color, 1)


# ─────────────────────────────────────────────────────────────────────────
# CSV event logger
# ─────────────────────────────────────────────────────────────────────────
def log_event(event_type, ear, mar, confidence):
    """Append a single drowsiness event row to the CSV log file."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "event", "EAR", "MAR", "confidence"])
        writer.writerow([
            datetime.now().isoformat(),
            event_type,
            f"{ear:.4f}",
            f"{mar:.4f}",
            f"{confidence:.4f}",
        ])
