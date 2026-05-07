# gui_app.py
# ─────────────────────────────────────────────────────────────────────────
# Tkinter GUI wrapper around the drowsiness detector.
#
# USAGE:
#   python gui_app.py
# ─────────────────────────────────────────────────────────────────────────

import tkinter as tk
from tkinter import messagebox
import threading
import time
import cv2
from PIL import Image, ImageTk
import dlib
from imutils import face_utils
from tensorflow.keras.models import load_model
import pygame

from config import (
    MODEL_PATH, EAR_THRESHOLD, EAR_CONSEC_FRAMES,
    YAWN_THRESHOLD, YAWN_CONSEC_FRAMES, CNN_CONF_THRESHOLD,
    ALARM_SOUND_PATH, DROWSY_SCORE_LIMIT, AWAKE_SCORE_RESET,
    L_START, L_END, R_START, R_END, M_START, M_END,
)
from utils import (
    eye_aspect_ratio, mouth_aspect_ratio,
    preprocess_eye, draw_eye_roi, log_event,
)


# ─────────────────────────────────────────────────────────────────────────
# Lightweight alert helper (same logic as detect_drowsiness.py)
# ─────────────────────────────────────────────────────────────────────────
class AlertManager:
    def __init__(self):
        pygame.mixer.init()
        self._alarm_on = False
        self._lock     = threading.Lock()
        self._thread   = None

    def _play_loop(self):
        try:
            pygame.mixer.music.load(ALARM_SOUND_PATH)
            pygame.mixer.music.play(-1)
            while self._alarm_on:
                time.sleep(0.05)
            pygame.mixer.music.stop()
        except Exception as exc:
            print(f"[ALERT] {exc}")

    def start(self):
        with self._lock:
            if not self._alarm_on:
                self._alarm_on = True
                self._thread = threading.Thread(
                    target=self._play_loop, daemon=True)
                self._thread.start()

    def stop(self):
        with self._lock:
            self._alarm_on = False


# ─────────────────────────────────────────────────────────────────────────
# Main application window
# ─────────────────────────────────────────────────────────────────────────
class DrowsinessApp(tk.Tk):

    # ── Constructor ───────────────────────────────────────────────────────
    def __init__(self):
        super().__init__()
        self.title("Driver Drowsiness Detection System")
        self.resizable(False, False)
        self.configure(bg="#1a1a2e")

        self._build_ui()

        self._cap          = None
        self._running      = False
        self._alert        = AlertManager()
        self._ear_counter  = 0
        self._yawn_counter = 0
        self._drowsy_score = 0

        # Load heavy models once at startup
        print("[GUI] Loading CNN model ...")
        self._eye_model  = load_model(MODEL_PATH)
        print("[GUI] Loading dlib predictor ...")
        self._detector   = dlib.get_frontal_face_detector()
        self._predictor  = dlib.shape_predictor(
            "models/shape_predictor_68_face_landmarks.dat"
        )
        print("[GUI] Ready.\n")

    # ── UI layout ─────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        tk.Label(
            self, text="Driver Drowsiness Monitor",
            font=("Helvetica", 16, "bold"),
            bg="#1a1a2e", fg="#e94560",
        ).pack(pady=(12, 4))

        # Video canvas
        self._canvas = tk.Canvas(self, width=640, height=480,
                                 bg="black", highlightthickness=0)
        self._canvas.pack(padx=10)

        # Status / metrics row
        status_frame = tk.Frame(self, bg="#16213e")
        status_frame.pack(fill="x", padx=10, pady=6)

        self._status_var = tk.StringVar(value="STOPPED")
        self._status_lbl = tk.Label(
            status_frame, textvariable=self._status_var,
            font=("Helvetica", 20, "bold"),
            bg="#16213e", fg="#888888", width=12,
        )
        self._status_lbl.pack(side="left", padx=20)

        metric_defs = [
            ("EAR",   "_ear_var"),
            ("MAR",   "_mar_var"),
            ("Score", "_score_var"),
            ("FPS",   "_fps_var"),
        ]
        for label, attr in metric_defs:
            setattr(self, attr, tk.StringVar(value="--"))
            f = tk.Frame(status_frame, bg="#16213e")
            f.pack(side="left", padx=14)
            tk.Label(f, text=label, font=("Helvetica", 9),
                     bg="#16213e", fg="#888888").pack()
            tk.Label(f, textvariable=getattr(self, attr),
                     font=("Helvetica", 14, "bold"),
                     bg="#16213e", fg="#e0e0e0").pack()

        # Buttons
        btn_frame = tk.Frame(self, bg="#1a1a2e")
        btn_frame.pack(pady=10)

        self._start_btn = tk.Button(
            btn_frame, text="  Start  ",
            command=self.start_detection,
            font=("Helvetica", 11, "bold"),
            bg="#0f3460", fg="white", relief="flat",
            padx=18, pady=6, cursor="hand2",
        )
        self._start_btn.pack(side="left", padx=8)

        self._stop_btn = tk.Button(
            btn_frame, text="  Stop  ",
            command=self.stop_detection,
            font=("Helvetica", 11, "bold"),
            bg="#e94560", fg="white", relief="flat",
            padx=18, pady=6, state="disabled", cursor="hand2",
        )
        self._stop_btn.pack(side="left", padx=8)

        tk.Button(
            btn_frame, text="  Settings  ",
            command=self._open_settings,
            font=("Helvetica", 11),
            bg="#533483", fg="white", relief="flat",
            padx=18, pady=6, cursor="hand2",
        ).pack(side="left", padx=8)

    # ── Detection thread ──────────────────────────────────────────────────
    def start_detection(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam.")
            return
        self._running = True
        self._start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def stop_detection(self):
        self._running = False
        self._alert.stop()
        if self._cap:
            self._cap.release()
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._status_var.set("STOPPED")
        self._status_lbl.config(fg="#888888")

    def _detect_loop(self):
        prev = time.time()
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                break

            fps  = 1.0 / max(time.time() - prev, 1e-6)
            prev = time.time()

            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._detector(gray, 0)

            ear, mar, conf = 0.0, 0.0, 0.0
            status = "AWAKE"

            for face in faces:
                shape    = self._predictor(gray, face)
                shape_np = face_utils.shape_to_np(shape)

                # Eye landmarks
                left_eye  = shape_np[L_START:L_END]
                right_eye = shape_np[R_START:R_END]
                ear = (eye_aspect_ratio(left_eye) +
                       eye_aspect_ratio(right_eye)) / 2.0

                # Mouth landmarks
                mouth = shape_np[M_START:M_END]
                mar   = mouth_aspect_ratio(mouth)

                # CNN inference
                rx, ry, rw, rh = cv2.boundingRect(right_eye)
                eye_crop = frame[max(0, ry-5):ry+rh+5,
                                 max(0, rx-5):rx+rw+5]
                if eye_crop.size > 0:
                    inp = preprocess_eye(eye_crop)
                    if inp is not None:
                        pred = self._eye_model.predict(inp, verbose=0)[0]
                        conf = float(pred[0])

                # Counters
                eyes_closed = (ear < EAR_THRESHOLD) or (conf > CNN_CONF_THRESHOLD)
                self._ear_counter = (self._ear_counter + 1 if eyes_closed
                                     else max(0, self._ear_counter - 1))
                self._yawn_counter = (self._yawn_counter + 1
                                      if mar > YAWN_THRESHOLD
                                      else max(0, self._yawn_counter - 1))

                if (self._ear_counter  >= EAR_CONSEC_FRAMES or
                        self._yawn_counter >= YAWN_CONSEC_FRAMES):
                    self._drowsy_score = min(self._drowsy_score + 2,
                                             DROWSY_SCORE_LIMIT + 10)
                else:
                    self._drowsy_score = max(0,
                                             self._drowsy_score - AWAKE_SCORE_RESET)

                if self._drowsy_score >= DROWSY_SCORE_LIMIT:
                    status = "DROWSY"
                    self._alert.start()
                    log_event("DROWSY", ear, mar, conf)
                else:
                    self._alert.stop()

                draw_eye_roi(frame, left_eye)
                draw_eye_roi(frame, right_eye)
                cv2.rectangle(frame,
                              (face.left(), face.top()),
                              (face.right(), face.bottom()),
                              (100, 255, 100), 2)

            # Push to GUI thread
            self.after(0, self._update_labels,
                       status, ear, mar, conf, self._drowsy_score, fps)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img       = ImageTk.PhotoImage(Image.fromarray(frame_rgb))
            self.after(0, self._update_canvas, img)

    # ── GUI update callbacks (called from main thread via after()) ─────────
    def _update_canvas(self, img):
        self._canvas.create_image(0, 0, anchor="nw", image=img)
        self._canvas.image = img          # prevent GC

    def _update_labels(self, status, ear, mar, conf, score, fps):
        self._status_var.set(status)
        color = "#e94560" if status == "DROWSY" else "#2ecc71"
        self._status_lbl.config(fg=color)
        self._ear_var.set(f"{ear:.3f}")
        self._mar_var.set(f"{mar:.3f}")
        self._score_var.set(str(score))
        self._fps_var.set(f"{fps:.1f}")

    def _open_settings(self):
        messagebox.showinfo(
            "Settings",
            "Edit detection thresholds directly in  config.py\n"
            "and restart the application to apply changes.",
        )

    def on_close(self):
        self.stop_detection()
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = DrowsinessApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
