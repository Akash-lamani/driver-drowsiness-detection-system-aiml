# config.py — Central configuration for the entire project

# ── Model ──────────────────────────────────────────────────────────────
MODEL_PATH        = "models/eye_state_model.h5"
IMG_SIZE          = (64, 64)          # CNN input size (H, W)
NUM_CLASSES       = 2                 # open, closed
BATCH_SIZE        = 32
EPOCHS            = 25
VALIDATION_SPLIT  = 0.2
LEARNING_RATE     = 0.001

# ── Dataset ─────────────────────────────────────────────────────────────
TRAIN_DIR         = "dataset/train"
VAL_DIR           = "dataset/val"

# ── Detection thresholds ────────────────────────────────────────────────
EAR_THRESHOLD      = 0.25   # Eye Aspect Ratio below this = eye closed
EAR_CONSEC_FRAMES  = 20     # Consecutive frames with closed eyes → alert
YAWN_THRESHOLD     = 0.6    # Mouth aspect ratio above this = yawning
YAWN_CONSEC_FRAMES = 15     # Consecutive yawn frames → alert
CNN_CONF_THRESHOLD = 0.75   # Minimum CNN confidence to count as "closed"

# ── Drowsiness scoring ──────────────────────────────────────────────────
DROWSY_SCORE_LIMIT = 15     # Score accumulation trigger
AWAKE_SCORE_RESET  = 3      # Score decrease per awake frame

# ── Alert ───────────────────────────────────────────────────────────────
ALARM_SOUND_PATH  = "sounds/alarm.wav"
ALARM_ON_DURATION = 3000    # ms

# ── Display ─────────────────────────────────────────────────────────────
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
SHOW_FPS     = True

# ── Dlib facial landmark indices ─────────────────────────────────────────
# 68-point model ranges
L_START, L_END = 42, 48   # left eye
R_START, R_END = 36, 42   # right eye
M_START, M_END = 60, 68   # inner mouth

# ── Logging ─────────────────────────────────────────────────────────────
LOG_PATH = "logs/drowsiness_log.csv"
