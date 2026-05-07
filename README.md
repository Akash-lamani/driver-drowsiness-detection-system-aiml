# Driver Drowsiness Detection System

A real-time AI/ML-based driver drowsiness detection system using Computer Vision and Deep Learning.

---

## Project Structure

```
drowsiness-detection/
├── dataset/
│   ├── train/
│   │   ├── open/          <- open-eye training images
│   │   └── closed/        <- closed-eye training images
│   └── val/
│       ├── open/          <- open-eye validation images
│       └── closed/        <- closed-eye validation images
├── models/
│   ├── eye_state_model.h5              <- saved after training
│   ├── shape_predictor_68_face_landmarks.dat  <- download separately
│   ├── training_history.png            <- auto-generated
│   └── confusion_matrix.png            <- auto-generated
├── sounds/
│   └── alarm.wav          <- place any WAV alarm file here
├── logs/
│   └── drowsiness_log.csv <- auto-created during detection
├── config.py              <- all tunable settings
├── utils.py               <- shared helper functions
├── train_model.py         <- Step 1: train the CNN
├── detect_drowsiness.py   <- Step 2: real-time terminal detector
├── gui_app.py             <- Step 3: Tkinter GUI (optional)
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dlib's 68-point shape predictor
```
URL: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
```
Unzip and move to:  `models/shape_predictor_68_face_landmarks.dat`

### 3. Get training data
Recommended free datasets:
- **CEW Dataset** (Closed Eyes in the Wild) — search Kaggle: "CEW dataset eyes"
- **MRL Eye Dataset** — http://mrl.cs.vsb.cz/eyedataset

Arrange images:
```
dataset/train/open/     (>= 1000 images)
dataset/train/closed/   (>= 1000 images)
dataset/val/open/       (~500 images)
dataset/val/closed/     (~500 images)
```

### 4. Add alarm sound
Place any `.wav` file at `sounds/alarm.wav`.
Free sounds: https://freesound.org

### 5. Train the model
```bash
python train_model.py
```
Output: `models/eye_state_model.h5`

### 6. Run real-time detection
```bash
# Terminal version (recommended first run)
python detect_drowsiness.py

# GUI version
python gui_app.py
```
Press `q` to quit the terminal version.

---

## How It Works

| Component | Technology | Role |
|-----------|-----------|------|
| Face detection | dlib HOG detector | Locate face in each frame |
| Landmark detection | dlib 68-point predictor | Get eye & mouth coordinates |
| Eye state (geometric) | EAR formula | Fast blink / closure check |
| Eye state (learned) | 4-block CNN (TF/Keras) | Robust open/closed classifier |
| Yawn detection | MAR formula | Mouth opening measurement |
| Alert logic | Frame counter + drowsy score | Temporal smoothing to reduce false positives |
| Alarm | pygame.mixer | Background thread WAV playback |
| Logging | CSV file | Event timestamping |

### Drowsiness Score logic
```
Each frame:
  if (eyes closed OR yawning for threshold frames):
      score += 2
  else:
      score -= 3

if score >= 15:   -> DROWSY  -> alarm ON
else:             -> AWAKE   -> alarm OFF
```
This prevents single blinks or brief glances away from triggering the alarm.

---

## Configuration  (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| EAR_THRESHOLD | 0.25 | EAR below this = eyes closed |
| EAR_CONSEC_FRAMES | 20 | Frames needed to count as drowsy |
| YAWN_THRESHOLD | 0.6 | MAR above this = yawning |
| DROWSY_SCORE_LIMIT | 15 | Score to trigger alarm |
| CNN_CONF_THRESHOLD | 0.75 | CNN closed-eye confidence cutoff |

---

## Limitations & Future Work

- Needs frontal face lighting for best accuracy
- Glasses can reduce EAR accuracy (mitigated by CNN branch)
- Add head-pose estimation (nodding detection)
- Export to TFLite for edge/embedded deployment
- Push log events to a database or REST API
