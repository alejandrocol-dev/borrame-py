# Borrame

Personal computer vision project built to experiment with real-time object and hand detection using **Python**, **OpenCV**, and **MediaPipe Tasks** (`EfficientDet-Lite0` + `Hand Landmarker`). You capture an empty background first, and whenever you close your fist in front of the camera, your body region is replaced with the saved background while showing hand landmarks and detection overlays.

![Borrame launcher](screenshots/ui.png)

## Features

- **Background Replacement:** detects the person's bounding box with MediaPipe (`efficientdet_lite0.tflite`) and replaces that region with the captured static background when a closed fist is detected.
- **Hand Gesture Detection (`hand_landmarker.task`):**
  - Tracks 21 hand landmarks in real time.
  - Compares fingertip-to-wrist vs. knuckle-to-wrist distances to count extended fingers (open hand vs. closed fist).
  - Uses a simple frame-based debounce filter (`KeepState`) so the effect doesn't flicker on brief occlusions.
- **Desktop Control Panel (Tkinter):** launcher with a 5-second countdown to capture the empty background and toggles for overlays.
- **On-Screen HUD:** displays active overlays, averaged FPS, and keyboard shortcuts.

## Repository Structure

```text
├── main.py                     # Tkinter UI, camera loop, and HUD
├── borrame.py                  # Core frame-processing class (Borrame)
├── utils.py                    # PersonDetector, HandStateClassifier, and KeepState
├── requirements.txt            # Python dependencies
├── efficientdet_lite0.tflite   # MediaPipe person detection model
├── hand_landmarker.task        # MediaPipe hand landmark model
├── screenshots/                # App screenshots
└── README.md
```

## Requirements

- **Python:** 3.9 or higher (MediaPipe prebuilt wheels generally target Python 3.9–3.12).
- **Webcam:** 720p (1280×720) recommended.
- **OS:** Windows, Linux, or macOS.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/alejandrocol-dev/borrame-py.git
   cd borrame-py
   ```

2. **Create and activate a virtual environment:**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python main.py
```

On Windows, you can also run `pythonw main.py` to open the launcher without a console window.

1. Click **1. Capturar fondo** and step out of frame during the 5-second countdown.
2. Click **2. Iniciar** and stand in front of the camera.
3. **Open hand:** normal view with overlays. **Closed fist:** replaces your detected region with the saved background.

## Keyboard Controls (Camera Mode)

| Key | Action |
|:---:|---|
| `B` | Toggle person bounding box |
| `H` | Toggle hand skeleton overlay |
| `C` | Recapture background on the fly |
| `Q` / `Esc` | Exit camera mode and return to launcher |
