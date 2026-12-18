# Hand Gesture Mouse Controller

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy CNN](https://img.shields.io/badge/CNN-From%20Scratch%20(NumPy)-013243?logo=numpy&logoColor=white)](src/cnn_scratch.py)
[![MediaPipe Hands](https://img.shields.io/badge/Landmarks-MediaPipe%20Tasks-0097A7)](https://developers.google.com/mediapipe)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.89%25-22C55E)](reports/metrics.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Control your computer's mouse cursor hands-free using a webcam! This project combines **MediaPipe HandLandmarker** (21-point 3D hand landmark detection) with a **from-scratch Convolutional Neural Network implemented purely in NumPy** (manual forward pass, analytic `im2col`/`col2im` backpropagation, and hand-written Adam optimizer — zero PyTorch/TensorFlow training code) to classify gestures and drive OS cursor actions via **PyAutoGUI**.

> Full methodology, literature citations, and analysis are available in [`reports/Hand_Gesture_Mouse_Controller_Report.pdf`](reports/Hand_Gesture_Mouse_Controller_Report.pdf).

---

## Real-Time Pipeline Architecture

```mermaid
flowchart LR
    A["Webcam Frame (OpenCV)"] --> B["MediaPipe HandLandmarker (21 Landmarks)"]
    B --> C["Normalize (x, y) & Render 32x32 Skeleton"]
    C --> D["From-Scratch NumPy CNN (HandGestureCNN)"]
    D --> E["Confidence Gate (>=0.65) + 3-Frame Debounce"]
    E --> F["Smoothed OS Mouse Control (PyAutoGUI)"]
```

---

## Gestures → Mouse Actions

| Gesture Class | Hand Shape | Mouse Action |
| :--- | :--- | :--- |
| `palm_stop` | Open palm (all 5 fingers extended) | Idle / pause cursor tracking |
| `fist_drag` | Closed fist | Hold left mouse button down (drag) |
| `point_move` | Only index finger extended | Move cursor smoothly |
| `pinch_left_click` | Thumb + index finger pinched together | Left click |
| `pinch_right_click` | Thumb + pinky finger pinched together | Right click |
| `peace_scroll_up` | Index + middle fingers extended ("V") | Scroll up |
| `three_finger_scroll_down` | Index + middle + ring fingers extended | Scroll down |

---

## Visual Proof & Model Evaluation

### 1. Gesture Topology, 32×32 CNN Inputs & Live Predictions

Generated directly from [`src/dataset.py`](src/dataset.py) and the trained weights in [`models/hand_gesture_cnn.npz`](models/hand_gesture_cnn.npz):

![All 7 Hand Gestures Topology, 32x32 CNN Inputs, and Predictions](reports/figures/gesture_samples.png)

### 2. Training & Validation Curves (18 Epochs, Pure NumPy + Adam)

| Loss Curve | Accuracy Curve |
| :---: | :---: |
| ![Training vs Validation Loss](reports/figures/loss_curve.png) | ![Training vs Validation Accuracy](reports/figures/accuracy_curve.png) |

### 3. Held-Out Test Confusion Matrix (945 Samples)

![Confusion Matrix](reports/figures/confusion_matrix.png)

### 4. Exact Metrics Summary (from [`reports/metrics.json`](reports/metrics.json))

| Metric | Value |
| :--- | :--- |
| Dataset Split (`900` / class) | `4,410` train · `945` validation · `945` test (`6,300` total) |
| Training Configuration | `18` epochs · batch size `64` · `Adam(lr=1e-3)` · `54.6s` |
| Final Training Accuracy / Loss | `99.98%` / `0.0033` |
| Final Validation Accuracy / Loss | `100.00%` / `0.0016` |
| **Held-Out Test Accuracy / Loss** | **`99.89%` (`944 / 945`)** / **`0.0026`** |

<details>
<summary>Per-Class Test Accuracy Breakdown</summary>

| Class | Test Accuracy |
| :--- | :---: |
| `palm_stop` | `100.00%` |
| `fist_drag` | `100.00%` |
| `point_move` | `100.00%` |
| `pinch_left_click` | `100.00%` |
| `pinch_right_click` | `100.00%` |
| `peace_scroll_up` | `100.00%` |
| `three_finger_scroll_down` | `99.27%` |

</details>

---

## Mathematical Proof: Backprop Gradient Verification

Because the CNN is implemented from first principles in [`src/cnn_scratch.py`](src/cnn_scratch.py), [`tests/test_cnn.py`](tests/test_cnn.py) verifies every backward pass analytically against finite-difference numerical gradients:

```text
Running gradient checks and model verification tests...
  Dense weight grad rel_error = 4.43e-09  OK
  Conv2D weight grad rel_error = 8.35e-10  OK
  MaxPool2D input grad rel_error = 3.83e-09  OK
  Softmax+CE grad rel_error = 8.75e-10  OK
  Dropout + HandGestureCNN + Adam + save/load roundtrip  OK
  Pretrained CNN held-out test accuracy = 99.89%  OK
All tests passed: backprop gradients and trained CNN verified.
```

---

## From-Scratch CNN Architecture (`HandGestureCNN`)

| Layer | Configuration | Output Shape |
| :--- | :--- | :--- |
| Input | Rendered landmark skeleton | `(N, 1, 32, 32)` |
| `Conv2D` + `ReLU` | `8` filters, `3×3`, `padding=1`, He init | `(N, 8, 32, 32)` |
| `MaxPool2D` | `2×2`, `stride=2` | `(N, 8, 16, 16)` |
| `Conv2D` + `ReLU` | `16` filters, `3×3`, `padding=1`, He init | `(N, 16, 16, 16)` |
| `MaxPool2D` | `2×2`, `stride=2` | `(N, 16, 8, 8)` |
| `Flatten` | — | `(N, 1024)` |
| `Dense` + `ReLU` | `1024 → 128`, He init | `(N, 128)` |
| `Dropout` | `p = 0.3` (training only) | `(N, 128)` |
| `Dense` | `128 → 7` | `(N, 7)` |
| Loss | Softmax + Cross-Entropy | scalar |

---

## Project Structure

```text
hand_gesture_mouse/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── setup_venv.bat / setup_venv.sh       # One-command virtual environment setup
├── src/
│   ├── cnn_scratch.py                   # Pure NumPy CNN (im2col Conv2D, MaxPool2D, Dense, Dropout, Adam)
│   ├── dataset.py                       # 21-landmark synthetic dataset generator & 32x32 renderer
│   ├── train.py                         # Full training script (saves weights, plots, and metrics.json)
│   └── gesture_mouse_controller.py      # Live webcam -> MediaPipe -> CNN -> PyAutoGUI controller
├── tests/
│   └── test_cnn.py                      # Numerical gradient checks & end-to-end model verification
├── models/
│   ├── hand_gesture_cnn.npz             # Pre-trained CNN weights (ready to run)
│   └── hand_landmarker.task             # MediaPipe HandLandmarker model asset
└── reports/
    ├── metrics.json                     # Training history & held-out test metrics
    ├── Hand_Gesture_Mouse_Controller_Report.pdf
    ├── Hand_Gesture_Mouse_Controller_Report.docx
    └── figures/
        ├── gesture_samples.png          # Visual proof of all 7 gestures & CNN predictions
        ├── loss_curve.png               # Train vs validation loss
        ├── accuracy_curve.png           # Train vs validation accuracy
        └── confusion_matrix.png         # Held-out test confusion matrix
```

---

## Quick Start

### 1. Clone & set up environment

```bash
git clone https://github.com/shersingh-23/touchless-gesture-mouse.git
cd touchless-gesture-mouse
```

**Windows:**
```bat
setup_venv.bat
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
chmod +x setup_venv.sh
./setup_venv.sh
source venv/bin/activate
```

### 2. Verify backprop gradients & pre-trained model

```bash
python tests/test_cnn.py
```

### 3. (Optional) Retrain the CNN from scratch

Reproduces `models/hand_gesture_cnn.npz`, `reports/metrics.json`, and the training figures:

```bash
python src/train.py
```

### 4. Run the live gesture mouse controller

Requires a connected webcam:

```bash
python src/gesture_mouse_controller.py
```

**Safety & Controls:**
- Press **`q`** in the preview window to quit cleanly (automatically releases any active drag).
- Move the cursor to any **screen corner** to trigger PyAutoGUI's built-in `FAILSAFE` stop.
- Actions are smoothed (`5`-frame moving average), confidence-gated (`>= 0.65`), and debounced (`3` consistent frames).

---

## Why This Design & Scaling to Real Data (HaGRID)

- **MediaPipe Hands** supplies real-time 21-point 3D hand landmarks on CPU without needing GPU-heavy raw-image detectors.
- **Landmark-Skeleton Classification**: Following the landmark-based gesture classification approach in the HaGRID benchmark (Nuzhdin et al., 2022), rendering 21 keypoints into a compact `32×32` skeleton lets a lightweight pure-NumPy CNN generalize cleanly at real-time frame rates.
- **Swapping in HaGRID (~554,800 images):** Extract 21-point landmarks with MediaPipe, pass them through `dataset.landmarks_to_image()`, and feed the arrays into `src/train.py` — the rest of the pipeline requires no changes.

---

## License

This project is released under the [MIT License](LICENSE).
