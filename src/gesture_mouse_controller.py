"""
gesture_mouse_controller.py
============================
Real-time hand-gesture mouse controller.

Pipeline (per frame):
  webcam frame
    -> MediaPipe Hands (pretrained CNN hand landmarker, 21 3D landmarks)
    -> normalize landmarks to the same (x,y) space used in training
    -> render landmarks into a 32x32 skeleton image (same as dataset.py)
    -> our hard-coded, from-scratch-trained CNN (cnn_scratch.HandGestureCNN)
       classifies the gesture
    -> gesture -> mouse action via pyautogui:
         point_move          -> move cursor (index fingertip tracks screen)
         pinch_left_click    -> left click
         pinch_right_click   -> right click (thumb + pinky pinch)
         fist_drag           -> hold left button down while fist is held (drag)
         peace_scroll_up     -> scroll up
         three_finger_scroll_down -> scroll down (index+middle+ring extended)
         palm_stop           -> idle (tracking paused, no action)

Run:  python src/gesture_mouse_controller.py
Press 'q' in the webcam window to quit.

NOTE: MediaPipe's HandLandmarker downloads its .task model file (~10 MB)
from Google's storage the first time it runs, so an internet connection is
required once, after which it is cached locally. This script cannot be
smoke-tested inside the sandboxed build environment (no network / no
webcam there) -- it is written and reviewed against the current MediaPipe
Tasks API and mirrors the pattern used by the open-source projects
referenced in the report (MediaPipe + OpenCV + PyAutoGUI virtual-mouse
projects). Test it locally after `pip install -r requirements.txt`.
"""

import os
import sys
import time
import collections

import cv2
import numpy as np
import pyautogui

sys.path.insert(0, os.path.dirname(__file__))
from cnn_scratch import HandGestureCNN
from dataset import GESTURES, landmarks_to_image

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "hand_gesture_cnn.npz"))
HAND_TASK_MODEL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task"))
HAND_TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

pyautogui.FAILSAFE = True

# Gesture -> action config
SMOOTHING = 5          # frames of moving-average smoothing for cursor position
CONF_THRESHOLD = 0.65  # minimum softmax confidence to act on a prediction
CLICK_COOLDOWN = 0.6   # seconds between repeated clicks
GESTURE_HOLD_FRAMES = 3  # require N consistent frames before switching action (debounce)


def ensure_hand_landmarker_model():
    if not os.path.exists(HAND_TASK_MODEL):
        print(f"[setup] Downloading MediaPipe hand landmarker model to {HAND_TASK_MODEL} ...")
        import urllib.request
        os.makedirs(os.path.dirname(HAND_TASK_MODEL), exist_ok=True)
        urllib.request.urlretrieve(HAND_TASK_URL, HAND_TASK_MODEL)
        print("[setup] Download complete.")


def build_landmarker():
    ensure_hand_landmarker_model()
    base_options = mp_python.BaseOptions(model_asset_path=HAND_TASK_MODEL)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=mp_vision.RunningMode.VIDEO,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def landmarks_to_norm_xy(hand_landmarks):
    """MediaPipe gives normalized (0..1) x,y already; just extract them."""
    return np.array([[lm.x, lm.y] for lm in hand_landmarks], dtype=np.float32)


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


class GestureMouseController:
    def __init__(self):
        print("Loading trained gesture-classification CNN ...")
        self.model = HandGestureCNN(num_classes=len(GESTURES), in_ch=1)
        self.model.load(MODEL_PATH)
        self.model.set_mode(training=False)

        print("Loading MediaPipe hand landmarker ...")
        self.landmarker = build_landmarker()

        self.screen_w, self.screen_h = pyautogui.size()
        self.pos_history = collections.deque(maxlen=SMOOTHING)
        self.label_history = collections.deque(maxlen=GESTURE_HOLD_FRAMES)
        self.last_click_time = 0
        self.dragging = False

    def classify(self, norm_xy):
        img = landmarks_to_image(norm_xy, size=32)[None, None, :, :].astype(np.float32)
        logits = self.model.forward(img)[0]
        probs = softmax(logits)
        idx = int(np.argmax(probs))
        return GESTURES[idx], float(probs[idx])

    def act(self, gesture, conf, norm_xy):
        now = time.time()

        if conf < CONF_THRESHOLD:
            gesture = "palm_stop"  # low confidence -> treat as idle, don't act erratically

        self.label_history.append(gesture)
        stable = len(set(self.label_history)) == 1 and len(self.label_history) == GESTURE_HOLD_FRAMES
        stable_gesture = self.label_history[-1] if stable else None

        # cursor movement uses the raw (unstabilized) index-fingertip position
        # for responsiveness, but we still gate ACTIONS by the stable gesture.
        index_tip = norm_xy[8]
        screen_x = np.clip(index_tip[0], 0.05, 0.95)
        screen_y = np.clip(index_tip[1], 0.05, 0.95)
        target_x = np.interp(screen_x, [0.05, 0.95], [0, self.screen_w])
        target_y = np.interp(screen_y, [0.05, 0.95], [0, self.screen_h])
        self.pos_history.append((target_x, target_y))
        avg_x = sum(p[0] for p in self.pos_history) / len(self.pos_history)
        avg_y = sum(p[1] for p in self.pos_history) / len(self.pos_history)

        if stable_gesture is None:
            return  # not enough consistent frames yet, wait (debounce)

        if stable_gesture == "point_move":
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
            pyautogui.moveTo(avg_x, avg_y, duration=0)

        elif stable_gesture == "pinch_left_click":
            pyautogui.moveTo(avg_x, avg_y, duration=0)
            if now - self.last_click_time > CLICK_COOLDOWN:
                pyautogui.click(button="left")
                self.last_click_time = now

        elif stable_gesture == "pinch_right_click":
            pyautogui.moveTo(avg_x, avg_y, duration=0)
            if now - self.last_click_time > CLICK_COOLDOWN:
                pyautogui.click(button="right")
                self.last_click_time = now

        elif stable_gesture == "fist_drag":
            pyautogui.moveTo(avg_x, avg_y, duration=0)
            if not self.dragging:
                pyautogui.mouseDown()
                self.dragging = True

        elif stable_gesture == "peace_scroll_up":
            pyautogui.scroll(40)

        elif stable_gesture == "three_finger_scroll_down":
            pyautogui.scroll(-40)

        elif stable_gesture == "palm_stop":
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
            # idle: no cursor movement, no clicks

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam (device 0).")

        print("Running. Show your hand to the camera. Press 'q' to quit.")
        t_start_ns = time.monotonic_ns()
        last_ts_ms = -1
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = (time.monotonic_ns() - t_start_ns) // 1_000_000
                if timestamp_ms <= last_ts_ms:
                    timestamp_ms = last_ts_ms + 1
                last_ts_ms = timestamp_ms
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

                gesture_text = "no hand"
                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    norm_xy = landmarks_to_norm_xy(hand)
                    gesture, conf = self.classify(norm_xy)
                    self.act(gesture, conf, norm_xy)
                    gesture_text = f"{gesture} ({conf*100:.0f}%)"

                    h, w, _ = frame.shape
                    for x, y in norm_xy:
                        cv2.circle(frame, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)

                cv2.putText(frame, gesture_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 255), 2)
                cv2.imshow("Hand Gesture Mouse Controller (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except pyautogui.FailSafeException:
            print("PyAutoGUI fail-safe triggered (cursor moved to screen corner). Exiting safely.")
        finally:
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
            cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()


if __name__ == "__main__":
    GestureMouseController().run()
