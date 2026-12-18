import numpy as np

# The 7 gesture classes this project recognizes, chosen to directly map to
# mouse actions (subset/analog of the HaGRID gesture taxonomy: palm, fist,
# one, peace, ok, etc.)
GESTURES = [
    "palm_stop",              # open palm                        -> idle / pause tracking
    "fist_drag",               # closed fist                      -> click-and-drag toggle
    "point_move",               # index finger only                 -> move cursor
    "pinch_left_click",         # thumb+index pinch                 -> left click
    "pinch_right_click",        # thumb+pinky pinch                 -> right click
    "peace_scroll_up",          # index+middle up (V)               -> scroll up
    "three_finger_scroll_down", # index+middle+ring up (3 fingers)  -> scroll down
]
NUM_CLASSES = len(GESTURES)

# MediaPipe Hands 21-landmark topology (index -> name) and bone connections
FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm arch
]


def _base_hand():
    """A neutral, roughly upright open-palm hand in normalized (0..1) coords."""
    pts = np.zeros((21, 2))
    pts[0] = [0.5, 0.85]  # wrist
    finger_bases = {"thumb": (0.30, 0.62), "index": (0.40, 0.30),
                     "middle": (0.50, 0.22), "ring": (0.60, 0.28),
                     "pinky": (0.70, 0.38)}
    for name, ids in FINGERS.items():
        bx, by = finger_bases[name]
        wrist = pts[0]
        for i, joint in enumerate(ids):
            t = (i + 1) / len(ids)
            pts[joint] = wrist + (np.array([bx, by]) - wrist) * (0.5 + 0.5 * t)
    return pts


def _curl_finger(pts, name, amount):
    """amount in [0,1]: 0 = fully extended, 1 = fully curled into palm."""
    wrist = pts[0].copy()
    ids = FINGERS[name]
    tip = pts[ids[-1]]
    target = wrist + (tip - wrist) * (1 - 0.85 * amount)
    for i, joint in enumerate(ids):
        t = (i + 1) / len(ids)
        pts[joint] = pts[joint] * (1 - amount) + (wrist + (target - wrist) * t) * amount
    return pts


def _make_gesture(label):
    pts = _base_hand()
    if label == "palm_stop":
        pass  # all fingers extended
    elif label == "fist_drag":
        for f in FINGERS:
            pts = _curl_finger(pts, f, amount=0.95)
    elif label == "point_move":
        for f in ["thumb", "middle", "ring", "pinky"]:
            pts = _curl_finger(pts, f, amount=0.9)
    elif label == "pinch_left_click":
        for f in ["middle", "ring", "pinky"]:
            pts = _curl_finger(pts, f, amount=0.85)
        # pull thumb tip toward index tip
        pts[4] = pts[8] * 0.55 + pts[4] * 0.45
    elif label == "pinch_right_click":
        for f in ["index", "middle", "ring"]:
            pts = _curl_finger(pts, f, amount=0.85)
        # pull thumb tip toward pinky tip
        pts[4] = pts[20] * 0.55 + pts[4] * 0.45
    elif label == "peace_scroll_up":
        for f in ["thumb", "ring", "pinky"]:
            pts = _curl_finger(pts, f, amount=0.9)
    elif label == "three_finger_scroll_down":
        # index + middle + ring extended, thumb and pinky curled
        for f in ["thumb", "pinky"]:
            pts = _curl_finger(pts, f, amount=0.9)
    else:
        raise ValueError(label)
    return pts


def _augment(pts, rng):
    theta = rng.uniform(-0.35, 0.35)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    center = pts.mean(axis=0)
    pts = (pts - center) @ R.T + center
    scale = rng.uniform(0.85, 1.15)
    pts = (pts - center) * scale + center
    shift = rng.uniform(-0.08, 0.08, size=2)
    pts = pts + shift
    pts = pts + rng.normal(0, 0.012, size=pts.shape)  # jitter noise
    return np.clip(pts, 0.02, 0.98)


def landmarks_to_image(pts, size=32, line_width=1):
    """Render 21 (x,y) landmarks + bone connections into a size x size image."""
    import cv2
    img = np.zeros((size, size), dtype=np.float32)
    px = (pts * (size - 1)).astype(np.int32)
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(px[a]), tuple(px[b]), color=1.0, thickness=line_width)
    for x, y in px:
        cv2.circle(img, (x, y), radius=1, color=1.0, thickness=-1)
    return img


def build_dataset(n_per_class=900, seed=42, img_size=32):
    """Returns X (N,1,H,W) float32 in [0,1], y (N,) int labels, label names."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label_idx, label in enumerate(GESTURES):
        for _ in range(n_per_class):
            pts = _make_gesture(label)
            pts = _augment(pts, rng)
            img = landmarks_to_image(pts, size=img_size)
            X.append(img[None, :, :])
            y.append(label_idx)
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], GESTURES


def train_val_test_split(X, y, val_frac=0.15, test_frac=0.15, seed=0):
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    val_idx = idx[:n_val]
    test_idx = idx[n_val:n_val + n_test]
    train_idx = idx[n_val + n_test:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])
