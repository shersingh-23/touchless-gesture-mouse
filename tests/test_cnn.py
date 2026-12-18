"""
test_cnn.py
===========
Verifies the hand-written CNN (src/cnn_scratch.py) is mathematically
correct by comparing its ANALYTIC gradients (from manual backprop) against
NUMERICAL gradients (finite differences), and validates full network
forward/backward/Adam/save-load and trained model inference.

Run:
    python tests/test_cnn.py
    pytest tests/test_cnn.py -v
"""
import os
import sys
import tempfile

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cnn_scratch import (
    Adam,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    HandGestureCNN,
    MaxPool2D,
    ReLU,
    softmax_cross_entropy,
)
from dataset import GESTURES, _make_gesture, build_dataset, landmarks_to_image, train_val_test_split


def numerical_gradient(f, x, h=1e-5):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + h
        fxh1 = f()
        x[idx] = old - h
        fxh2 = f()
        x[idx] = old
        grad[idx] = (fxh1 - fxh2) / (2 * h)
        it.iternext()
    return grad


def rel_error(a, b):
    return np.max(np.abs(a - b) / (np.maximum(1e-8, np.abs(a) + np.abs(b))))


def test_conv2d_gradient():
    np.random.seed(0)
    x = np.random.randn(2, 1, 8, 8).astype(np.float64)
    conv = Conv2D(1, 3, k=3, padding=1)
    conv.W = conv.W.astype(np.float64)
    conv.b = conv.b.astype(np.float64)

    def loss_fn():
        out = conv.forward(x)
        return np.sum(out ** 2)

    out = conv.forward(x)
    dout = 2 * out
    conv.backward(dout)
    dW_analytic = conv.dW

    dW_numeric = numerical_gradient(loss_fn, conv.W)
    err = rel_error(dW_analytic, dW_numeric)
    print(f"  Conv2D weight grad rel_error = {err:.2e}  {'OK' if err < 1e-4 else 'FAIL'}")
    assert err < 1e-4


def test_dense_gradient():
    np.random.seed(1)
    x = np.random.randn(4, 10).astype(np.float64)
    dense = Dense(10, 5)
    dense.W = dense.W.astype(np.float64)
    dense.b = dense.b.astype(np.float64)

    def loss_fn():
        out = dense.forward(x)
        return np.sum(out ** 2)

    out = dense.forward(x)
    dout = 2 * out
    dense.backward(dout)

    dW_numeric = numerical_gradient(loss_fn, dense.W)
    err = rel_error(dense.dW, dW_numeric)
    print(f"  Dense weight grad rel_error = {err:.2e}  {'OK' if err < 1e-4 else 'FAIL'}")
    assert err < 1e-4


def test_softmax_ce_gradient():
    np.random.seed(2)
    logits = np.random.randn(6, 4).astype(np.float64)
    y = np.array([0, 1, 2, 3, 1, 0])

    def loss_fn():
        loss, _, _ = softmax_cross_entropy(logits, y)
        return loss

    _, dlogits, _ = softmax_cross_entropy(logits, y)
    dlogits_numeric = numerical_gradient(loss_fn, logits)
    err = rel_error(dlogits, dlogits_numeric)
    print(f"  Softmax+CE grad rel_error = {err:.2e}  {'OK' if err < 1e-4 else 'FAIL'}")
    assert err < 1e-4


def test_maxpool_gradient():
    np.random.seed(3)
    x = np.random.randn(2, 2, 8, 8).astype(np.float64)
    pool = MaxPool2D(2, 2)

    def loss_fn():
        out = pool.forward(x)
        return np.sum(out ** 2)

    out = pool.forward(x)
    dout = 2 * out
    dx_analytic = pool.backward(dout)
    dx_numeric = numerical_gradient(loss_fn, x)
    err = rel_error(dx_analytic, dx_numeric)
    print(f"  MaxPool2D input grad rel_error = {err:.2e}  {'OK' if err < 1e-4 else 'FAIL'}")
    assert err < 1e-4


def test_dropout_and_network_roundtrip():
    np.random.seed(4)
    drop = Dropout(p=0.3)
    x = np.ones((4, 16), dtype=np.float32)
    drop.training = False
    assert np.allclose(drop.forward(x), x)

    model = HandGestureCNN(num_classes=len(GESTURES), in_ch=1)
    opt = Adam(lr=1e-3)
    xb = np.random.randn(8, 1, 32, 32).astype(np.float32)
    yb = np.arange(8) % len(GESTURES)

    model.set_mode(training=False)
    loss_before, _, _ = softmax_cross_entropy(model.forward(xb), yb)

    model.set_mode(training=True)
    for _ in range(5):
        loss_step, dlogits, _ = softmax_cross_entropy(model.forward(xb), yb)
        model.backward(dlogits)
        opt.step(model.all_params_and_grads())

    model.set_mode(training=False)
    loss_after, _, _ = softmax_cross_entropy(model.forward(xb), yb)
    assert loss_after < loss_before

    with tempfile.TemporaryDirectory() as tmpdir:
        weights_path = os.path.join(tmpdir, "weights.npz")
        model.save(weights_path)
        reloaded = HandGestureCNN(num_classes=len(GESTURES), in_ch=1)
        reloaded.load(weights_path)
        assert np.array_equal(model.predict(xb), reloaded.predict(xb))
    print("  Dropout + HandGestureCNN + Adam + save/load roundtrip  OK")


def test_pretrained_model_on_canonical_gestures_and_test_split():
    model_path = os.path.join(PROJECT_ROOT, "models", "hand_gesture_cnn.npz")
    assert os.path.exists(model_path), f"Missing trained weights: {model_path}"

    model = HandGestureCNN(num_classes=len(GESTURES), in_ch=1)
    model.load(model_path)

    # Canonical prototypes should all classify into their own class
    for idx, label in enumerate(GESTURES):
        img = landmarks_to_image(_make_gesture(label), size=32)[None, None, :, :].astype(np.float32)
        pred = int(model.predict(img)[0])
        assert pred == idx, f"Expected {label} ({idx}), got {GESTURES[pred]} ({pred})"

    # Held-out test split should exceed 99% accuracy
    X, y, _ = build_dataset(n_per_class=900, seed=42, img_size=32)
    _, _, (X_te, y_te) = train_val_test_split(X, y)
    acc = float(np.mean(model.predict(X_te) == y_te))
    print(f"  Pretrained CNN held-out test accuracy = {acc * 100:.2f}%  OK")
    assert acc >= 0.99


if __name__ == "__main__":
    print("Running gradient checks and model verification tests...")
    test_dense_gradient()
    test_conv2d_gradient()
    test_maxpool_gradient()
    test_softmax_ce_gradient()
    test_dropout_and_network_roundtrip()
    test_pretrained_model_on_canonical_gestures_and_test_split()
    print("All tests passed: backprop gradients and trained CNN verified.")
