"""
train.py
========
Trains HandGestureCNN (src/cnn_scratch.py) on the landmark-image dataset
(src/dataset.py), logging real loss/accuracy every epoch, then saves:
  - models/hand_gesture_cnn.npz          (trained weights)
  - reports/figures/loss_curve.png
  - reports/figures/accuracy_curve.png
  - reports/figures/confusion_matrix.png
  - reports/metrics.json                 (final numbers used in the report)

Run:  python src/train.py
"""
import json
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cnn_scratch import HandGestureCNN, Adam, softmax_cross_entropy
from dataset import build_dataset, train_val_test_split, GESTURES


def iterate_minibatches(X, y, batch_size, rng, shuffle=True):
    n = len(y)
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]


def evaluate(model, X, y, batch_size=128):
    model.set_mode(training=False)
    correct, total, loss_sum = 0, 0, 0.0
    all_preds = []
    for start in range(0, len(y), batch_size):
        xb, yb = X[start:start + batch_size], y[start:start + batch_size]
        logits = model.forward(xb)
        loss, _, probs = softmax_cross_entropy(logits, yb)
        preds = np.argmax(probs, axis=1)
        all_preds.append(preds)
        correct += np.sum(preds == yb)
        total += len(yb)
        loss_sum += loss * len(yb)
    model.set_mode(training=True)
    return loss_sum / total, correct / total, np.concatenate(all_preds)


def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    rng = np.random.default_rng(0)
    print("[1/4] Building synthetic MediaPipe-landmark dataset ...")
    X, y, labels = build_dataset(n_per_class=900, seed=42, img_size=32)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = train_val_test_split(X, y)
    print(f"  train={len(y_tr)}  val={len(y_val)}  test={len(y_te)}  classes={labels}")

    print("[2/4] Building hard-coded NumPy CNN ...")
    model = HandGestureCNN(num_classes=len(labels), in_ch=1)
    opt = Adam(lr=1e-3)

    epochs = 18
    batch_size = 64
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("[3/4] Training ...")
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        for xb, yb in iterate_minibatches(X_tr, y_tr, batch_size, rng):
            logits = model.forward(xb)
            loss, dlogits, probs = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)
            opt.step(model.all_params_and_grads())

            ep_loss += loss * len(yb)
            ep_correct += np.sum(np.argmax(probs, axis=1) == yb)
            ep_total += len(yb)

        train_loss = ep_loss / ep_total
        train_acc = ep_correct / ep_total
        val_loss, val_acc, _ = evaluate(model, X_val, y_val)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"  epoch {epoch:2d}/{epochs}  "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    elapsed = time.time() - t0
    print(f"  training done in {elapsed:.1f}s")

    print("[4/4] Evaluating on held-out test set + saving artifacts ...")
    test_loss, test_acc, test_preds = evaluate(model, X_te, y_te)
    cm = confusion_matrix(y_te, test_preds, len(labels))
    per_class_acc = (cm.diagonal() / cm.sum(axis=1)).tolist()

    print(f"  TEST  loss={test_loss:.4f}  acc={test_acc:.4f}")

    models_dir = os.path.join(PROJECT_ROOT, "models")
    figures_dir = os.path.join(PROJECT_ROOT, "reports", "figures")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    model.save(os.path.join(models_dir, "hand_gesture_cnn.npz"))

    # ---- Plots -------------------------------------------------------- #
    epochs_range = range(1, epochs + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o", ms=3)
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss", marker="o", ms=3)
    plt.xlabel("Epoch"); plt.ylabel("Cross-Entropy Loss")
    plt.title("Training vs Validation Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "loss_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o", ms=3)
    plt.plot(epochs_range, history["val_acc"], label="Validation Accuracy", marker="o", ms=3)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "accuracy_curve.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (Test Accuracy = {test_acc*100:.2f}%)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    metrics = {
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "Adam(lr=1e-3)",
        "train_samples": len(y_tr),
        "val_samples": len(y_val),
        "test_samples": len(y_te),
        "final_train_loss": history["train_loss"][-1],
        "final_train_acc": history["train_acc"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_acc": history["val_acc"][-1],
        "test_loss": test_loss,
        "test_acc": test_acc,
        "per_class_accuracy": dict(zip(labels, per_class_acc)),
        "training_time_seconds": elapsed,
        "history": history,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }
    with open(os.path.join(PROJECT_ROOT, "reports", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved: models/hand_gesture_cnn.npz, reports/figures/*.png, reports/metrics.json")


if __name__ == "__main__":
    main()
