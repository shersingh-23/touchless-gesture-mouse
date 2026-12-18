"""
cnn_scratch.py
================
A hard-coded Convolutional Neural Network implemented from first principles
using only NumPy -- no PyTorch / TensorFlow / Keras. Every layer implements
its own forward pass AND analytic backward pass (manual backprop), and
parameters are updated with a hand-written Adam optimizer.

Architecture (HandGestureCNN):
    Input  (1 x 32 x 32)  -- rendered hand-landmark skeleton image
    Conv2D(8,  3x3, pad=1)  -> ReLU
    MaxPool2D(2x2)                          -> 8  x 16 x 16
    Conv2D(16, 3x3, pad=1)  -> ReLU
    MaxPool2D(2x2)                          -> 16 x 8  x 8
    Flatten                                  -> 1024
    Dense(1024 -> 128)      -> ReLU
    Dropout(0.3)  (train-time only)
    Dense(128 -> num_classes)
    Softmax + Cross-Entropy loss

"""

import numpy as np


# --------------------------------------------------------------------------- #
# Helpers: im2col / col2im (the standard trick to make conv fast in NumPy)
# --------------------------------------------------------------------------- #
def get_im2col_indices(x_shape, field_h, field_w, padding=1, stride=1):
    N, C, H, W = x_shape
    out_h = (H + 2 * padding - field_h) // stride + 1
    out_w = (W + 2 * padding - field_w) // stride + 1

    i0 = np.repeat(np.arange(field_h), field_w)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_h), out_w)
    j0 = np.tile(np.arange(field_w), field_h * C)
    j1 = stride * np.tile(np.arange(out_w), out_h)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), field_h * field_w).reshape(-1, 1)
    return k.astype(int), i.astype(int), j.astype(int)


def im2col(x, field_h, field_w, padding=1, stride=1):
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
    k, i, j = get_im2col_indices(x.shape, field_h, field_w, padding, stride)
    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_h * field_w * C, -1)
    return cols


def col2im(cols, x_shape, field_h, field_w, padding=1, stride=1):
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    k, i, j = get_im2col_indices(x_shape, field_h, field_w, padding, stride)
    cols_reshaped = cols.reshape(C * field_h * field_w, -1, N).transpose(2, 0, 1)
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)
    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
class Conv2D:
    def __init__(self, in_ch, out_ch, k=3, padding=1, stride=1):
        self.k, self.pad, self.stride = k, padding, stride
        # He initialization
        scale = np.sqrt(2.0 / (in_ch * k * k))
        self.W = np.random.randn(out_ch, in_ch, k, k).astype(np.float32) * scale
        self.b = np.zeros((out_ch, 1), dtype=np.float32)
        self.cache = None
        self.dW = self.db = None

    def forward(self, x):
        N, C, H, W = x.shape
        F, _, HH, WW = self.W.shape
        out_h = (H + 2 * self.pad - HH) // self.stride + 1
        out_w = (W + 2 * self.pad - WW) // self.stride + 1

        x_cols = im2col(x, HH, WW, self.pad, self.stride)
        W_col = self.W.reshape(F, -1)
        out = W_col @ x_cols + self.b
        out = out.reshape(F, out_h, out_w, N).transpose(3, 0, 1, 2)
        self.cache = (x, x_cols)
        return out

    def backward(self, dout):
        x, x_cols = self.cache
        F, C, HH, WW = self.W.shape
        db = np.sum(dout, axis=(0, 2, 3)).reshape(F, 1)

        dout_reshaped = dout.transpose(1, 2, 3, 0).reshape(F, -1)
        dW = (dout_reshaped @ x_cols.T).reshape(self.W.shape)

        W_col = self.W.reshape(F, -1)
        dx_cols = W_col.T @ dout_reshaped
        dx = col2im(dx_cols, x.shape, HH, WW, self.pad, self.stride)

        self.dW, self.db = dW, db
        return dx

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size, self.stride = size, stride

    def forward(self, x):
        N, C, H, W = x.shape
        s, st = self.size, self.stride
        out_h, out_w = H // st, W // st
        x_reshaped = x[:, :, :out_h * st, :out_w * st]
        x_reshaped = x_reshaped.reshape(N, C, out_h, st, out_w, st)
        out = x_reshaped.max(axis=(3, 5))
        # build argmax mask for backward
        self.cache = (x, out, out_h, out_w)
        return out

    def backward(self, dout):
        x, out, out_h, out_w = self.cache
        N, C, H, W = x.shape
        st = self.stride
        dx = np.zeros_like(x)
        x_crop = x[:, :, :out_h * st, :out_w * st]
        x_reshaped = x_crop.reshape(N, C, out_h, st, out_w, st)
        max_mask = (x_reshaped == out[:, :, :, None, :, None])
        dout_exp = dout[:, :, :, None, :, None]
        dx_reshaped = max_mask * dout_exp
        dx[:, :, :out_h * st, :out_w * st] = dx_reshaped.reshape(N, C, out_h * st, out_w * st)
        return dx

    def params_and_grads(self):
        return []


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)

    def params_and_grads(self):
        return []


class Dense:
    def __init__(self, in_dim, out_dim):
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
        self.b = np.zeros((1, out_dim), dtype=np.float32)
        self.dW = self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = np.sum(dout, axis=0, keepdims=True)
        return dout @ self.W.T

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


class Dropout:
    def __init__(self, p=0.3):
        self.p = p
        self.training = True

    def forward(self, x):
        if self.training:
            self.mask = (np.random.rand(*x.shape) > self.p) / (1 - self.p)
            return x * self.mask
        return x

    def backward(self, dout):
        if self.training:
            return dout * self.mask
        return dout

    def params_and_grads(self):
        return []


def softmax_cross_entropy(logits, y_true):
    """logits: (N, C) raw scores. y_true: (N,) int labels."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    N = logits.shape[0]
    log_likelihood = -np.log(np.clip(probs[np.arange(N), y_true], 1e-9, 1.0))
    loss = np.sum(log_likelihood) / N
    dlogits = probs.copy()
    dlogits[np.arange(N), y_true] -= 1
    dlogits /= N
    return loss, dlogits, probs


# --------------------------------------------------------------------------- #
# Full network
# --------------------------------------------------------------------------- #
class HandGestureCNN:
    def __init__(self, num_classes=7, in_ch=1):
        self.layers = [
            Conv2D(in_ch, 8, k=3, padding=1),
            ReLU(),
            MaxPool2D(2, 2),
            Conv2D(8, 16, k=3, padding=1),
            ReLU(),
            MaxPool2D(2, 2),
            Flatten(),
            Dense(16 * 8 * 8, 128),
            ReLU(),
            Dropout(0.3),
            Dense(128, num_classes),
        ]

    def set_mode(self, training=True):
        for l in self.layers:
            if isinstance(l, Dropout):
                l.training = training

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dlogits):
        d = dlogits
        for layer in reversed(self.layers):
            d = layer.backward(d)
        return d

    def all_params_and_grads(self):
        pg = []
        for layer in self.layers:
            if hasattr(layer, "params_and_grads"):
                pg.extend(layer.params_and_grads())
        return pg

    def predict(self, x):
        self.set_mode(training=False)
        logits = self.forward(x)
        self.set_mode(training=True)
        return np.argmax(logits, axis=1)

    def save(self, path):
        params = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, (Conv2D, Dense)):
                params[f"{i}_W"] = layer.W
                params[f"{i}_b"] = layer.b
        np.savez(path, **params)

    def load(self, path):
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, (Conv2D, Dense)):
                layer.W = data[f"{i}_W"]
                layer.b = data[f"{i}_b"]


# --------------------------------------------------------------------------- #
# Hand-written Adam optimizer
# --------------------------------------------------------------------------- #
class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, params_and_grads):
        self.t += 1
        for idx, (param, grad) in enumerate(params_and_grads):
            key = id(param)
            if key not in self.m:
                self.m[key] = np.zeros_like(param)
                self.v[key] = np.zeros_like(param)
            self.m[key] = self.b1 * self.m[key] + (1 - self.b1) * grad
            self.v[key] = self.b2 * self.v[key] + (1 - self.b2) * (grad ** 2)
            m_hat = self.m[key] / (1 - self.b1 ** self.t)
            v_hat = self.v[key] / (1 - self.b2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
