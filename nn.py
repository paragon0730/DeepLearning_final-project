"""NumPy로 직접 만든 MLP 회귀 모델 (입력은 scipy 희소 행렬 가능).

구조: 입력 -> Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear(출력 수)
손실은 MSE, 최적화는 Adam. 미분은 직접 계산한다.
"""
import numpy as np
from scipy import sparse


class MLP:
    def __init__(self, n_in, hidden=(128, 32), n_out=1, dropout=0.3, lr=1e-3, weight_decay=1e-5, seed=0):
        self.rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, n_out]
        self.W, self.b = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.W.append((self.rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.b.append(np.zeros(b, np.float32))
        self.dropout, self.lr, self.wd = dropout, lr, weight_decay
        self.params = self.W + self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X, train=False):
        acts, masks = [X], []
        h = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            if i == last:
                h = z
            else:
                h = np.maximum(z, 0)
                if train and self.dropout > 0:
                    mask = (self.rng.random(h.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
                    h = h * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            acts.append(h)
        return h, acts, masks

    def predict(self, X, batch=2048):
        out = [self.forward(X[i:i + batch])[0] for i in range(0, X.shape[0], batch)]
        return np.vstack(out)

    def backward(self, acts, masks, grad_out):
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        g = grad_out
        for i in range(len(self.W) - 1, -1, -1):
            a = acts[i]
            gW[i] = np.asarray(a.T @ g) if sparse.issparse(a) else a.T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = g @ self.W[i].T
                if masks[i - 1] is not None:
                    g = g * masks[i - 1]
                g = g * (acts[i] > 0)
        return gW, gb

    def step(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, (p, g) in enumerate(zip(self.params, grads)):
            if k < len(self.W):
                g = g + self.wd * p
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p -= (self.lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)

    def fit(self, X, y, X_val, y_val, epochs=20, batch=128, patience=4, log=None):
        """val MSE가 가장 낮았던 가중치를 남긴다."""
        y = np.asarray(y, np.float32).reshape(len(y), -1)
        y_val = np.asarray(y_val, np.float32).reshape(len(y_val), -1)
        n = X.shape[0]
        best, best_state, bad = np.inf, None, 0
        for ep in range(epochs):
            order = self.rng.permutation(n)
            for i in range(0, n, batch):
                idx = order[i:i + batch]
                out, acts, masks = self.forward(X[idx], train=True)
                grad = 2 * (out - y[idx]) / len(idx)
                gW, gb = self.backward(acts, masks, grad.astype(np.float32))
                self.step(gW + gb)
            val_mse = float(np.mean((self.predict(X_val) - y_val) ** 2))
            if log:
                log(f"  epoch {ep + 1:2d}  val_mse {val_mse:.4f}")
            if val_mse < best - 1e-4:
                best, bad = val_mse, 0
                best_state = [p.copy() for p in self.params]
            else:
                bad += 1
                if bad >= patience:
                    break
        for p, s in zip(self.params, best_state):
            p[...] = s
        return best
