"""CART (Classification and Regression Trees) murni numpy — tanpa sklearn.

Algoritma: Breiman, Friedman, Olshen & Stone (1984), varian Gini untuk klasifikasi.
Split greedy per fitur pada kandidat ambang (kuantil), berhenti saat gain kecil /
kedalaman maksimum / daun terlalu kecil. Model disimpan sebagai JSON supaya bisa
dibaca AI lain dan diaudit manusia.
"""
import json
import os

import numpy as np

FEATURE_NAMES = []


def _gini(w, p, wt):
    """Gini terbobot simpul: pr = bobot positif / bobot total -> (gini skalar, total)."""
    if wt <= 0:
        return 0.0, 0.0
    pr = float(np.sum(p) / wt)
    return 2.0 * pr * (1.0 - pr), float(wt)


def _best_split(X, y, w, feats, min_leaf, bins):
    n, d = X.shape
    base_g, base_w = _gini(w, w * y, w.sum())
    best = None
    for f in feats:
        col = X[:, f]
        if np.all(col == col[0]):
            continue
        qs = np.unique(np.quantile(col, np.linspace(0.05, 0.95, bins)))
        if len(qs) == 0:
            continue
        for t in qs:
            m = col <= t
            nl = int(m.sum())
            if nl < min_leaf or n - nl < min_leaf:
                continue
            wl, wr = w[m], w[~m]
            gl, wl_t = _gini(wl, wl * y[m], wl.sum())
            gr, wr_t = _gini(wr, wr * y[~m], wr.sum())
            gain = base_g * base_w - (gl * wl_t + gr * wr_t)
            if best is None or gain > best[0]:
                best = (gain, int(f), float(t), m)
    return best


class CART:
    def __init__(self, max_depth=4, min_leaf=8, bins=24, min_gain=1e-6):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.bins = bins
        self.min_gain = min_gain
        self.root = None
        self.importance = None

    def fit(self, X, y, w=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
        self.importance = np.zeros(X.shape[1])
        self.root = self._build(X, y, w, 0, list(range(X.shape[1])))
        return self

    def _build(self, X, y, w, depth, feats):
        p = float((w * y).sum() / max(1e-9, w.sum()))
        node = {"p": p, "n": float(w.sum())}
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or p in (0.0, 1.0):
            return node
        b = _best_split(X, y, w, feats, self.min_leaf, self.bins)
        if b is None or b[0] <= self.min_gain:
            return node
        gain, f, t, m = b
        node.update({"f": f, "t": t})
        self.importance[f] += gain
        node["l"] = self._build(X[m], y[m], w[m], depth + 1, feats)
        node["r"] = self._build(X[~m], y[~m], w[~m], depth + 1, feats)
        return node

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out = np.empty(len(X))
        for i, row in enumerate(X):
            n = self.root
            while "f" in n:
                n = n["l"] if row[n["f"]] <= n["t"] else n["r"]
            out[i] = n["p"]
        return out

    def predict(self, X, thr=0.5):
        return (self.predict_proba(X) >= thr).astype(int)

    # ---- simpan / muat (JSON, bisa dibaca AI lain) ----
    def to_dict(self, feature_names=None):
        imp = (self.importance / max(1e-9, self.importance.sum())).round(4)
        return {"algo": "CART-gini", "max_depth": self.max_depth,
                "min_leaf": self.min_leaf, "bins": self.bins,
                "features": feature_names or [],
                "importance": {str(i): float(v) for i, v in enumerate(imp) if v > 0.001},
                "tree": self.root}

    @staticmethod
    def from_dict(d):
        t = CART(max_depth=d.get("max_depth", 4), min_leaf=d.get("min_leaf", 8),
                 bins=d.get("bins", 24))
        t.root = d["tree"]
        return t

    def save(self, path, feature_names=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(feature_names), f, ensure_ascii=False, indent=1)
        return path

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            return CART.from_dict(json.load(f))
