"""Kumpulan algoritma ML murni numpy (tanpa sklearn) untuk lapisan "cerdas" terjemahan.

Isi:
- CART              : decision tree Gini (lihat cart.py)
- RandomForest      : bagging + subset fitur (Breiman 2001)
- GBDT              : gradient boosting regresi-logistik (Friedman 2001)
- KNN               : k tetangga terdekat, cosine, bobot jarak
- GaussianNB        : naive Bayes Gauss (asumsi fitur independen)
- Stacking          : meta-learner logistik di atas prediksi out-of-fold semua model

Semua punya antarmuka sama: fit(X, y), predict_proba(X), predict(X).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cart import CART  # noqa: E402


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- Random Forest
class RandomForest:
    def __init__(self, n_trees=80, max_depth=6, min_leaf=4, bins=20,
                 sub_feat=0.7, seed=13):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.bins = bins
        self.sub_feat = sub_feat
        self.seed = seed
        self.trees = []
        self.cols = []

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        rs = np.random.RandomState(self.seed)
        n, d = X.shape
        k = max(2, int(round(d * self.sub_feat)))
        self.trees, self.cols = [], []
        for _ in range(self.n_trees):
            idx = rs.randint(0, n, n)                    # bootstrap
            cols = rs.choice(d, k, replace=False)        # subset fitur
            t = CART(max_depth=self.max_depth, min_leaf=self.min_leaf, bins=self.bins)
            t.fit(X[idx][:, cols], y[idx])
            self.trees.append(t)
            self.cols.append(cols)
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        ps = [t.predict_proba(X[:, c]) for t, c in zip(self.trees, self.cols)]
        return np.mean(ps, axis=0)

    def clone(self):
        return RandomForest(self.n_trees, self.max_depth, self.min_leaf, self.bins,
                            self.sub_feat, self.seed)


# ---------------------------------------------------------------------- GBDT
class _RegTree:
    """Pohon regresi kuadrat-terkecil untuk boosting (bukan klasifikasi)."""

    def __init__(self, max_depth=3, min_leaf=5, bins=20):
        self.max_depth, self.min_leaf, self.bins = max_depth, min_leaf, bins
        self.root = None

    def fit(self, X, r):
        self.root = self._build(X, r, 0)
        return self

    def _build(self, X, r, depth):
        node = {"v": float(r.mean()) if len(r) else 0.0, "n": len(r)}
        if depth >= self.max_depth or len(r) < 2 * self.min_leaf or r.std() < 1e-9:
            return node
        best = None
        for f in range(X.shape[1]):
            col = X[:, f]
            if col.max() == col.min():
                continue
            for t in np.unique(np.quantile(col, np.linspace(0.1, 0.9, self.bins))):
                m = col <= t
                if m.sum() < self.min_leaf or (~m).sum() < self.min_leaf:
                    continue
                sse = ((r[m] - r[m].mean()) ** 2).sum() + ((r[~m] - r[~m].mean()) ** 2).sum()
                if best is None or sse < best[0]:
                    best = (sse, f, float(t), m)
        if best is None:
            return node
        _, f, t, m = best
        node.update({"f": f, "t": t})
        node["l"] = self._build(X[m], r[m], depth + 1)
        node["r"] = self._build(X[~m], r[~m], depth + 1)
        return node

    def predict(self, X):
        out = np.empty(len(X))
        for i, row in enumerate(np.atleast_2d(X)):
            n = self.root
            while "f" in n:
                n = n["l"] if row[n["f"]] <= n["t"] else n["r"]
            out[i] = n["v"]
        return out


class GBDT:
    def __init__(self, n_estimators=120, lr=0.15, max_depth=3, min_leaf=4, bins=16):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth, self.min_leaf, self.bins = max_depth, min_leaf, bins
        self.trees = []
        self.base = 0.0

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        p0 = min(max(y.mean(), 1e-4), 1 - 1e-4)
        self.base = float(np.log(p0 / (1 - p0)))
        raw = np.full(len(y), self.base)
        self.trees = []
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            res = y - p                                   # pseudo-residual logistik
            t = _RegTree(self.max_depth, self.min_leaf, self.bins).fit(X, res)
            raw += self.lr * t.predict(X)
            self.trees.append(t)
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        raw = np.full(len(X), self.base)
        for t in self.trees:
            raw += self.lr * t.predict(X)
        return _sigmoid(raw)

    def clone(self):
        return GBDT(self.n_estimators, self.lr, self.max_depth, self.min_leaf, self.bins)


# ----------------------------------------------------------------------- KNN
class KNN:
    def __init__(self, k=7, metric="cosine"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        self.mu = self.X.mean(0)
        self.sd = self.X.std(0) + 1e-9
        Z = (self.X - self.mu) / self.sd
        self.Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Z = (X - self.mu) / self.sd
        Q = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        sim = Q @ self.Zn.T
        out = np.empty(len(X))
        for i in range(len(X)):
            s = sim[i]
            k = min(self.k, len(s))
            nn = np.argpartition(-s, k - 1)[:k]
            w = np.clip(s[nn], 0, None) + 1e-6
            out[i] = float((self.y[nn] * w).sum() / w.sum())
        return out

    def clone(self):
        return KNN(self.k, self.metric)


# ---------------------------------------------------------------- Gaussian NB
class GaussianNB:
    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu = np.stack([X[y < 0.5].mean(0), X[y >= 0.5].mean(0)])
        self.var = np.stack([X[y < 0.5].var(0), X[y >= 0.5].var(0)]) \
            + 1e-3 * np.stack([X.var(0), X.var(0)]) + 1e-4
        self.prior = np.array([1 - y.mean(), y.mean()])
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        ll = []
        for c in (0, 1):
            ll.append(np.log(self.prior[c] + 1e-12)
                      - 0.5 * np.sum(np.log(2 * np.pi * self.var[c])
                                     + (X - self.mu[c]) ** 2 / self.var[c], axis=1))
        L = np.stack(ll, axis=1)
        L -= L.max(axis=1, keepdims=True)
        P = np.exp(L)
        return P[:, 1] / P.sum(axis=1)

    def clone(self):
        return GaussianNB()


# ------------------------------------------------------------------- Stacking
class LogReg:
    def __init__(self, l2=1e-2, lr=0.5, epochs=800):
        self.l2, self.lr, self.epochs = l2, lr, epochs

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        w = np.zeros(Z.shape[1])
        for _ in range(self.epochs):
            p = _sigmoid(Z @ w)
            w -= self.lr * (Z.T @ (p - y) / len(y) + self.l2 * w)
        self.w = w
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        return _sigmoid(Z @ self.w)

    def clone(self):
        return LogReg(self.l2, self.lr, self.epochs)


class Stacking:
    """Meta-learner logistik di atas probabilitas out-of-fold tiap model dasar."""

    def __init__(self, bases, folds=5, seed=5):
        self.bases = bases
        self.folds = folds
        self.seed = seed
        self.fitted = []

    def _clone(self, m):
        return m.clone() if hasattr(m, "clone") else type(m)()

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        rs = np.random.RandomState(self.seed)
        idx = rs.permutation(len(y))
        oof = np.zeros((len(y), len(self.bases)))
        for f in range(self.folds):
            te = idx[f::self.folds]
            tr = np.setdiff1d(idx, te)
            for j, b in enumerate(self.bases):
                m = self._clone(b).fit(X[tr], y[tr])
                oof[te, j] = m.predict_proba(X[te])
        self.meta = LogReg().fit(oof, y)
        self.fitted = [self._clone(b).fit(X, y) for b in self.bases]
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        F = np.column_stack([m.predict_proba(X) for m in self.fitted])
        return self.meta.predict_proba(F)


# ------------------------------------------------------------------ registry
def factory(name, **kw):
    return {"tree": lambda: CART(max_depth=kw.get("max_depth", 5),
                                 min_leaf=kw.get("min_leaf", 6),
                                 bins=kw.get("bins", 24)),
            "forest": lambda: RandomForest(**kw),
            "gbdt": lambda: GBDT(**kw),
            "knn": lambda: KNN(**kw),
            "nb": lambda: GaussianNB(),
            "logreg": lambda: LogReg(**kw)}[name]()
