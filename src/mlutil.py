"""Fondasi ML tanpa dependensi berat: logistic regression + hashing fitur (numpy murni)."""
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logreg(X, y, l2=1e-3, lr=0.6, epochs=1200, class_weight=True):
    """Latih logistic regression (full-batch GD). Mengembalikan bundle dict."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Xs = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Xs.shape[1])
    if class_weight:
        pos = max(y.sum(), 1.0)
        neg = max(len(y) - y.sum(), 1.0)
        sw = np.where(y > 0.5, len(y) / (2 * pos), len(y) / (2 * neg))
    else:
        sw = np.ones(len(y))
    for _ in range(epochs):
        p = sigmoid(Xs @ w)
        g = Xs.T @ ((p - y) * sw) / len(y) + l2 * w
        w -= lr * g
    return {"w": w, "mu": mu, "sd": sd}


def predict_logreg(bundle, X):
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    Xs = np.hstack([(X - bundle["mu"]) / bundle["sd"], np.ones((len(X), 1))])
    return sigmoid(Xs @ bundle["w"])


def save_model(name, bundle, meta=None):
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.join(MODELS, name + ".npz")
    np.savez(path, **bundle)
    if meta is not None:
        with open(os.path.join(MODELS, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


def load_model(name):
    path = os.path.join(MODELS, name + ".npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def kfold_indices(n, k=5, seed=7):
    idx = np.random.RandomState(seed).permutation(n)
    return [idx[i::k] for i in range(k)]


def cv_accuracy(X, y, k=5, **kw):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    accs = []
    for fold in kfold_indices(len(y), k):
        mask = np.ones(len(y), dtype=bool)
        mask[fold] = False
        b = fit_logreg(X[mask], y[mask], **kw)
        p = predict_logreg(b, X[fold]) >= 0.5
        accs.append(float((p == (y[fold] > 0.5)).mean()))
    return float(np.mean(accs)), [round(a, 4) for a in accs]


# ---------- hashing fitur teks (char n-gram) ----------
DIM = 512


def _h(tok):
    return int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % DIM


def text_features(s):
    """char 3-gram + word unigram hashing + penanda baku/santai eksplisit."""
    s = " " + (s or "").lower().strip() + " "
    v = np.zeros(DIM + 1)
    for i in range(len(s) - 3):
        v[_h("3:" + s[i:i + 3])] += 1.0
    for w in s.split():
        v[_h("w:" + w)] += 1.6
    v += 0.35 * np.log1p(v)
    norm = np.linalg.norm(v[:DIM]) or 1.0
    v[:DIM] /= norm
    b, s = marker_counts(s)
    v[DIM] = float(np.clip((s - b) / 2.0, -1.0, 1.0))  # fitur eksplisit register
    return v


# "kalian" sengaja TIDAK dihitung baku: itu bentuk jamak kedua yang wajar dipakai
# di bahasa santai (yang baku adalah "Anda semua"/"para pembaca").
BAKU = ("anda", "apakah", "telah", "adalah", "tersebut", "merupakan", "demikian",
        "sehingga", "saya", "tidak dapat", "tidak akan", "ialah")
SANTAI = ("nggak", "gak", "udah", "gimana", "kamu", "aku", "banget", "sih",
          "deh", "nih", "dong", "kok", "aja", "bego", "gila", "anjir", "brengsek",
          "emang", "beneran", "kayak", "cuma", "tau")

_BAKU_RE = None
_SANTAI_RE = None


def _res():
    global _BAKU_RE, _SANTAI_RE
    if _BAKU_RE is None:
        import re
        _BAKU_RE = re.compile(r"\b(" + "|".join(map(re.escape, BAKU)) + r")\b", re.I)
        _SANTAI_RE = re.compile(r"\b(" + "|".join(map(re.escape, SANTAI)) + r")\b", re.I)
    return _BAKU_RE, _SANTAI_RE


def marker_counts(text):
    """(jumlah penanda baku, jumlah penanda santai) — pencocokan kata utuh."""
    br, sr = _res()
    t = text or ""
    return len(br.findall(t)), len(sr.findall(t))
