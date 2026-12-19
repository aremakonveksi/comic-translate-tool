"""Latih 3 model ML: bubble_clf (deteksi balon), register_clf (deteksi bahasa baku), rerank_clf (pilih terjemahan).

Data latih:
  bubble_clf   : tile asli chapter + label lemah dari keterbacaan OCR (balon = ada teks terbaca).
  register_clf : data/labels/register_seed.jsonl (pasangan baku vs santai yang sama makna).
  rerank_clf   : distilasi rubrik ke atas kandidat terjemahan (santai / baku / identik / terpotong).

Semua model = logistic regression (numpy murni) + standardisasi + class weight.
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlutil
import rerank
import segment

ROOT = mlutil.ROOT
LAB = os.path.join(ROOT, "data", "labels")


# ---------------------------------------------------------------- bubble_clf
def _label_region(args):
    """Label lemah: region dianggap balon kalau teksnya benar-benar terbaca."""
    import cv2
    import ocr
    path, feats, box, tmp = args
    im = cv2.imread(path)
    if im is None:
        return None
    t = ocr.ocr_box(im, box, tmp=tmp)
    letters = sum(ch.isalpha() for ch in t)
    toks = [w for w in t.split() if sum(ch.isalpha() for ch in w) >= 2]
    clean_ratio = letters / max(1, len(t))
    if letters >= 8 and len(toks) >= 2 and clean_ratio > 0.65:
        y = 1
    elif letters < 4 or len(toks) == 0:
        y = 0
    else:
        return None  # ambigu, jangan dipakai
    return feats, y


def train_bubble(tiles_dir, sample=80, workers=6):
    tiles = sorted(glob.glob(os.path.join(tiles_dir, "*.webp")) +
                   glob.glob(os.path.join(tiles_dir, "*.jpg")) +
                   glob.glob(os.path.join(tiles_dir, "*.png")))
    if not tiles:
        raise SystemExit(f"tidak ada tile di {tiles_dir}")
    step = max(1, len(tiles) // sample)
    pick = tiles[::step][:sample]
    jobs = []
    import cv2
    for i, p in enumerate(pick):
        im = cv2.imread(p)
        if im is None:
            continue
        for r in segment.candidates(im):
            jobs.append((p, r["feats"], r["box"], os.path.join(ROOT, "data", f"tmp_b{i}.png")))
    print(f"[bubble] {len(pick)} tile -> {len(jobs)} kandidat region", flush=True)
    X, y = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_label_region, jobs, chunksize=8):
            if res is not None:
                X.append(res[0])
                y.append(res[1])
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    pos = int(y.sum())
    print(f"[bubble] data latih {len(y)} (balon={pos}, bukan={len(y)-pos})", flush=True)
    if pos < 10 or len(y) - pos < 10:
        raise SystemExit("[bubble] data tidak seimbang, tambah tile")
    bundle = mlutil.fit_logreg(X, y, l2=3e-3, lr=0.5, epochs=2500)
    acc, folds = mlutil.cv_accuracy(X, y, k=5, l2=3e-3, lr=0.5, epochs=2500)
    mlutil.save_model("bubble_clf", bundle, meta={"feats": segment.FEATS, "n": len(y),
                                                  "pos": pos, "cv_acc": acc})
    np.savez(os.path.join(LAB, "bubble_set.npz"), X=X, y=y)
    print(f"[bubble] CV accuracy={acc:.4f} per-fold={[round(a,3) for a in folds]}", flush=True)
    return acc


# -------------------------------------------------------------- register_clf
def _register_dataset():
    X, y = [], []
    with open(os.path.join(LAB, "register_seed.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            X.append(mlutil.text_features(d["text"]))
            y.append(float(d["label"]))
    # data nyata: hasil pipeline lama (cenderung baku) + efek pemetaan glosarium
    old = os.path.join(ROOT, "data", "corpus", "old_pairs.json")
    if os.path.exists(old):
        with open(old, encoding="utf-8") as f:
            pairs = json.load(f)
        for id_text in pairs.values():
            b, s = mlutil.marker_counts(id_text)
            if b >= 1 and s == 0:
                X.append(mlutil.text_features(id_text)); y.append(0.0)
            elif s >= 1 and b == 0:
                X.append(mlutil.text_features(id_text)); y.append(1.0)
    return np.array(X), np.array(y)


def train_register():
    X, y = _register_dataset()
    pos = int(y.sum())
    print(f"[register] data latih {len(y)} (santai={pos}, baku={len(y)-pos})", flush=True)
    bundle = mlutil.fit_logreg(X, y, l2=1e-3, lr=0.5, epochs=1500)
    acc, folds = mlutil.cv_accuracy(X, y, k=5, l2=1e-3, lr=0.5, epochs=1500)
    mlutil.save_model("register_clf", bundle, meta={"dim": mlutil.DIM, "n": len(y),
                                                    "cv_acc": acc})
    np.savez(os.path.join(LAB, "register_set.npz"), X=X, y=y)
    print(f"[register] CV accuracy={acc:.4f} per-fold={[round(a,3) for a in folds]}", flush=True)
    return acc


# ---------------------------------------------------------------- rerank_clf
def train_rerank():
    pairs = []
    with open(os.path.join(LAB, "register_seed.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    baku = [r["text"] for r in rows if r["label"] == 0]
    santai = [r["text"] for r in rows if r["label"] == 1]
    en = ["You don't have to do this alone.", "What the hell is that thing?!",
          "Get out of here, now!", "I'll protect you until the end.",
          "Everyone has already left this building.", "Do you really want to do this?",
          "Stop moving and raise your hands.", "We don't have much time left."]
    X, y = [], []
    for s in santai:
        for src in en:
            sc = rerank.rubric(src, s)
            X.append(rerank.featurize(src, s)); y.append(1.0 if sc >= 0.8 else 0.0)
    for b in baku:
        for src in en:
            sc = rerank.rubric(src, b)
            X.append(rerank.featurize(src, b)); y.append(1.0 if sc >= 0.8 else 0.0)
        # kandidat rusak: identik dengan sumber, terpotong, karakter aneh
        X.append(rerank.featurize("Get out of here, now!", b)); y.append(0.0)
        X.append(rerank.featurize("I'll protect you until the end.", b[:max(4, len(b)//3)])); y.append(0.0)
        X.append(rerank.featurize("What the hell is that thing?!", b + " ||| ~~")); y.append(0.0)
    X = np.array(X, dtype=float); y = np.array(y, dtype=float)
    pos = int(y.sum())
    print(f"[rerank] data latih {len(y)} (bagus={pos}, buruk={len(y)-pos})", flush=True)
    bundle = mlutil.fit_logreg(X, y, l2=5e-3, lr=0.4, epochs=3000)
    acc, folds = mlutil.cv_accuracy(X, y, k=5, l2=5e-3, lr=0.4, epochs=3000)
    mlutil.save_model("rerank_clf", bundle, meta={"feats": rerank.FEATS, "n": len(y),
                                                 "cv_acc": acc})
    np.savez(os.path.join(LAB, "rerank_set.npz"), X=X, y=y)
    print(f"[rerank] CV accuracy={acc:.4f} per-fold={[round(a,3) for a in folds]}", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default=r"C:\Users\user\.zcode\workspace\draft-b4459194-9e47-4104-a03e-1eda296ce290\comic\work\ch1")
    ap.add_argument("--sample", type=int, default=80)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-bubble", action="store_true")
    args = ap.parse_args()

    os.makedirs(mlutil.MODELS, exist_ok=True)
    os.makedirs(LAB, exist_ok=True)
    rep = {}
    if not args.skip_bubble:
        rep["bubble_clf"] = train_bubble(args.tiles, args.sample, args.workers)
    rep["register_clf"] = train_register()
    rep["rerank_clf"] = train_rerank()
    with open(os.path.join(mlutil.MODELS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("METRICS " + json.dumps({k: round(v, 4) for k, v in rep.items()}), flush=True)


if __name__ == "__main__":
    main()
