"""Latih masker huruf (models/glyph_clf) dari halaman komik sendiri.

Label otomatis: kata hasil Tesseract (conf>=60) = HURUF; komponen lain di potongan
yang sama = GAMBAR/tepi balon. Potongan dibuat seperti potongan saat render
(balon/baris + tepi 12%), jadi distribusi latih = distribusi pakai.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import glyphmask  # noqa: E402
import mlutil  # noqa: E402

TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def words(png, scale=2):
    r = subprocess.run([TESS, png, "stdout", "--psm", "3", "-l", "eng", "tsv"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    out = []
    for ln in (r.stdout or "").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        try:
            conf = float(f[10])
        except ValueError:
            continue
        if conf < 60:
            continue
        out.append({"x0": int(f[6]) / scale, "y0": int(f[7]) / scale,
                    "x1": (int(f[6]) + int(f[8])) / scale,
                    "y1": (int(f[7]) + int(f[9])) / scale, "text": f[11]})
    return out


def line_crops(ws, W, H, pad=0.30):
    """Kelompokkan kata per baris -> potongan seperti unit render (dengan tepi)."""
    rows = {}
    for w in ws:
        key = int(round((w["y0"] + w["y1"]) / 2 / 12))
        rows.setdefault(key, []).append(w)
    crops = []
    for items in rows.values():
        x0 = min(i["x0"] for i in items)
        y0 = min(i["y0"] for i in items)
        x1 = max(i["x1"] for i in items)
        y1 = max(i["y1"] for i in items)
        bh = max(1.0, y1 - y0)
        gx, gy = 0.12 * (x1 - x0) + 4, pad * bh + 4
        box = (int(max(0, x0 - gx)), int(max(0, y0 - gy)),
               int(min(W, x1 + gx)), int(min(H, y1 + gy)))
        if box[2] - box[0] < 24 or box[3] - box[1] < 16:
            continue
        crops.append({"box": box, "words": items})
    return crops


def main(pages_dirs, out_npz, per_dir=30):
    dirs = [d for d in pages_dirs.split(";") if d.strip()]
    X, y, npages, ncrops = [], [], 0, 0
    for pages_dir in dirs:
        files = sorted(f for f in os.listdir(pages_dir)
                       if f.lower().endswith((".jpg", ".png", ".webp")))
        if not files:
            continue
        step = max(1, len(files) // per_dir)       # ambil merata, bukan 200 file per judul
        files = files[::step][:per_dir]
        for fn in files:
            bgr = cv2.imread(os.path.join(pages_dir, fn))
            if bgr is None:
                continue
            H, W = bgr.shape[:2]
            if max(H, W) > 1800:                   # tile raksasa: cukup versi 1x
                sc = 1800.0 / max(H, W)
                bgr = cv2.resize(bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
                H, W = bgr.shape[:2]
            tmp = os.path.join(os.path.dirname(out_npz), "_g.png")
            cv2.imwrite(tmp, cv2.resize(bgr, (W * 2, H * 2), interpolation=cv2.INTER_LANCZOS4))
            ws = words(tmp)
            if not ws:
                continue
            npages += 1
            for c in line_crops(ws, W, H):
                x0, y0, x1, y1 = c["box"]
                crop = bgr[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                u = glyphmask._unit(g)
                comps, _ = glyphmask.candidates(u)
                if not comps:
                    continue
                feats = glyphmask.features(comps, u.shape)
                lab = []
                for cmp_ in comps:
                    ys, xs = np.nonzero(cmp_["comp"])
                    ys = ys / 2.0 + cmp_["y"] / 2.0 + y0      # koordinat halaman
                    xs = xs / 2.0 + cmp_["x"] / 2.0 + x0
                    inside = np.zeros(len(xs), bool)
                    for w in c["words"]:
                        inside |= ((xs >= w["x0"] - 1) & (xs <= w["x1"] + 1)
                                   & (ys >= w["y0"] - 1) & (ys <= w["y1"] + 1))
                    frac = float(inside.mean()) if len(xs) else 0.0
                    if frac >= 0.55:
                        lab.append(1.0)
                    elif frac <= 0.10:
                        lab.append(0.0)
                    else:
                        lab.append(np.nan)                    # ragu, buang
                for f, l in zip(feats, lab):
                    if np.isnan(l):
                        continue
                    X.append(f)
                    y.append(l)
                ncrops += 1
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    np.savez(out_npz, X=X, y=y)
    acc, folds = mlutil.cv_accuracy(X, y, k=5)
    bundle = mlutil.fit_logreg(X, y)
    mlutil.save_model("glyph_clf", bundle,
                      {"samples": int(len(y)), "pos": int(y.sum()),
                       "neg": int(len(y) - y.sum()), "cv_acc": round(acc, 4),
                       "folds": folds, "features": glyphmask.FEATS,
                       "pages": npages, "crops": ncrops})
    print(f"dataset={out_npz} samples={len(y)} huruf={int(y.sum())} "
          f"gambar={int(len(y)-y.sum())} crops={ncrops} halaman={npages}")
    print(f"cv_acc={acc:.3f} folds={folds}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
