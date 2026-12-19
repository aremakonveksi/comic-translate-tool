"""Masker huruf presisi: hanya piksel HURUF yang dihapus, bukan muka/gambar di sekitarnya.

Masalah yang dibuatkan modul ini: penghapus teks lama memakai ambang "beda dari warna
dasar balon". Di balon yang menempel ke muka/rambut, piksel muka juga beda dari putih,
jadi ikut ter-inpaint — teks baru jadi menimpa gambar. Sebaliknya, huruf tipis abu-abu
kadang di bawah ambang sehingga sisa huruf Inggris masih terlihat.

Pendekatan (image processing + model terlatih):
1. perbesar 2x, perkirakan latar lokal dengan median blur (huruf tipis hilang di sana),
2. selisih |piksel - latar| -> kandidat guratan,
3. connected component -> fitur bentuk (tinggi relatif baris, ketebalan guratan,
   keteraturan, kontras, solidity, sentuh tepi),
4. logistic regression `models/glyph_clf.npz` memutuskan mana HURUF dan mana GAMBAR,
5. ulangi 1-4 pada hasil inpaint: kalau masih ada guratan kuat, perluas mask
   (self-correcting, jadi tidak ada huruf yang tertinggal).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlutil

FEATS = ["log_h", "log_aspect", "extent", "solidity", "stroke_ratio",
         "contrast", "roundness", "border_touch", "area_frac"]

_clf = None


def model():
    global _clf
    if _clf is None:
        _clf = mlutil.load_model("glyph_clf")
    return _clf


def _unit(gray):
    """Perbesar 2x supaya guratan 1-2 px jadi 2-4 px dan filtrat bentuknya stabil."""
    return cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)


def _bg(g):
    """Latar lokal: median blur besar; guratan huruf (tipis) terhapus dari latar."""
    h, w = g.shape
    k = max(9, int(0.20 * min(h, w)) | 1)
    k = min(k, 61)
    return cv2.medianBlur(g, k)


def candidates(g, thr_scale=0.9, min_diff=28):
    """Komponen kandidat guratan + fitur bentuknya (skala unit 2x)."""
    h, w = g.shape
    bg = _bg(g)
    diff = np.abs(g.astype(np.int16) - bg.astype(np.int16)).astype(np.uint8)
    # dua polaritas (tinta gelap di latar terang, teks putih di latar gelap)
    thr = max(min_diff, int(thr_scale * float(np.percentile(diff, 88))))
    m = (diff >= thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, cw, ch, area = [int(v) for v in st[i]]
        if area < 12 or ch < 5 or cw < 2:
            continue
        if ch > 0.75 * h or cw > 0.9 * w:
            continue
        comp = (lab[y:y + ch, x:x + cw] == i)
        dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
        stroke = 2.0 * float(dt.max())
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        solid = rnd = 0.0
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            a = cv2.contourArea(c)
            per = cv2.arcLength(c, True) or 1.0
            hull = cv2.convexHull(c)
            ha = cv2.contourArea(hull) or 1.0
            solid = float(a / ha)
            rnd = float(4 * np.pi * a / (per * per))
        out.append({"x": x, "y": y, "w": cw, "h": ch, "area": area, "comp": comp,
                    "stroke": stroke, "solid": solid, "rnd": rnd,
                    "contrast": float(diff[y:y + ch, x:x + cw][comp].mean()) / 255.0})
    return out, diff


def features(comps, shape):
    if not comps:
        return np.zeros((0, len(FEATS)))
    H, W = shape
    hs = np.array([c["h"] for c in comps], float)
    med_h = float(np.median(hs)) or 1.0
    rows = []
    for c in comps:
        aspect = c["w"] / max(1.0, float(c["h"]))
        border = 1.0 if (c["x"] <= 1 or c["y"] <= 1 or c["x"] + c["w"] >= W - 1
                         or c["y"] + c["h"] >= H - 1) else 0.0
        rows.append([float(np.log(max(c["h"], 1) / med_h)), float(np.log(max(aspect, 1e-3))),
                     c["area"] / float(c["w"] * c["h"]), c["solid"],
                     min(2.0, c["stroke"] / max(1.0, c["h"])), c["contrast"], c["rnd"],
                     border, c["area"] / float(W * H)])
    return np.array(rows, dtype=np.float64)


def _probs(comps, shape, bundle):
    if bundle is None or not comps:
        return np.ones(len(comps))
    return mlutil.predict_logreg(bundle, features(comps, shape))


def _text_sized(c, med_h, max_aspect=2.8):
    """Komponen setinggi huruf lain di unit yang sama (huruf menempel tetap ikut).

    Huruf yang saling menempel menyatu jadi satu komponen lebar; model bentuk
    menilainya "gambar" (skor rendah) sehingga tintanya tertinggal — itu sebabnya
    masih ada sisa "THE" di halaman peringatan. Di unit yang isinya memang satu
    baris teks (kotak hasil OCR baris), komponen selebar/se tinggi huruf lain
    dipastikan huruf.
    """
    ar = c["w"] / max(1.0, float(c["h"]))
    return (0.55 * med_h <= c["h"] <= 1.5 * med_h and ar <= max_aspect
            and c["stroke"] <= 0.55 * c["h"] and c["contrast"] >= 0.22)


def mask_rgb(rgb, bundle=None, iters=3, min_p=0.35, thr_scale=0.9, min_diff=28,
             dil=3, min_frac=0.34, recover=0.0):
    """Mask piksel huruf (uint8 0/1) seukuran `rgb`. Aman untuk balon di atas gambar.

    `recover` > 0 dipakai untuk kotak BARIS teks (bukan balon): komponen yang
    bentuknya seukuran huruf diterima walau skor modelnya rendah, supaya huruf
    yang menyatu tidak tertinggal.
    """
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    work = g.copy()
    mask = np.zeros_like(g, np.uint8)
    bundle = model() if bundle is None else bundle
    for _ in range(max(1, iters)):
        u = _unit(work)
        comps, _ = candidates(u, thr_scale, min_diff)
        if not comps:
            break
        ps = _probs(comps, u.shape, bundle)
        med_h = float(np.median([c["h"] for c in comps])) or 1.0
        add = np.zeros_like(u, np.uint8)
        kept = 0
        for c, p in zip(comps, ps):
            if p < min_p and not (recover > 0 and _text_sized(c, med_h)):
                continue
            add[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]] |= \
                c["comp"].astype(np.uint8)
            kept += 1
        if not kept:
            break
        # turunkan ke skala asli: rata-rata area -> piksel yang separuh tertutup tetap ikut
        small = (cv2.resize(add.astype(np.float32), (g.shape[1], g.shape[0]),
                            interpolation=cv2.INTER_AREA) >= min_frac).astype(np.uint8)
        before = int(mask.sum())
        mask |= small
        if int(mask.sum()) == before:
            break
        # hapus yang sudah tercakup, cari sisa guratan di sisa gambar
        erased = work.copy()
        m3 = cv2.dilate(small, np.ones((3, 3), np.uint8))
        erased[m3 > 0] = cv2.medianBlur(work, 5)[m3 > 0]
        work = erased
    return cv2.dilate(mask, np.ones((dil, dil), np.uint8)) if dil > 1 else mask


def coverage_boxes(rgb, boxes, bundle=None):
    """Fraksi piksel huruf yang TIDAK tercakup mask (untuk audit sisa teks)."""
    mask = mask_rgb(rgb, bundle)
    tot = 0
    for (x0, y0, x1, y1) in boxes:
        tot += int(mask[max(0, y0):y1, max(0, x0):x1].sum())
    return tot
