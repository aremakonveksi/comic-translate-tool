"""Deteksi kandidat balon bicara + classifier terlatih (models/bubble_clf.npz).

Alur: gambar -> mask area terang -> connected component -> fitur geometri/fotometri
-> bubble_clf (logistic regression) -> region balon yang layak di-OCR sebagai SATU unit.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlutil

FEATS = ["area_frac", "w_frac", "h_frac", "log_aspect", "extent", "solidity",
         "roundness", "whiteness", "mean_lum", "ink_frac", "edge_density", "log_area"]

_clf = None


def classifier():
    global _clf
    if _clf is None:
        _clf = mlutil.load_model("bubble_clf") or {"__rules__": np.array([1])}
    return _clf


def _features(g, mask, x, y, w, h, area):
    H, W = g.shape
    roi = mask[:h, :w]  # mask sudah dipotong ke bounding box
    white = float((roi > 0).mean()) if roi.size else 0.0
    sub = g[y:y + h, x:x + w]
    lum = float(sub.mean()) / 255.0 if sub.size else 0.0
    ink = float((sub < 90).sum()) / max(1, sub.size)
    edge = float((cv2.Canny(sub, 80, 160) > 0).mean()) if sub.size else 0.0
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = rnd = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        a = cv2.contourArea(c)
        per = cv2.arcLength(c, True) or 1.0
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull) or 1.0
        solid = float(a / ha)
        rnd = float(4 * np.pi * a / (per * per))
    aspect = w / max(1.0, float(h))
    return [area / (W * H), w / W, h / H, float(np.log(max(aspect, 1e-3))),
            area / float(w * h), solid, rnd, white, lum, ink, edge,
            float(np.log(max(area, 1)))]


def candidates(img_bgr, min_area=900, min_w=36, min_h=24):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    bright = (g >= 200).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < min_area or w < min_w or h < min_h:
            continue
        if area > 0.55 * W * H or w > 0.98 * W:
            continue
        mask = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        f = _features(g, mask, x, y, w, h, area)
        out.append({"box": (x, y, x + w, y + h), "feats": f,
                    "mask": mask, "area": area})
    return out


def score(regions):
    if not regions:
        return regions
    clf = classifier()
    if "__rules__" in clf:  # fallback sebelum model dilatih
        for r in regions:
            f = dict(zip(FEATS, r["feats"]))
            r["p"] = 1.0 if (f["whiteness"] > 0.6 and f["extent"] > 0.4
                             and f["roundness"] > 0.12 and f["ink_frac"] > 0.01) else 0.0
        return regions
    X = np.array([r["feats"] for r in regions])
    ps = mlutil.predict_logreg(clf, X)
    for r, p in zip(regions, ps):
        r["p"] = float(p)
    return regions


def _subs(mask_full, parts, box, p, feats=None):
    """Bongkot daftar mask lobus (koordinat lokal) jadi region-region unit."""
    x0, y0, _, _ = box
    tot = int(mask_full.sum()) or 1
    subs = []
    for m in parts:
        if int(m.sum()) < 0.15 * tot:
            continue  # sisa kecil = ekor/buntut, ikut lobus besar saja
        ys, xs = np.where(m > 0)
        bx = (x0 + int(xs.min()), y0 + int(ys.min()),
              x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
        subs.append({"box": bx, "p": p, "area": int(m.sum()),
                     "mask": np.ascontiguousarray(m[ys.min():ys.max() + 1,
                                                   xs.min():xs.max() + 1]),
                     "feats": feats})
    return subs


def _split_by_waist(reg, img_bgr):
    """Pecah balon menyatu yang TIDAK punya leher sempit di distance transform.

    Dua balon yang meleleh jadi satu gumpalan tetap meninggalkan PINGGANG di
    kontur (lekukan cekung) - dideteksi lewat convexity defect. Garis antara dua
    titik pinggang terdalam membelah mask; validasi: kedua belahan cukup luas dan
    KEDUANYA berisi tinta teks (balon tanpa isi tidak dipecah).
    """
    mask = reg["mask"]
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [reg]
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 30 or cv2.contourArea(c) < 0.5 * int(mask.sum()):
        return [reg]
    hull = cv2.convexHull(c, returnPoints=False)
    if hull is None or len(hull) < 4:
        return [reg]
    try:
        defects = cv2.convexityDefects(c, hull)
    except cv2.error:
        return [reg]
    if defects is None:
        return [reg]
    lim = 0.16 * min(h, w)
    cands = []
    for i in range(defects.shape[0]):
        s, e, f, d = [int(v) for v in defects[i].ravel()[:4]]
        depth = d / 256.0
        if depth >= lim:
            cands.append((depth, tuple(int(v) for v in c[f][0])))
    if len(cands) < 2:
        return [reg]
    cands.sort(reverse=True)
    best = None
    for a in range(len(cands)):
        for b in range(a + 1, len(cands)):
            p1 = np.array(cands[a][1], float)
            p2 = np.array(cands[b][1], float)
            far = float(np.hypot(*(p1 - p2)))
            if best is None or far > best[0]:
                best = (far, p1, p2)
    # Ambang jarak longgar: balon yang tumpang-tindih dalam punya pinggang pendek.
    # Pencegah salah potong sesungguhnya adalah validasi tinta di bawah - satu
    # balon utuh yang terbelah pasti punya belahan tanpa teks.
    if best is None or best[0] < 0.22 * min(h, w):
        return [reg]
    _, p1, p2 = best
    sep = np.zeros((h, w), np.uint8)
    cv2.line(sep, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 1,
             thickness=max(3, int(0.02 * min(h, w))))
    cut = mask.copy()
    cut[sep > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cut, 8)
    if n < 3:
        return [reg]
    order = sorted(range(1, n), key=lambda k: -int(st[k, cv2.CC_STAT_AREA]))
    parts = []
    for k in order[:2]:
        if int(st[k, cv2.CC_STAT_AREA]) < 0.22 * int(mask.sum()):
            return [reg]  # belahan terlalu timpang = bukan sepasang balon
        parts.append(((lab == k) & (mask > 0)).astype(np.uint8))
    if len(parts) < 2:
        return [reg]
    # validasi tinta: kedua belahan harus berisi teks
    if img_bgr is not None:
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        bx = reg["box"]
        g = g[bx[1]:bx[1] + h, bx[0]:bx[0] + w]
        for m in parts:
            ink = int(((g < 110) & (m > 0)).sum()) if g.shape == m.shape else 1
            if ink < max(30, 0.004 * int(m.sum())):
                return [reg]
    return _subs(mask, parts, reg["box"], reg["p"], reg.get("feats")) or [reg]


def _split_one(reg, img_bgr=None, sep_frac=0.45, min_core=250, core_frac=0.07,
               saddle_max=0.5):
    """Pecah komponen balon kembar (gandeng/menyatu lewat leher sempit).

    Dua balon yang menempel jadi SATU komponen terang; kalau dibiarkan, OCR
    membaca isi keduanya sebagai satu unit dan terjemahan digambar memotong
    di tengah. Pemecahan: distance transform -> inti lobus (dist >= sep_frac*maks)
    -> jika >=2 inti dan leher di antaranya sempit (saddle < saddle_max), pecah
    dengan watershed pada -dist sehingga tiap lobus jadi unit sendiri. Bila inti
    hanya satu (balon meleleh tanpa leher sempit), coba pecah lewat pinggang
    kontur (convexity defect).
    """
    mask = reg["mask"]
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    mx = float(dist.max())
    if mx < 10:
        return [reg]
    core = (dist >= sep_frac * mx).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cent = cv2.connectedComponentsWithStats(core, 8)
    ids = [i for i in range(1, n)
           if int(st[i, cv2.CC_STAT_AREA]) >= max(min_core, core_frac * int(mask.sum()))]
    if len(ids) < 2:
        return _split_by_waist(reg, img_bgr)
    # uji leher: nilai dist minimum di garis lurus antar pusat inti
    H, W = mask.shape
    pts = [(float(cent[i][0]), float(cent[i][1])) for i in ids]
    saddle = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            p1, p2 = np.array(pts[a]), np.array(pts[b])
            t = np.linspace(0.0, 1.0, 64)[:, None] * (p2 - p1)[None, :] + p1[None, :]
            vals = [dist[int(y), int(x)] for x, y in t
                    if 0 <= int(y) < H and 0 <= int(x) < W and mask[int(y), int(x)] > 0]
            if vals:
                saddle.append(min(vals) / mx)
    if not saddle or min(saddle) >= saddle_max:
        return [reg]
    markers = np.zeros(mask.shape, np.int32)
    for k, i in enumerate(ids, 1):
        markers[lab == i] = k
    seed = (-dist / max(mx, 1e-6) * 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(seed, cv2.COLOR_GRAY2BGR), markers)
    parts = [((markers == k) & (mask > 0)).astype(np.uint8)
             for k in range(1, len(ids) + 1)]
    return _subs(mask, parts, reg["box"], reg["p"], reg.get("feats")) or [reg]


def detect(img_bgr, thresh=0.5):
    regs = score(candidates(img_bgr))
    keep = [r for r in regs if r["p"] >= thresh]
    out = []
    for r in keep:
        out.extend(_split_one(r, img_bgr))
    out.sort(key=lambda r: (r["box"][1], r["box"][0]))
    return out


def detect_path(path, thresh=0.5):
    im = cv2.imread(str(path))
    if im is None:
        raise IOError(f"gambar tidak terbaca: {path}")
    return detect(im, thresh), im
