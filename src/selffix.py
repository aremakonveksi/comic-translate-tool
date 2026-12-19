"""Koreksi diri halaman hasil render: cari sisa teks Inggris yang masih terbaca, hapus, tulis ulang.

Kenapa perlu: masker huruf hanya membersihkan area yang MEMANG terdeteksi sebagai teks.
Kalau detektor melewatkan satu balon, teks Inggrisnya tetap utuh — persis keluhan
"what?", "they stuck...", "it was him", "is that so?", "okay", "fuck".

Cara kerja (image processing + OCR, bukan tebakan):
1. halaman hasil render di-OCR ulang (skala 2x, TSV),
2. kata dianggap sisa Inggris bila ada di kamus Inggris (models/en_common.txt),
   bukan bagian kosakata Indonesia yang kita tulis sendiri, dan bukan nama tokoh,
3. kata-kata sisa dikelompokkan per baris -> diterjemahkan -> dihapus dengan
   masker huruf presisi -> teks Indonesia ditulis di kotak yang sama,
4. diulang maksimal 2 putaran sampai tidak ada sisa yang terbaca.
"""
import os
import re
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "models")
TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
_EN = None


def en_vocab():
    """Kamus kata Inggris yang lazim di komik (10k kata teratas)."""
    global _EN
    if _EN is None:
        _EN = set()
        p = os.path.join(MODELS, "en_common.txt")
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                _EN = {ln.strip().upper() for ln in f if ln.strip()}
    return _EN


def _clean(w):
    return re.sub(r"^[^A-Za-z']+|[^A-Za-z']+$", "", w).upper()


def page_words(pil, min_conf=45, scale=2):
    """Baca halaman (PIL) dengan Tesseract, kembalikan kata + kotak skala 1x."""
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "_selffix.png")
    im = pil.convert("RGB")
    im.resize((im.width * scale, im.height * scale), 3).save(tmp)
    try:
        r = subprocess.run([TESS, tmp, "stdout", "--psm", "3", "-l", "eng", "tsv"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=90,
                           env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    except subprocess.TimeoutExpired:
        return []
    out = []
    for ln in (r.stdout or "").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        t = f[11].strip()
        if not t:
            continue
        try:
            conf = float(f[10])
        except ValueError:
            continue
        if conf < min_conf:
            continue
        x, y, w, h = (int(f[6]) / scale, int(f[7]) / scale,
                      int(f[8]) / scale, int(f[9]) / scale)
        out.append({"x0": x, "y0": y, "x1": x + w, "y1": y + h,
                    "h": h, "text": t, "conf": conf, "word": _clean(t)})
    return out


def group_lines(ws):
    """Kata -> baris: pusat vertikal berdekatan dan jarak antar kata wajar."""
    rows = []
    for w in sorted(ws, key=lambda z: (z["y0"] + z["y1"]) / 2):
        cy = (w["y0"] + w["y1"]) / 2
        for row in rows:
            if abs(row["cy"] - cy) <= 0.55 * max(row["h"], w["h"]):
                row["ws"].append(w)
                row["cy"] = float(np.mean([(z["y0"] + z["y1"]) / 2 for z in row["ws"]]))
                row["h"] = max(row["h"], w["h"])
                break
        else:
            rows.append({"cy": cy, "h": w["h"], "ws": [w]})
    groups = []
    for row in rows:
        row["ws"].sort(key=lambda z: z["x0"])
        cur = [row["ws"][0]]
        for w in row["ws"][1:]:
            if w["x0"] - max(z["x1"] for z in cur) <= 2.2 * max(row["h"], 8):
                cur.append(w)
            else:
                groups.append(cur)
                cur = [w]
        groups.append(cur)
    out = []
    for g in groups:
        out.append({"x0": min(z["x0"] for z in g), "y0": min(z["y0"] for z in g),
                    "x1": max(z["x1"] for z in g), "y1": max(z["y1"] for z in g),
                    "text": " ".join(z["text"] for z in g),
                    "words": [z["word"] for z in g], "h": max(z["h"] for z in g)})
    return out


def _indo_words(texts):
    s = set()
    for t in texts:
        for w in re.findall(r"[A-Za-z']+", (t or "").lower()):
            s.add(w)
    return s


def erase_clusters(pil, orig_bgr, ren_bgr, clusters, pad=3):
    """Hapus presisi sisa glyph asli DI DALAM kotak yang sudah kita tulis.

    Hanya piksel yang TIDAK berubah dari gambar asli (arti: bukan teks hasil
    render kita) yang di-inpaint, jadi teks Indonesia kita di balon yang sama
    dijamin tidak tersentuh.
    """
    import cv2
    from PIL import Image
    og = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(ren_bgr, cv2.COLOR_BGR2GRAY)
    if og.shape != rg.shape:
        return 0
    H, W = og.shape
    same = (cv2.absdiff(og, rg) <= 20)
    bg = cv2.medianBlur(og, 21)
    inkpx = ((same & (cv2.absdiff(og, bg) > 45))).astype(np.uint8)
    arr = np.asarray(pil.convert("RGB")).copy()
    n = 0
    for c in clusters:
        x0, y0 = max(0, c["x0"] - pad), max(0, c["y0"] - pad)
        x1, y1 = min(W, c["x1"] + pad), min(H, c["y1"] + pad)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        m = inkpx[y0:y1, x0:x1]
        m = cv2.dilate(m, np.ones((5, 5), np.uint8)) * 255
        if int((m > 0).sum()) < 24:
            continue
        crop = arr[y0:y1, x0:x1][:, :, ::-1]
        fixed = cv2.inpaint(np.ascontiguousarray(crop), m, 4, cv2.INPAINT_TELEA)
        arr[y0:y1, x0:x1] = fixed[:, :, ::-1]
        n += 1
    if n:
        pil.paste(Image.fromarray(arr), (0, 0))
    return n


def leftover_clusters(orig_bgr, ren_bgr, dboxes, min_comp=90, min_group=3):
    """Kelompok glyph teks ASLI yang luput dari semua deteksi (lapisan terakhir).

    Latar belakang: ada teks bergaya (mis. "IS THAT SO?") yang TIDAK terbaca
    Tesseract bahkan di gambar asli 3x, jadi pendekatan "baca dulu baru hapus"
    tidak pernah melihatnya. Pendekatan ini tidak perlu membaca: cari piksel yang
    (1) TIDAK berubah oleh render, (2) kontras tinggi terhadap latar lokalnya,
    (3) di luar kotak yang sudah kita tulis, lalu (4) tersusun seperti baris
    kalimat - >=3 huruf, tinggi seragam, sejajar, jarak antar huruf wajar.
    Tekstur/efek gambar (ukuran huruf acak, miring) otomatis tersaring.
    """
    og = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(ren_bgr, cv2.COLOR_BGR2GRAY)
    if og.shape != rg.shape:
        return []
    H, W = og.shape
    same = cv2.absdiff(og, rg) <= 20
    bg = cv2.medianBlur(og, 21)
    m = ((same & (cv2.absdiff(og, bg) > 55))).astype(np.uint8)
    if dboxes:
        excl = np.zeros((H, W), np.uint8)
        for bx in dboxes:
            x0, y0, x1, y1 = [int(v) for v in bx]
            cv2.rectangle(excl, (max(0, x0 - 8), max(0, y0 - 8)),
                          (min(W - 1, x1 + 8), min(H - 1, y1 + 8)), 1, -1)
        m[excl > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in st[i]]
        if a < min_comp or h < 7 or h > 70 or w < 3:
            continue
        comps.append({"x0": x, "y0": y, "x1": x + w, "y1": y + h})
    if len(comps) < 3:
        return []
    comps.sort(key=lambda c: ((c["y0"] + c["y1"]) / 2, c["x0"]))
    rows = []
    for c in comps:
        cy = (c["y0"] + c["y1"]) / 2
        hh = c["y1"] - c["y0"]
        for row in rows:
            if abs(row["cy"] - cy) <= 0.5 * max(row["h"], hh):
                row["cs"].append(c)
                row["cy"] = (row["cy"] * (len(row["cs"]) - 1) + cy) / len(row["cs"])
                row["h"] = max(row["h"], hh)
                break
        else:
            rows.append({"cy": cy, "h": hh, "cs": [c]})
    out = []
    for row in rows:
        cs = sorted(row["cs"], key=lambda c: c["x0"])
        if len(cs) < min_group:
            continue
        hs = [c["y1"] - c["y0"] for c in cs]
        hmean = sum(hs) / float(len(hs))
        if max(hs) / max(1.0, hmean) > 1.9:      # ukuran acak = huruf gambar/SFX
            continue
        cys = [(c["y0"] + c["y1"]) / 2 for c in cs]
        if (max(cys) - min(cys)) > 0.7 * hmean:  # tidak sejajar = bukan kalimat
            continue
        gaps = [cs[i + 1]["x0"] - cs[i]["x1"] for i in range(len(cs) - 1)]
        if gaps and max(gaps) > 3.0 * hmean:     # terlalu renggang = tekstur
            continue
        out.append({"x0": min(c["x0"] for c in cs), "y0": min(c["y0"] for c in cs),
                    "x1": max(c["x1"] for c in cs), "y1": max(c["y1"] for c in cs),
                    "n": len(cs)})
    return out


def read_hard(orig_bgr, box, tmp):
    """OCR agresif untuk teks bergaya: 4x + CLAHE + Otsu + beberapa psm."""
    h, w = orig_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = orig_bgr[max(0, y0 - 6):min(h, y1 + 6), max(0, x0 - 6):min(w, x1 + 6)]
    if crop.size == 0:
        return ""
    big = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4)
    g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(3.0, (8, 8)).apply(g)
    otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    best = ""
    import ocr as _ocr
    for variant in (g, otsu):
        for psm in ("7", "6", "11", "13"):
            cv2.imwrite(tmp, variant)
            try:
                r = subprocess.run([TESS, tmp, "stdout", "--psm", psm, "-l", "eng"],
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=90,
                                   env=dict(os.environ, OMP_THREAD_LIMIT="1"))
            except subprocess.TimeoutExpired:
                continue
            t = _ocr.clean(" ".join((r.stdout or "").split()))
            if _ocr._nletters(t) > _ocr._nletters(best):
                best = t
    return best


def leftover(pil, allowed_texts=(), names=(), min_ratio=0.6, min_conf=45):
    """Baris yang masih Inggris: >='min_ratio' katanya ada di kamus Inggris."""
    en = en_vocab()
    indo = _indo_words(allowed_texts)
    nm = {str(n).upper() for n in names}
    cand = [w for w in page_words(pil, min_conf)
            if len(w["word"]) >= 2 and w["word"] not in nm
            and w["word"].lower() not in indo]
    hits = []
    for g in group_lines(cand):
        words = [w for w in g["words"] if len(w) >= 2]
        if not words:
            continue
        eng = [w for w in words if w in en and w not in nm]
        if len(eng) / float(len(words)) >= min_ratio:
            hits.append(g)
    return hits


def erase_tiny(pil, orig_bgr, ren_bgr, dboxes=None, max_h=10, min_w=4, min_group=2):
    """Hapus sisa TEKS MUNGIL liar (tinggi < max_h px) yang tidak berubah oleh
    render (temuan reviewer hlm 1: "PERINGATAN" mungil di antara dua baris).

    Syarat ketat: piksel TIDAK berubah, kontras tinggi terhadap latar, ukuran
    kecil, dan minimal min_group komponen sebaris (supaya titik/noda acak tidak
    ikut dihapus). Wilayah yang sudah kita tulisi dilewati.
    """
    import numpy as np
    import cv2
    from PIL import Image
    og = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    rg = cv2.cvtColor(ren_bgr, cv2.COLOR_BGR2GRAY)
    if og.shape != rg.shape:
        return 0
    H, W = og.shape
    same = cv2.absdiff(og, rg) <= 20
    bg = cv2.medianBlur(og, 21)
    m = (same & (cv2.absdiff(og, bg) > 55)).astype(np.uint8)
    if dboxes:
        for b in dboxes:
            x0, y0, x1, y1 = [int(v) for v in b]
            m[max(0, y0 - 6):min(H, y1 + 6), max(0, x0 - 6):min(W, x1 + 6)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    comps = []
    for k in range(1, n):
        x, y, w, h, a = [int(v) for v in st[k]]
        if 4 <= h <= max_h and w >= min_w and a >= 8:
            comps.append((x, y, w, h, k))
    if len(comps) < min_group:
        return 0
    # Daftar komponen BESAR (huruf/baris) - dipakai sebagai bukti bahwa kandidat
    # mungil ini memang potongan teks yang menyelinap di dekat baris, bukan noda
    # gambar. Tanpa bukti ini, pembersih bisa menghapus detail kecil gambar
    # (build ml44: 1914 komponen terhapus - terlalu agresif).
    besar = []
    for k in range(1, n):
        x, y, w, h, a = [int(v) for v in st[k]]
        if h >= 12 and a >= 40:
            besar.append((x, y, w, h))
    # kelompokkan sebaris (centang y mirip)
    comps.sort(key=lambda c: c[1])
    groups, used = [], set()
    for x, y, w, h, k in comps:
        if k in used:
            continue
        grp = [(x, y, w, h, k)]
        for x2, y2, w2, h2, k2 in comps:
            if k2 == k or k2 in used:
                continue
            if abs((y2 + h2 / 2) - (y + h / 2)) <= 0.6 * max(h, h2):
                grp.append((x2, y2, w2, h2, k2))
        if len(grp) >= min_group:
            gx0 = min(g[0] for g in grp)
            gx1 = max(g[0] + g[2] for g in grp)
            gy = (min(g[1] for g in grp) + max(g[1] + g[3] for g in grp)) / 2.0
            dekat = any(b[0] < gx1 and b[0] + b[2] > gx0
                        and abs((b[1] + b[3] / 2.0) - gy) <= 2.6 * b[3]
                        for b in besar)
            if not dekat:
                continue
            groups.append(grp)
            used.update(g[-1] for g in grp)
    # Pengaman: kalau kandidat terlalu banyak (>40 kelompok), itu bukan sisa teks
    # liar melainkan tekstur/gambar - jangan sentuh sama sekali.
    if len(groups) > 12:
        return 0
    erased = 0
    arr = np.asarray(pil.convert("RGB")).copy()
    for grp in groups:
        for x, y, w, h, k in grp:
            msk = (lab[y:y + h, x:x + w] == k)
            Y0, Y1 = max(0, y - 3), min(H, y + h + 3)
            X0, X1 = max(0, x - 3), min(W, x + w + 3)
            sub = arr[Y0:Y1, X0:X1]
            mm = np.zeros(sub.shape[:2], bool)
            mm[(y - Y0):(y - Y0) + h, (x - X0):(x - X0) + w] = msk
            ring = cv2.dilate(mm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ring &= ~mm
            if ring.sum() < 8:
                continue
            col = np.median(sub[ring], axis=0)
            sub[mm] = col
            erased += 1
    if erased:
        pil.paste(Image.fromarray(arr))
    return erased
