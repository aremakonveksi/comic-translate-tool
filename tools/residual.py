"""Ukur sisa teks SETELAH penghapusan: OCR ulang potongan yang sudah di-inpaint.

Metrik yang dipakai user: "masih kelihatan teks Inggrisnya". Jadi bukan teori —
potongan dibersihkan, lalu Tesseract membaca lagi. Kata yang masih terbaca =
sisa teks yang terlihat mata.

Dibandingkan dua cara hapus: lama (ambang >55 dari warna dasar) vs baru (glyphmask).
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import glyphmask  # noqa: E402
import train_glyph as tg  # noqa: E402

TESS = tg.TESS


def read_words(png, psm="6", min_len=2):
    r = subprocess.run([TESS, png, "stdout", "--psm", psm, "-l", "eng", "tsv"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    out = []
    for ln in (r.stdout or "").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        t = f[11].strip()
        try:
            conf = float(f[10])
        except ValueError:
            continue
        if conf >= 50 and len(t) >= min_len and any(ch.isalpha() for ch in t):
            out.append(t)
    return out


def old_mask(crop):
    med = np.median(crop.reshape(-1, 3), axis=0)
    dist = np.abs(crop.astype(np.int16) - med.astype(np.int16)).max(axis=2)
    m = (dist > 55).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) if m.sum() >= 8 else np.zeros_like(m)


def main(pages_dir, step=1):
    files = sorted(f for f in os.listdir(pages_dir) if f.lower().endswith((".jpg", ".png")))
    nw_old = nw_new = ncrops = npages = 0
    samples = []
    for i in range(0, len(files), step):
        bgr = cv2.imread(os.path.join(pages_dir, files[i]))
        if bgr is None:
            continue
        H, W = bgr.shape[:2]
        tmp = os.path.join(os.path.dirname(pages_dir), "_res.png")
        cv2.imwrite(tmp, cv2.resize(bgr, (W * 2, H * 2), interpolation=cv2.INTER_LANCZOS4))
        ws = [w for w in tg.words(tmp, scale=2) if float(w["y1"] - w["y0"]) >= 4]
        if not ws:
            continue
        npages += 1
        for c in tg.line_crops(ws, W, H):
            x0, y0, x1, y1 = c["box"]
            cr = bgr[y0:y1, x0:x1]
            if cr.size == 0:
                continue
            ncrops += 1
            mo = old_mask(cr)
            fo = cv2.inpaint(cr, mo, 5, cv2.INPAINT_TELEA) if mo.sum() >= 8 else cr
            mn = glyphmask.mask_rgb(cv2.cvtColor(cr, cv2.COLOR_BGR2RGB),
                                    thr_scale=0.35, min_p=0.3, dil=7)
            fn = cv2.inpaint(cr, mn, 5, cv2.INPAINT_TELEA) if mn.sum() >= 8 else cr
            po = os.path.join(os.path.dirname(pages_dir), "_ro.png")
            pn = os.path.join(os.path.dirname(pages_dir), "_rn.png")
            big_o = cv2.resize(fo, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
            big_n = cv2.resize(fn, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(po, big_o)
            cv2.imwrite(pn, big_n)
            wo, wn = read_words(po), read_words(pn)
            if wo:
                nw_old += len(wo)
                if len(samples) < 40:
                    samples.append(("LAMA", i, wo))
            if wn:
                nw_new += len(wn)
                samples.append(("BARU", i, wn))
    print(f"halaman={npages} potongan={ncrops}")
    print(f"kata masih terbaca setelah dihapus: LAMA={nw_old}  BARU={nw_new}")
    for tag, i, w in samples[:40]:
        print(f"  halaman {i} {tag}: {w}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
