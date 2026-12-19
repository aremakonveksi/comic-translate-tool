"""Uji masker huruf: berapa banyak GAMBAR ikut terhapus vs berapa huruf yang lolos.

Pembanding:
  lama  = ambang "beda dari warna dasar > 55" di dalam potongan baris (cara _clear_glyphs)
  baru  = glyphmask.mask_rgb (model glyph_clf)

Ukuran per halaman (satuan piksel skala 1x):
  huruf_terlewat = piksel huruf (kotak kata Tesseract, conf>=40) yang TIDAK tercakup mask
  gambar_terhapus = piksel mask di LUAR kotak huruf = art/muka/tepi balon yang ikut hilang
Rasio dinormalkan terhadap total piksel huruf.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import glyphmask  # noqa: E402
import train_glyph as tg  # noqa: E402


def gt_mask(ws, bgr, grow=2, dev=20):
    """Piksel TINTA asli: di dalam kotak kata DAN menyimpang dari warna dasar lokal.

    Kotak Tesseract juga memuat latar balon; kalau latar ikut dihitung "huruf",
    recall terlihat rendah padahal masker benar. Jadi latar dibuang.
    """
    H, W = bgr.shape[:2]
    box = np.zeros((H, W), np.uint8)
    for w in ws:
        box[max(0, int(w["y0"]) - grow):int(w["y1"]) + grow,
            max(0, int(w["x0"]) - grow):int(w["x1"]) + grow] = 1
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    bg = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 31).astype(np.int16)
    ink = (np.abs(g - bg) > dev).astype(np.uint8)
    return (box & ink).astype(bool), box.astype(bool)


def old_mask(crop):
    med = np.median(crop.reshape(-1, 3), axis=0)
    dist = np.abs(crop.astype(np.int16) - med.astype(np.int16)).max(axis=2)
    m = (dist > 55).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) if m.sum() >= 8 else np.zeros_like(m)


def main(pages_dir, which):
    files = sorted(f for f in os.listdir(pages_dir) if f.lower().endswith((".jpg", ".png")))
    tot_gt = tot_miss_new = tot_miss_old = tot_art_new = tot_art_old = 0
    for idx in which:
        if idx >= len(files):
            continue
        p = os.path.join(pages_dir, files[idx])
        bgr = cv2.imread(p)
        H, W = bgr.shape[:2]
        tmp = os.path.join(os.path.dirname(pages_dir), "_eval.png")
        cv2.imwrite(tmp, cv2.resize(bgr, (W * 2, H * 2), interpolation=cv2.INTER_LANCZOS4))
        ws = tg.words(tmp, scale=2)
        ws = [w for w in ws if float(w["y1"] - w["y0"]) >= 4]
        if not ws:
            continue
        gt, box = gt_mask(ws, bgr)
        n_gt = int(gt.sum())
        # ---- baru & lama: per potongan baris yang SAMA (distribusi = saat latih/render)
        new = np.zeros((H, W), np.uint8)
        old = np.zeros((H, W), np.uint8)
        for c in tg.line_crops(ws, W, H):
            x0, y0, x1, y1 = c["box"]
            cr = bgr[y0:y1, x0:x1]
            if cr.size == 0:
                continue
            old[y0:y1, x0:x1] |= old_mask(cr)
            rgb = cv2.cvtColor(cr, cv2.COLOR_BGR2RGB)
            new[y0:y1, x0:x1] |= glyphmask.mask_rgb(rgb, thr_scale=0.35, min_p=0.3, dil=7)
        new, old = new.astype(bool), old.astype(bool)
        miss_new = int((gt & ~new).sum())
        miss_old = int((gt & ~old).sum())
        outb = ~cv2.dilate(box.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        art_new = int((new & outb).sum())
        art_old = int((old & outb).sum())
        tot_gt += n_gt
        tot_miss_new += miss_new
        tot_miss_old += miss_old
        tot_art_new += art_new
        tot_art_old += art_old
        print(f"halaman {idx:>3} huruf={n_gt:>7} | BARU lewat={miss_new:>6} "
              f"({100.0 * miss_new / n_gt:5.1f}%) hapus-gambar={art_new:>7} "
              f"({100.0 * art_new / n_gt:5.1f}%) | LAMA lewat={miss_old:>6} "
              f"({100.0 * miss_old / n_gt:5.1f}%) hapus-gambar={art_old:>7} "
              f"({100.0 * art_old / n_gt:6.1f}%)")
    print(f"TOTAL huruf={tot_gt} | BARU lewat={100.0*tot_miss_new/tot_gt:.2f}% "
          f"hapus-gambar={100.0*tot_art_new/tot_gt:.2f}% | "
          f"LAMA lewat={100.0*tot_miss_old/tot_gt:.2f}% "
          f"hapus-gambar={100.0*tot_art_old/tot_gt:.2f}%")


if __name__ == "__main__":
    d = sys.argv[1]
    idx = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(62))
    main(d, idx)
