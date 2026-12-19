"""Cari setelan masker huruf terbaik: huruf terlewat sekecil mungkin, gambar tidak ikut hilang.

Grid kecil (bukan gas): skala ambang x min_p x pelebaran, diukur di halaman yang
dikeluhkan user (balon di atas muka) + beberapa halaman lain.
"""
import itertools
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import glyphmask  # noqa: E402
import train_glyph as tg  # noqa: E402
from eval_glyph import gt_mask  # noqa: E402


def main(pages_dir, which):
    files = sorted(f for f in os.listdir(pages_dir) if f.lower().endswith((".jpg", ".png")))
    pages = []
    for idx in which:
        if idx >= len(files):
            continue
        p = os.path.join(pages_dir, files[idx])
        bgr = cv2.imread(p)
        H, W = bgr.shape[:2]
        tmp = os.path.join(os.path.dirname(pages_dir), "_tune.png")
        cv2.imwrite(tmp, cv2.resize(bgr, (W * 2, H * 2), interpolation=cv2.INTER_LANCZOS4))
        ws = [w for w in tg.words(tmp, scale=2) if float(w["y1"] - w["y0"]) >= 4]
        if not ws:
            continue
        gt, box = gt_mask(ws, bgr)
        outb = ~cv2.dilate(box.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        crops = [(c["box"], bgr[c["box"][1]:c["box"][3], c["box"][0]:c["box"][2]])
                 for c in tg.line_crops(ws, W, H)]
        pages.append((gt, outb, crops))
        print(f"halaman {idx}: huruf={int(gt.sum())} potongan={len(crops)}")
    n_gt = sum(int(g.sum()) for g, _, _ in pages)
    for thr, minp, dil in itertools.product([0.35, 0.45, 0.5], [0.15, 0.3], [5, 7]):
        miss = spill = 0
        for gt, outb, crops in pages:
            m = np.zeros(gt.shape, np.uint8)
            for (x0, y0, x1, y1), cr in crops:
                if cr.size == 0:
                    continue
                m[y0:y1, x0:x1] |= glyphmask.mask_rgb(
                    cv2.cvtColor(cr, cv2.COLOR_BGR2RGB), min_p=minp, thr_scale=thr, dil=dil)
            mb = m.astype(bool)
            miss += int((gt & ~mb).sum())
            spill += int((mb & outb).sum())
        print(f"thr={thr} min_p={minp} dil={dil}: terlewat={100.0*miss/n_gt:5.2f}% "
              f"gambar-terhapus={spill} px ({100.0*spill/n_gt:5.2f}% dari huruf)")


if __name__ == "__main__":
    main(sys.argv[1], [int(v) for v in sys.argv[2].split(",")])
