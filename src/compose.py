"""Jahit tile 800x1000 dari pembaca webtoon jadi halaman utuh: potong hanya di sambungan bersih."""
import os

import cv2
import numpy as np

ROWS = 6
TOL = 12.0
MAX_H = 9000


def seam_is_clean(top_img, bot_img):
    a = top_img[-ROWS:].mean(axis=0)
    b = bot_img[:ROWS].mean(axis=0)
    return max(float(a.std()), float(b.std())) < TOL


def plan(tiles, max_h=MAX_H):
    """tiles: list path (urut). Kembalikan list grup, tiap grup = list path."""
    groups, cur = [], []
    cur_h = 0
    for p in tiles:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h = img.shape[0]
        if not cur:
            cur, cur_h = [p], h
            continue
        prev = cv2.imread(cur[-1], cv2.IMREAD_GRAYSCALE)
        if seam_is_clean(prev, img) or cur_h + h > max_h:
            groups.append(cur)
            cur, cur_h = [p], h
        else:
            cur.append(p)
            cur_h += h
    if cur:
        groups.append(cur)
    return groups


def stitch(group, out_path, seam_px=0):
    imgs = [cv2.imread(p) for p in group]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return None
    h = sum(i.shape[0] for i in imgs)
    w = max(i.shape[1] for i in imgs)
    canvas = np.full((h, w, 3), 255, np.uint8)
    y = 0
    for i in imgs:
        canvas[y:y + i.shape[0], :i.shape[1]] = i
        y += i.shape[0]
    cv2.imwrite(out_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_path


def compose_all(src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tiles = sorted(os.path.join(src_dir, f) for f in os.listdir(src_dir)
                   if f.lower().endswith((".webp", ".jpg", ".png")))
    groups = plan(tiles)
    outs = []
    for gi, g in enumerate(groups):
        out = os.path.join(out_dir, f"p{gi:04d}.jpg")
        stitch(g, out)
        outs.append(out)
    return outs, groups


if __name__ == "__main__":
    import sys
    src, dst = sys.argv[1], sys.argv[2]
    outs, groups = compose_all(src, dst)
    sizes = [len(g) for g in groups]
    print(f"tiles={sum(sizes)} halaman={len(outs)}")
    print("grup berisi tile:", {k: sizes.count(k) for k in sorted(set(sizes))})
    import PIL.Image as I
    hs = [I.open(o).height for o in outs]
    print(f"tinggi halaman: min={min(hs)} max={max(hs)} rata2={sum(hs)//len(hs)}")
