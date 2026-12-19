"""Render teks Indonesia rapi TANPA kotak opaque: huruf asli di-inpaint, bukan ditimpa plat.

Kenapa begini: plat putih (baik kotak penuh maupun bentuk balon) pernah menutupi
muka/rambut saat deteksi balon meleset. Inpaint mengisi hanya piksel huruf asli
dengan warna sekitarnya, jadi gambar di balik teks selalu utuh. Teks baru diberi
garis tepi (halo) supaya tetap terbaca di atas gambar apa pun.
"""
import os
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\ARIALNB.TTF",
         r"C:\Windows\Fonts\comicbd.ttf", r"C:\Windows\Fonts\arial.ttf"]
FONT = next((p for p in FONTS if os.path.exists(p)), FONTS[-1])


def _wrap(draw, text, font, max_w):
    words = text.split()
    if not words:
        return []
    rows, cur = [], words[0]
    for w in words[1:]:
        t = cur + " " + w
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            rows.append(cur)
            cur = w
    rows.append(cur)
    return rows


def _fit(draw, text, bw, bh, hi=None, lo=11):
    """Ukuran font seragam per balon, mengecil hanya kalau tidak muat."""
    if hi is None:
        hi = int(min(46, max(14, min(bw / 5.5, bh / 2.6))))
    for size in range(hi, lo - 1, -1):
        font = ImageFont.truetype(FONT, size)
        rows = _wrap(draw, text, font, bw)
        asc, desc = font.getmetrics()
        lh = int((asc + desc) * 1.04)
        if len(rows) * lh <= bh and all(draw.textlength(r, font=font) <= bw for r in rows):
            return font, rows, lh
    font = ImageFont.truetype(FONT, lo)
    return font, _wrap(draw, text, font, bw), lo


def bubble_fill(im, box, mask):
    """Warna tinta dasar balon = median piksel di dalam mask (untuk pilih warna teks)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB"))
    m = mask.astype(bool)
    if m.shape != crop.shape[:2]:
        m = np.ones(crop.shape[:2], bool)
    px = crop[m]
    if not len(px):
        return (255, 255, 255)
    return tuple(int(v) for v in np.median(px, axis=0))


def _hull(mask):
    import cv2
    m = (np.asarray(mask).astype(np.uint8) > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(m)
    if cnts:
        cv2.drawContours(hull, [cv2.convexHull(max(cnts, key=cv2.contourArea))], -1, 1, -1)
    return hull


def _fill_median(src, mask_bin, max_iter=80, min_known=3):
    """Isi area mask dengan MEDIAN piksel tetangga yang sudah diketahui.

    Pengganti TELEA di latar bertekstur: TELEA menyintesis gradien halus (itulah
    "luntur seperti kertas kena air"); median menyalin NILAI NYATA dari tekstur
    sekitar sehingga tidak ada kabut yang dikarang. Iteratif dari tepi ke dalam.
    """
    out = src.astype(np.float32)
    known = (mask_bin == 0)
    todo = (mask_bin > 0)
    if not todo.any():
        return src
    h, w = known.shape
    offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    vals = []
    for dy, dx in offs:
        sh = np.zeros_like(out)
        kn = np.zeros_like(known)
        ys0, ys1 = max(0, dy), h + min(0, dy)
        xs0, xs1 = max(0, dx), w + min(0, dx)
        sh[ys0:ys1, xs0:xs1] = out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
        kn[ys0:ys1, xs0:xs1] = known[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
        sh = np.where(kn[:, :, None], sh, np.nan)
        vals.append(sh)
    stack = np.stack(vals, axis=0)          # (8, h, w, 3)
    for _ in range(max_iter):
        cnt = (~np.isnan(stack[:, :, :, 0])).sum(axis=0)
        ready = todo & (cnt >= min_known)
        if not ready.any():
            break
        med = np.nanmedian(stack, axis=0)
        out[ready] = med[ready]
        known = known | ready
        todo = todo & ~ready
        # perbarui nilai tetangga dari piksel yang baru terisi
        for i, (dy, dx) in enumerate(offs):
            sh = np.zeros_like(out)
            kn = np.zeros_like(known)
            ys0, ys1 = max(0, dy), h + min(0, dy)
            xs0, xs1 = max(0, dx), w + min(0, dx)
            sh[ys0:ys1, xs0:xs1] = out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
            kn[ys0:ys1, xs0:xs1] = known[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
            stack[i] = np.where(kn[:, :, None], sh, np.nan)
    res = out.astype(np.uint8)
    if todo.any():                          # sisa yang belum dapat tetangga
        res = cv2.inpaint(np.ascontiguousarray(src), (todo.astype(np.uint8) * 255), 2,
                          cv2.INPAINT_TELEA)
    return res


def _ring_flat(gray, m_all, x, y, cw, ch, pad=4, max_std=15.0):
    """True bila cincin latar di sekitar komponen (x,y,w,h) RATA (std kecil).

    Komponen dengan latar rata aman dihapus dengan warna rata (nol sintesis).
    Komponen di atas gambar/muka (latar bertekstur) tidak boleh disentuh hapusan
    agresif - di situlah dulu "luntur seperti kertas kena air" terjadi.
    """
    import cv2
    H, W = gray.shape
    X0, Y0 = max(0, x - pad), max(0, y - pad)
    X1, Y1 = min(W, x + cw + pad), min(H, y + ch + pad)
    sub = gray[Y0:Y1, X0:X1]
    msk = np.ascontiguousarray((m_all[Y0:Y1, X0:X1] > 0).astype(np.uint8) * 255)
    ring = cv2.dilate(msk, np.ones((7, 7), np.uint8))
    ring[msk > 0] = 0
    ring = ring & (m_all[Y0:Y1, X0:X1] == 0)
    if int(ring.sum()) < 24:
        return False, None, None, None
    vals = sub[ring > 0]
    return float(vals.std()) < max_std, (X0, Y0, X1, Y1), msk, ring


def _clear_glyphs(im, box, mask=None, radius=4):
    """Hapus HANYA piksel huruf asli - per guratan, tanpa efek luntur.

    Kenapa per-guratan: inpaint blok besar menyintesis area luas dari pinggiran
    sehingga hasilnya luntur seperti kertas kena air (keluhan user: terjadi di
    banyak balon dan muka karakter). Guratan huruf itu tipis - diisi dari
    tetangga langsungnya hasilnya bersih. Latar yang RATA bahkan tidak perlu
    sintesis: cukup ditimpa warna rata-rata cincin di sekeliling komponen.
    Komponen di latar bertekstur (muka/gambar) hanya disentuh bila model glyph
    yakin itu huruf, dan sintesisnya dibatasi dalam bbox guratan itu saja.
    """
    import cv2
    from glyphmask import mask_rgb
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB"))
    h, w = crop.shape[:2]
    if h < 6 or w < 6:
        return
    m = mask_rgb(crop, thr_scale=0.35, min_p=0.30, dil=7,
                 recover=0.0 if mask is not None else 0.02)
    gray0 = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if mask is None:
        # kotak BARIS (narasi/SFX): hapusan klasifikasi sering parsial. Guratan
        # berukuran huruf dengan latar RATA = pasti teks -> hapus agresif.
        # Latar bertekstur (art/muka) TIDAK disentuh agresif - di situlah luntur.
        bg0 = cv2.medianBlur(gray0, 21)
        agg = (np.abs(gray0.astype(np.int16) - bg0.astype(np.int16)) > 40).astype(np.uint8)
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(agg, 8)
        cands = []
        for k in range(1, n2):
            x2, y2, w2, h2, a2 = [int(v) for v in st2[k]]
            if a2 < 16 or h2 < 6 or h2 > 0.85 * h or w2 > 0.95 * w:
                continue
            cands.append((x2, y2, w2, h2, k))
        keep = np.zeros_like(agg)
        for x2, y2, w2, h2, k in cands:
            ok, _, _, _ = _ring_flat(gray0, agg, x2, y2, w2, h2)
            if ok:
                keep[lab2 == k] = 1          # latar rata: aman total
                continue
            # latar bertekstur: wajib ada tetangga sebaris (huruf berderet)
            cy2, cx2 = y2 + h2 / 2.0, x2 + w2 / 2.0
            bro = any(o != (x2, y2, w2, h2, k)
                      and abs((o[1] + o[3] / 2.0) - cy2) <= 0.6 * h2
                      and 0.3 < o[3] / float(h2) < 2.5
                      and abs((o[0] + o[2] / 2.0) - cx2) < 6.0 * h2
                      for o in cands)
            if bro:
                keep[lab2 == k] = 1
        m = m | keep
    if mask is not None:
        # Zona hapus = guratan glyph asli + 2px (resep reviewer). Dulu dipotong
        # ke mask balon saja, sehingga anti-alias huruf di tepi tertinggal dan
        # pita abu muncul lagi. Pengisian tetap dibedakan di bawah: dalam mask
        # -> warna interior balon, di luar -> median tetangga.
        bg0 = cv2.medianBlur(gray0, 21)
        agg = (np.abs(gray0.astype(np.int16) - bg0.astype(np.int16)) > 40).astype(np.uint8)
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(agg, 8)
        cands = []
        for k in range(1, n2):
            x2, y2, w2, h2, a2 = [int(v) for v in st2[k]]
            if a2 < 16 or h2 < 6 or h2 > 0.85 * h or w2 > 0.95 * w:
                continue
            cands.append((x2, y2, w2, h2, k))
        keep = np.zeros_like(agg)
        # Syarat "mirip huruf" (temuan reviewer hlm 44: rambut/wajah guru ikut
        # dihapus). Tinta huruf komik hampir hitam (median <=60) dan bentuknya
        # rasio huruf; garis gambar lebih abu (40-130) dan memanjang (ar 0.1-0.4).
        # Syarat kedua: minimal 3 guratan sebaris - huruf selalu berderet,
        # garis rambut tidak.
        def _glyph_like(c):
            _, _, w2, h2, k = c
            if int(st2[k, 4]) > 3000:
                return False
            if float(np.median(gray0[lab2 == k])) > 60:
                return False
            ar2 = w2 / float(max(1, h2))
            return 0.18 <= ar2 <= 2.3

        gset = [c for c in cands if _glyph_like(c)]
        for x2, y2, w2, h2, k in gset:
            cy2 = y2 + h2 / 2.0
            row = [o for o in gset
                   if abs((o[1] + o[3] / 2.0) - cy2) <= 0.45 * h2
                   and 0.6 <= o[3] / float(h2) <= 1.7]
            if len(row) < 3:
                continue  # guratan tunggal: ragu -> biarkan gambar menang
            keep[lab2 == k] = 1
        m = m | cv2.dilate(keep, np.ones((5, 5), np.uint8))
    if m.sum() < 8:
        return None
    src = np.ascontiguousarray(crop[:, :, ::-1])  # BGR
    fixed = src.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        x, y, cw, ch, a = [int(v) for v in st[k]]
        X0, Y0 = max(0, x - 4), max(0, y - 4)
        X1, Y1 = min(w, x + cw + 4), min(h, y + ch + 4)
        sub = fixed[Y0:Y1, X0:X1]
        msk = np.ascontiguousarray((lab[Y0:Y1, X0:X1] == k).astype(np.uint8) * 255)
        ring = cv2.dilate(msk, np.ones((7, 7), np.uint8))
        ring[msk > 0] = 0
        ring = ring & (m[Y0:Y1, X0:X1] == 0)
        if int(ring.sum()) < 24:
            continue
        msk_d = cv2.dilate(msk, np.ones((3, 3), np.uint8))
        inside_b = False
        if mask is not None:
            mi2 = mask[:h, :w] > 0
            cxk2, cyk2 = X0 + cw // 2, Y0 + ch // 2
            inside_b = (0 <= cyk2 < h and 0 <= cxk2 < w and bool(mi2[cyk2, cxk2]))
        if not inside_b and int(msk.sum()) > 1800:
            continue  # di luar balon & besar = bagian gambar: "jika ragu, jangan hapus"
        vals = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)[ring > 0]
        # Penjaga MUKA: mask balon bisa meluas sampai wajah, sehingga guratan
        # mata/alis dianggap "teks dalam balon" lalu ditimpa putih (hlm 44: wajah
        # guru hilang). Guratan yang cincinnya bukan putih/kertas (kulit, bayangan)
        # TIDAK dihapus - "kalau ragu, biarkan gambar menang".
        if mask is not None and inside_b and float(np.median(vals)) < 196:
            continue
        if float(vals.std()) < 14.0:
            use_bubble = False
            if mask is not None:
                mi = mask[:h, :w] > 0
                cxk, cyk = X0 + cw // 2, Y0 + ch // 2
                # warna interior balon HANYA untuk guratan di dalam balon;
                # guratan di luar balon tetap pakai median cincin (bukan putih)
                use_bubble = (int(mi.sum()) > 64 and 0 <= cyk < h and 0 <= cxk < w
                              and bool(mi[cyk, cxk]))
            if use_bubble:
                col = np.median(crop[mask[:h, :w] > 0], axis=0)[::-1]
            else:
                col = np.median(sub[ring > 0], axis=0)
            sub[msk_d > 0] = col          # latar rata: timpa warna, nol sintesis
        else:
            small = _fill_median(np.ascontiguousarray(sub), msk_d > 0)
            sub[msk_d > 0] = small[msk_d > 0]  # salin nilai tekstur nyata
    # Verifikasi hantu huruf: sisa guratan samar di area kerja, ditangani dengan
    # cara yang sama (timpa warna rata / inpaint per komponen), maks 2 putaran.
    for _ in range(2):
        gz = cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY)
        bgz = cv2.medianBlur(gz, 21)
        res = (np.abs(gz.astype(np.int16) - bgz.astype(np.int16)) > 25)
        res = (res & (cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0)).astype(np.uint8)
        n3, lab3, st3, _ = cv2.connectedComponentsWithStats(res, 8)
        hit = False
        for k in range(1, n3):
            x3, y3, w3, h3, a3 = [int(v) for v in st3[k]]
            # Ambang kecil (4 px / 3 px tinggi): bercak sisa teks asli berukuran
            # 2-6 px dulu lolos dan terlihat sebagai titik hitam di PDF. Putaran
            # ini hanya menyentuh piksel di sekitar guratan (dilate(m,7)), jadi
            # detail gambar jauh dari teks tidak ikut tersentuh.
            if a3 < 4 or h3 < 3 or h3 > 0.9 * h:
                continue
            X0, Y0 = max(0, x3 - 4), max(0, y3 - 4)
            X1, Y1 = min(w, x3 + w3 + 4), min(h, y3 + h3 + 4)
            sub = fixed[Y0:Y1, X0:X1]
            msk = np.ascontiguousarray((lab3[Y0:Y1, X0:X1] == k).astype(np.uint8) * 255)
            ring = cv2.dilate(msk, np.ones((7, 7), np.uint8))
            ring[msk > 0] = 0
            if int(ring.sum()) < 24:
                continue
            msk_d = cv2.dilate(msk, np.ones((3, 3), np.uint8))
            vals = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)[ring > 0]
            if mask is not None and float(np.median(vals)) < 196:
                continue  # cincin bukan kertas: guratan gambar/muka, jangan disentuh
            if float(vals.std()) < 14.0:
                sub[msk_d > 0] = np.median(sub[ring > 0], axis=0)
            else:
                small = _fill_median(np.ascontiguousarray(sub), msk_d > 0)
                sub[msk_d > 0] = small[msk_d > 0]
            hit = True
        if not hit:
            break
    im.paste(Image.fromarray(np.ascontiguousarray(fixed[:, :, ::-1])), (x0, y0))
    return m


def _max_rect(mask_bin):
    """Persegi terbesar (axis-aligned) yang seluruhnya berada di dalam mask.

    Untuk balon, persegi inilah area aman teks: apa pun yang ditulis di dalamnya
    dijamin tidak keluar kontur balon (resep reviewer). Algoritma histogram
    per baris dengan stack - O(w*h).
    """
    m = (mask_bin > 0).astype(np.uint8)
    h, w = m.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0, 0)  # area, x0, y0, x1, y1
    for y in range(h):
        heights = np.where(m[y] > 0, heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, sx, y - sh + 1, x, y + 1)
                start = sx
            stack.append((start, cur))
    return best[1], best[2], best[3], best[4]


def _orig_glyph_h(im, box):
    """Tinggi huruf ASLI di kotak ini (persentil-75 komponen glyph, skala 1x).

    Dipakai sebagai target ukuran font: balon dengan huruf asli besar harus
    ditulisi besar juga - dulu _fit membatasi font maksimum 46px sehingga balon
    besar dengan teks asli besar selalu terlihat "dikecilkan".
    """
    import cv2
    from glyphmask import candidates as _gcand
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB"))
    if crop.size == 0:
        return 0
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    comps, _ = _gcand(g)
    hs = sorted(c["h"] for c in comps if c["h"] < 0.5 * max(1, y1 - y0))
    if not hs:
        return 0
    return int(np.percentile(hs, 75))


_ALLOWED = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
               ".,!?;:'\"-–—…()[]&%+=_/")


def _safe_text(t):
    """Buang karakter yang tidak ada di font (penyebab tofu '▯BAY▯' di PDF)."""
    out = "".join(ch for ch in (t or "") if ch in _ALLOWED)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def prepare_region(im, box, mask):
    """Fase HAPUS satu balon. Wajib dijalankan untuk SEMUA unit lebih dulu,
    baru fase gambar. Kalau tidak, penghapus unit B memakan huruf unit A yang
    sudah tergambar (temuan reviewer: "Gamba sa▯u", "Dibu▯ly",
    "keliata▯" - huruf hilang di tengah kata)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im.width, x1), min(im.height, y1)
    if x1 - x0 < 16 or y1 - y0 < 14:
        return None
    try:
        og_h = _orig_glyph_h(im, (x0, y0, x1, y1))
    except Exception:
        og_h = 0
    fill = bubble_fill(im, (x0, y0, x1, y1), mask)
    ink = (16, 16, 16) if sum(fill) / 3 > 110 else (255, 255, 255)
    _g0 = cv2.cvtColor(np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")),
                       cv2.COLOR_RGB2GRAY)
    m_teks = None
    try:
        m_teks = _clear_glyphs(im, (x0, y0, x1, y1), mask)
    except Exception:
        pass
    # Rasio hapus diukur HANYA di area guratan teks lama (dilasi 3 px), bukan
    # seluruh kotak: kalau seluruh kotak, gambar di dalam balon membuat rasio
    # rendah dan semua tulisan batal digambar (build ml44: drawn 4 dari 53).
    if m_teks is not None and int(m_teks.sum()) > 0:
        zona = cv2.dilate(m_teks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        zona = zona[:max(1, y1 - y0), :max(1, x1 - x0)]
        _g1 = cv2.cvtColor(np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")),
                           cv2.COLOR_RGB2GRAY)
        hh2 = min(zona.shape[0], _g0.shape[0])
        ww2 = min(zona.shape[1], _g0.shape[1])
        ib = int((_g0[:hh2, :ww2][zona[:hh2, :ww2]] < 110).sum())
        ia = int((_g1[:hh2, :ww2][zona[:hh2, :ww2]] < 110).sum())
        erased = 1.0 if ib < 20 else max(0.0, 1.0 - ia / float(ib))
    else:
        erased = 0.0
    # Interior balon dibersihkan dari pita abu bekas hapusan SEBELUM teks ditulis
    # (dulu sesudah: tepi anti-alias huruf baru ikut diratakan -> huruf "terpotong").
    if mask is not None:
        try:
            hh, ww = y1 - y0, x1 - x0
            mm = mask[:hh, :ww] > 0
            if int(mm.sum()) > 200:
                arr = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")).copy()
                base = np.median(arr[mm], axis=0)
                g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.int16)
                base_l = int(np.percentile(g[mm], 85))
                if base_l >= 200:
                    sat = (arr.max(axis=2).astype(np.int16)
                           - arr.min(axis=2).astype(np.int16))
                    dlev = np.abs(g - base_l)
                    # Hanya di SEKITAR guratan teks lama, bukan seluruh mask:
                    # kalau mask melebar ke kerah/bahu bergambar, perataan
                    # seluruh mask memutihkan bayangan gambar (hlm 61 "putih
                    # bergerigi"). Tanpa info guratan -> lewati perataan.
                    if m_teks is not None and int(m_teks.sum()) > 0:
                        sekitar = cv2.dilate(m_teks.astype(np.uint8),
                                             np.ones((9, 9), np.uint8)) > 0
                        band = (mm & (dlev >= 8) & (dlev <= 50) & (sat < 20)
                                & sekitar)
                    else:
                        band = np.zeros_like(mm)
                    if int(band.sum()) > 40:
                        arr[band] = base
                        im.paste(Image.fromarray(arr), (x0, y0))
        except Exception:
            pass
    return {"box": (x0, y0, x1, y1), "mask": mask, "og_h": og_h,
            "fill": fill, "ink": ink, "erased": erased}


def paint_region(im, prep, text, pad_frac=0.10, stroke=True):
    """Fase GAMBAR satu balon, memakai data dari prepare_region."""
    text = _safe_text(text)
    if not text.strip():
        return False
    # Aturan reviewer putaran 9: kalau penghapusan ditolak penjaga, JANGAN gambar
    # apa pun. Dulu teks baru menimpa SFX lama yang masih utuh -> dobel.
    # Balon SELALU ditulisi: penghapusan parsial lebih baik daripada balon kosong
    # (build ml44/ml45/ml47 membuktikan ambang ini menghilangkan terjemahan).
    # Aturan "jangan gambar bila hapus ditolak" hanya untuk SFX/baris (paint_line).
    pass
    x0, y0, x1, y1 = prep["box"]
    mask, og_h, ink = prep["mask"], prep["og_h"], prep["ink"]
    d = ImageDraw.Draw(im)
    bw, bh = int((x1 - x0) * (1 - 2 * pad_frac)), int((y1 - y0) * (1 - 2 * pad_frac))
    rect = None
    if mask is not None and int(mask.sum()) >= 64:
        mm0 = mask[:max(1, y1 - y0), :max(1, x1 - x0)].astype(np.uint8)
        rx0, ry0, rx1, ry1 = _max_rect(mm0)
        if rx1 - rx0 >= 12 and ry1 - ry0 >= 12:
            rect = (x0 + rx0, y0 + ry0, x0 + rx1, y0 + ry1)
            bw = max(12, int((rx1 - rx0) * (1 - 2 * pad_frac)))
            bh = max(12, int((ry1 - ry0) * (1 - 2 * pad_frac)))
    bw, bh = max(12, bw), max(12, bh)
    if og_h >= 12:
        hi = int(min(140, max(14, og_h * 1.25)))
    else:
        hi = int(min(120, max(14, min(bw / 3.2, bh / 1.7))))
        bh = max(bh, min(int((y1 - y0) * 0.92), int(bh * 1.3)))
    # Judul halaman peringatan: 'PERINGATAN' digambar seukuran teks isi (og_h
    # ~32) sehingga terlihat kekecilan sebagai judul (catatan reviewer ml62).
    if text.strip().upper() in ("PERINGATAN", "PERINGATAN KONTEN"):
        hi = max(hi, 78)
        bh = max(bh, 84)
    font, rows, lh = _fit(d, text, bw, bh, hi=max(14, hi))
    total = len(rows) * lh
    cx, cy = x0 + (x1 - x0) / 2, None
    if rect is not None:
        cx = (rect[0] + rect[2]) / 2.0
        cy = (rect[1] + rect[3]) / 2.0 - total / 2
    elif mask is not None and int(mask.sum()) >= 64:
        ys, xs = np.where(mask > 0)
        cx = x0 + float(xs.mean())
        cy = y0 + float(ys.mean()) - total / 2
    if cy is None:
        cy = y0 + ((y1 - y0) - total) / 2
    # Batas penempatan = persegi aman di dalam kontur balon, bukan bbox. Dulu
    # clamp memakai bbox sehingga baris terakhir bisa menempel di rim balon
    # (temuan reviewer hlm 44: teks bawah menumpuk pada tepi atas balon).
    bx0, by0, bx1, by1 = (rect if rect is not None else (x0, y0, x1, y1))
    m_ = max(3, int(0.02 * min(bx1 - bx0, by1 - by0)))
    cy = max(float(by0) + m_, min(cy, float(by1) - total - m_))
    cx = max(float(bx0) + m_ + 2, min(cx, float(bx1) - m_ - 2))
    sw = max(1, int(font.size / 12)) if stroke else 0
    halo = (255, 255, 255) if ink[0] == 16 else (0, 0, 0)
    for r in rows:
        rw = d.textlength(r, font=font)
        d.text((cx - rw / 2, cy), r, font=font, fill=ink,
               stroke_width=sw, stroke_fill=halo)
        cy += lh
    return True


def draw_region(im, box, mask, text, pad_frac=0.10, stroke=True):
    """API lama (hapus + gambar sekaligus). Render pipeline memakai dua fase."""
    if not _safe_text(text).strip():
        return False
    prep = prepare_region(im, box, mask)
    if prep is None:
        return False
    return paint_region(im, prep, text, pad_frac, stroke)


def erase_box(im, box, pad=3):
    """Bersihkan teks asli di kotak ini tanpa menulis apa pun (masker huruf presisi)."""
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(im.width, int(box[2]) + pad), min(im.height, int(box[3]) + pad)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False
    _clear_glyphs(im, (x0, y0, x1, y1), None, radius=5)
    return True



def prepare_plate(im, box, pad=2):
    """Hapus SFX dengan MENIMPA kotaknya memakai warna latar lokal (opsi 2).

    Hanya dipakai untuk SFX yang penghapus presisinya menolak. Syarat ketat:
    cincin di sekitar kotak harus rata (std < 25) dan luas kotak <= 3% halaman -
    jadi blok warna yang muncul menyatu dengan latar, bukan tambalan di gambar.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    if (x1 - x0) * (y1 - y0) > 0.03 * im.width * im.height:
        return None
    arr = np.asarray(im.convert("RGB"))
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    Y0, Y1 = max(0, y0 - 10), min(im.height, y1 + 10)
    X0, X1 = max(0, x0 - 10), min(im.width, x1 + 10)
    sub = g[Y0:Y1, X0:X1]
    ring = np.ones(sub.shape, bool)
    ring[(y0 - Y0):(y0 - Y0) + (y1 - y0), (x0 - X0):(x0 - X0) + (x1 - x0)] = False
    if ring.sum() < 40:
        return None
    if float(sub[ring].std()) > 25:
        return None
    base = tuple(int(v) for v in np.median(arr[Y0:Y1, X0:X1][ring], axis=0))
    im.paste(Image.new("RGB", (x1 - x0, y1 - y0), base), (x0, y0))
    ink = (16, 16, 16) if sum(base) / 3 > 110 else (255, 255, 255)
    return {"box": (x0, y0, x1, y1), "ink": ink, "erased": 1.0, "plate": True}

def prepare_line(im, box):
    """Fase HAPUS untuk teks di luar balon (narasi/SFX)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
    x1, y1 = min(im.width, x1 + 2), min(im.height, y1 + 2)
    if x1 - x0 < 12 or y1 - y0 < 10:
        return None
    _g0 = cv2.cvtColor(np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")),
                       cv2.COLOR_RGB2GRAY)
    m_teks = None
    try:
        m_teks = _clear_glyphs(im, (x0, y0, x1, y1), None, radius=5)
    except Exception:
        pass
    if m_teks is not None and int(m_teks.sum()) > 0:
        zona = cv2.dilate(m_teks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        _g1 = cv2.cvtColor(np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")),
                           cv2.COLOR_RGB2GRAY)
        hh2 = min(zona.shape[0], _g0.shape[0])
        ww2 = min(zona.shape[1], _g0.shape[1])
        # POLARITAS per kotak. Versi lama selalu menganggap tinta GELAP, sehingga
        # teks putih di atas hitam (kredit hlm 62) dihitung "tidak terhapus":
        # erased=0.0 -> paint_line menolak menggambar -> tulisan kredit HILANG
        # tanpa pengganti. Terukur: 631 px berubah, 0 px teks Indonesia.
        _gelap_latar = float(np.median(_g0)) < 120
        if _gelap_latar:
            ib = int((_g0[:hh2, :ww2][zona[:hh2, :ww2]] > 145).sum())
            ia = int((_g1[:hh2, :ww2][zona[:hh2, :ww2]] > 145).sum())
        else:
            ib = int((_g0[:hh2, :ww2][zona[:hh2, :ww2]] < 110).sum())
            ia = int((_g1[:hh2, :ww2][zona[:hh2, :ww2]] < 110).sum())
        erased = 1.0 if ib < 20 else max(0.0, 1.0 - ia / float(ib))
        # PENGAMAN SELURUH KOTAK: kalau mask glyph tidak menangkap huruf besar
        # bergaya (judul hlm 1 'TRIGGER WARNING'), ib<20 membuat erased=1.0
        # padahal tintanya masih 61% -> potongan "R GG R AR G" tertinggal dan
        # teks baru digambar di atasnya. Ukur juga di SELURUH kotak.
        if _gelap_latar:
            jb = int((_g0 > 145).sum())
            ja = int((_g1 > 145).sum())
        else:
            jb = int((_g0 < 110).sum())
            ja = int((_g1 < 110).sum())
        utuh = 1.0 if jb < 20 else max(0.0, 1.0 - ja / float(jb))
        erased = min(erased, utuh)
    else:
        erased = 0.0
    crop = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB")).reshape(-1, 3)
    base = tuple(int(v) for v in np.median(crop, axis=0)) if len(crop) else (255, 255, 255)
    # Fallback AMAN: kalau penghapus presisi tidak menemukan guratan (teks terang
    # di halaman gelap, atau teks kredit sangat kecil) DAN latar kotak benar-benar
    # RATA, timpa kotak dengan warna latar. Tidak ada gambar yang hilang karena
    # latarnya memang rata (std < 12).
    _iqr = float(np.percentile(_g0, 85) - np.percentile(_g0, 15))
    if erased < 0.3 and _iqr < 45.0:
        im.paste(Image.new("RGB", (x1 - x0, y1 - y0), base), (x0, y0))
        erased = 1.0
    ink = (16, 16, 16) if sum(base) / 3 > 110 else (255, 255, 255)
    return {"box": (x0, y0, x1, y1), "ink": ink, "erased": erased}


def paint_line(im, prep, text):
    """Fase GAMBAR untuk teks di luar balon. Tidak menggambar bila penghapusan
    tinta asli ditolak penjaga (reviewer putaran 9: teks dobel di hlm 12/55)."""
    text = _safe_text(text)
    if not text.strip():
        return False
    if prep.get("erased", 1.0) < 0.7:
        return False
    x0, y0, x1, y1 = prep["box"]
    ink = prep["ink"]
    d = ImageDraw.Draw(im)
    halo = (255, 255, 255) if ink[0] == 16 else (0, 0, 0)
    font, rows, lh = _fit(d, text, max(10, x1 - x0 - 4), max(10, y1 - y0 - 4))
    cy = y0 + ((y1 - y0) - len(rows) * lh) / 2
    sw = max(1, int(font.size / 12))
    for r in rows:
        rw = d.textlength(r, font=font)
        d.text((x0 + (x1 - x0 - rw) / 2, cy), r, font=font, fill=ink,
               stroke_width=sw, stroke_fill=halo)
        cy += lh
    return True


def draw_line(im, box, text, bg=None):
    """API lama: hapus + gambar sekaligus. bg diabaikan (dulu kotak opaque yang
    menutupi muka)."""
    if not _safe_text(text).strip():
        return False
    prep = prepare_line(im, box)
    if prep is None:
        return False
    return paint_line(im, prep, text)
