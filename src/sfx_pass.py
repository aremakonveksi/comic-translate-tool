"""Jalur SFX terpisah dari kalimat.

Kenapa perlu jalur sendiri: SFX komik digambar besar & bergaya, sehingga OCR
per-balon/baris rutin TIDAK membacanya. Akibatnya teks Inggris seperti TREMBLE,
SNICKER, CLENCH tetap menempel di halaman (temuan reviewer putaran 5-7).

Cara kerja:
1. OCR SELURUH halaman dengan mode sparse (psm 11) di 2x - mode ini membaca teks
   besar/berpencar yang gagal dibaca OCR terstruktur.
2. Ambil kata yang cocok kamus SFX (config/glossary.json: sfx_map) ATAU pola
   onomatopoeia (HAHAHA, KEKEKE, ...).
3. Buang wilayah yang sudah ditangani jalur kalimat (kotak unit terpakai).
4. Hapus huruf asli dengan penghapus yang sama (penjaga cincin kertas + syarat
   mirip huruf) lalu gambar bentuk Indonesia.
"""
import difflib
import json
import os
import re
import subprocess
import tempfile

import cv2
import numpy as np

TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
_GLOSS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "config", "glossary.json")

def _fuzzy(word, m, min_score):
    best, score = None, 0.0
    k0 = word.lower()
    for k, v in m.items():
        if abs(len(k) - len(k0)) > 2:
            continue
        r = difflib.SequenceMatcher(None, k0, k).ratio()
        if r > score:
            best, score = v, r
    return best if score >= min_score else None


def _baca_beberapa(img_bgr, box, tmp, m):
    """Baca satu kotak dengan beberapa bingkai; kembalikan (teks, dst).

    Terukur hlm 11: kotak hasil pengelompokan (533,539,705,612) dibaca 'TORR'
    sehingga DITOLAK, padahal kotak yang digeser 1 px (532,538,706,613) dibaca
    'TURN' yang ada di kamus. Bingkai berlebih 0/4/8/12 px dicoba lalu dipilih
    bacaan yang cocok kamus. Ini yang membuat SFX bergaya tidak lolos hanya
    karena satu piksel tepi.
    """
    import selffix
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = img_bgr.shape[:2]
    # Geser tepi 1 px juga dicoba: terukur 'TORR' (pad 0-4) vs 'TURN' (geser
    # -1 px). Bingkai yang sama sekali tidak bergeser tidak cukup.
    for pad in (0, 1, 2, 3, 4, 6, 8, 12):
        for dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            bx = (max(0, x0 - pad + dx[0]), max(0, y0 - pad + dx[1]),
                  min(w, x1 + pad + dx[0]), min(h, y1 + pad + dx[1]))
            try:
                txt = selffix.read_hard(img_bgr, bx, tmp) or ""
            except Exception:
                continue
            teks = " ".join(txt.split())
            for wd in re.findall(r"[A-Za-z]{3,}", txt):
                key = wd.lower()
                if key in m:
                    return teks, m[key]
                if len(key) >= 4:
                    cand = _fuzzy(key, m, 0.70)
                    if cand:
                        return teks, cand
    return None, None


_MANUAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "config", "sfx_manual.json")


def scan_manual(img_bgr, page_idx, dboxes=None):
    """Kotak SFX yang ditetapkan manual per halaman (untuk SFX yang OCR blank).

    Config: config/sfx_manual.json
    [{"page": 41, "box": [x0,y0,x1,y1], "src": "...", "dst": "WAHAHA"}, ...]

    Halaman 0-based sama seperti JSON (page 41 = hlm 42 / composed p0041).
    """
    try:
        daftar = json.load(open(_MANUAL, encoding="utf-8"))
    except Exception:
        return []
    out = []
    for it in daftar:
        if int(it.get("page", -1)) != page_idx:
            continue
        box = tuple(int(v) for v in it["box"])
        if dboxes:
            tabrak = False
            for b in dboxes:
                if not (box[2] < b[0] - 8 or box[0] > b[2] + 8
                        or box[3] < b[1] - 8 or box[1] > b[3] + 8):
                    tabrak = True
                    break
            if tabrak:
                continue
        out.append({"box": box, "src": it.get("src", ""), "dst": it["dst"],
                    "conf": -4})
    return out


def scan_teks_besar(img_bgr, dboxes=None, tmp=None):
    """Kandidat SFX dari GEOMETRI + SATU bacaan OCR per kandidat.

    Bedanya dengan scan_geom: tidak mencoba puluhan bingkai per kotak. Terukur
    scan_geom versi multi-bingkai butuh 385 detik untuk SATU halaman (62
    halaman = 6 jam), padahal masalahnya cuma pencocokan kata. Di sini bingkai
    yang dipakai adalah milik kandidat itu sendiri, dan pencocokan memakai
    kemiripan >=0,70 untuk kata >=4 huruf. Kandidat yang tidak cocok kamus
    TIDAK dikembalikan, jadi gambar tidak pernah dihapus tanpa bukti kata.
    """
    import selffix
    m = _map()
    h, w = img_bgr.shape[:2]
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 21)
    tmp = tmp or os.path.join(tempfile.gettempdir(), "sfx_besar.png")
    out = []
    luas = []
    for pol, mask in (("gelap", (g < 115) & (bg > 35)),
                      ("terang", (g > 195) & (bg < 155))):
        mm = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        if dboxes:
            for b in dboxes:
                x0, y0, x1, y1 = [int(v) for v in b]
                mm[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
        cs = []
        for k in range(1, n):
            x, y, cw, ch, a = [int(v) for v in st[k]]
            if a < 150 or ch < 22 or ch > 190 or cw < 4 or cw > 5 * ch:
                continue
            cs.append((x, y, cw, ch))
        cs.sort(key=lambda c: (c[1] + c[3] / 2.0, c[0]))
        gs = []
        for c in cs:
            cy = c[1] + c[3] / 2.0
            for gr in gs:
                if (abs(cy - gr["cy"]) <= 0.40 * max(c[3], gr["h"])
                        and 0.55 <= c[3] / float(gr["h"]) <= 1.9
                        and c[0] - gr["box"][2] <= 1.2 * max(c[3], gr["h"])):
                    gr["box"] = (min(gr["box"][0], c[0]), min(gr["box"][1], c[1]),
                                 max(gr["box"][2], c[0] + c[2]),
                                 max(gr["box"][3], c[1] + c[3]))
                    gr["n"] += 1
                    gr["cy"] = (gr["cy"] + cy) / 2.0
                    break
            else:
                gs.append({"box": (c[0], c[1], c[0] + c[2], c[1] + c[3]),
                           "n": 1, "cy": cy, "h": c[3]})
        for gr in gs:
            x0, y0, x1, y1 = gr["box"]
            if gr["n"] < 2 or (x1 - x0) < 34 or (y1 - y0) < 20:
                continue
            # SFX kata biasanya LEBAR (rasio w/h >= 1,6). Kotak mendekati
            # persegi adalah bagian gambar, bukan SFX. Terukur hlm 30:
            # kotak 163x122 di dekat mata menangkap 'GEMETAR' dan terbaca
            # 'OR Ne' oleh reviewer.
            if (x1 - x0) / float(max(1, y1 - y0)) < 1.6:
                continue
            luas.append(((x1 - x0) * (y1 - y0), (x0, y0, x1, y1)))
    # Batasi jumlah OCR per halaman: kandidat terbesar dulu. Terukur hlm 35
    # punya 14 kandidat dan OCR semuanya butuh 219 detik; SFX sungguhan selalu
    # termasuk yang terbesar, jadi 12 teratas cukup.
    luas.sort(reverse=True)
    for _, (x0, y0, x1, y1) in luas[:12]:
        try:
            txt = selffix.read_hard(img_bgr, (x0, y0, x1, y1), tmp) or ""
        except Exception:
            continue
        words = re.findall(r"[A-Za-z]{3,}", txt)
        dst = None
        for wd in words:
            key = wd.lower()
            if key in m:
                dst = m[key]
                break
            # Kemiripan HANYA untuk bacaan pendek (maks 2 kata). Terukur
            # hlm 23: sampah panjang 'nein art Lams acne err g' sempat
            # dipetakan ke 'BRAM' (rasio 0,70) dan itu akan menghapus
            # gambar tanpa dasar. SFX asli selalu satu-dua kata.
            if len(key) >= 4 and len(words) <= 2:
                cand = _fuzzy(key, m, 0.75)
                if cand:
                    dst = cand
                    break
        if not dst and words:
            # Tawa: gabungkan SEMUA kata di kelompok, bukan hanya yang terpanjang.
            # Terukur hlm 42 ('HAHAHA' tiga kali): OCR hanya membaca potongan
            # 'AHA', 'AHA', 'A' sehingga kata terpanjang = 'AHA' (3 huruf) dan
            # aturan lama menolaknya. Syarat sekarang: >=6 huruf dan minimal
            # 80% di antaranya dari himpunan A/H/K/E/I/W (toleransi untuk satu
            # huruf salah baca seperti 'AHBHA').
            up = "".join(w.upper() for w in words)
            if len(up) >= 6:
                rasio = sum(1 for c in up if c in "AHKEIW") / float(len(up))
                if rasio >= 0.80:
                    dst = "WAHAHA" if "H" in up else ("KEKEKE" if "K" in up else None)
        if dst:
            out.append({"box": (x0, y0, x1, y1),
                        "src": " ".join(words)[:24], "dst": dst, "conf": -3})
    return out


def scan_geom(img_bgr, dboxes=None, tmp=None, min_h=24, max_h=130):
    """Kandidat SFX dari GEOMETRI (bukan OCR penuh halaman).

    Dipakai untuk SFX yang dibaca Tesseract sebagai sampah: kumpulkan guratan
    besar gelap di luar kotak yang sudah ditulis, kelompokkan per baris, lalu
    BACA potongannya dengan OCR agresif. Hanya wilayah yang hasil bacanya cocok
    kamus (>=0.55) yang dikembalikan - jadi gambar tidak pernah dihapus tanpa
    bukti bahwa itu memang SFX.
    """
    import selffix
    m = _map()
    h, w = img_bgr.shape[:2]
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Dua polaritas: tinta gelap di latar terang, DAN tinta terang di latar
    # gelap (SFX di batang hitam seperti "COUGH" pada hlm 24).
    bg = cv2.medianBlur(g, 21)
    m_dark = (g < 110)
    m_light = (g > 205) & (bg < 120)
    comps = []
    for pol, m_ink in (("dark", m_dark), ("light", m_light)):
        ink = (m_ink.astype(np.uint8) * 255)
        if dboxes:
            for b in dboxes:
                x0, y0, x1, y1 = [int(v) for v in b]
                cv2.rectangle(ink, (max(0, x0 - 8), max(0, y0 - 8)),
                              (min(w - 1, x1 + 8), min(h - 1, y1 + 8)), 0, -1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
        for k in range(1, n):
            x, y, cw, ch, a = [int(v) for v in st[k]]
            if a < 90 or ch < min_h or ch > max_h or cw < 4 or cw > 6 * ch:
                continue
            comps.append((x, y, cw, ch, pol))
    if len(comps) < 2:
        return []
    # kelompokkan per baris (tengah y berdekatan, tinggi mirip)
    comps.sort(key=lambda c: (c[1] + c[3] / 2.0, c[0]))
    groups = []
    for c in comps:
        cy = c[1] + c[3] / 2.0
        placed = False
        for gr in groups:
            gy = gr["cy"]
            if abs(cy - gy) <= 0.45 * max(c[3], gr["h"]) and                     0.5 <= c[3] / float(gr["h"]) <= 2.0 and gr.get("pol") == c[4]:
                gr["box"] = (min(gr["box"][0], c[0]), min(gr["box"][1], c[1]),
                             max(gr["box"][2], c[0] + c[2]), max(gr["box"][3], c[1] + c[3]))
                gr["n"] += 1
                gr["cy"] = (gr["cy"] + cy) / 2.0
                placed = True
                break
        if not placed:
            groups.append({"box": (c[0], c[1], c[0] + c[2], c[1] + c[3]),
                           "n": 1, "cy": cy, "h": c[3], "pol": c[4]})
    tmp = tmp or os.path.join(tempfile.gettempdir(), "sfx_geom.png")
    out = []
    for gr in groups:
        if gr["n"] < 2:
            continue
        bx = gr["box"]
        if (bx[2] - bx[0]) < 30 or (bx[3] - bx[1]) < min_h:
            continue
        # Beberapa bingkai dicoba: satu piksel tepi bisa mengubah 'TORR' jadi
        # 'TURN' dan menentukan apakah SFX dikenali (lihat _baca_beberapa).
        teks, dst = _baca_beberapa(img_bgr, bx, tmp, m)
        words = re.findall(r"[A-Za-z]{3,}", teks or "")
        if not dst and words:
            up = max(words, key=len).upper()
            # onomatopoeia jelas: >=6 huruf dan berpola ulang (HAHAHA, KEKEKE)
            if len(set(up)) <= 3 and len(up) >= 6:
                dst = "WAHAHA" if "H" in up else ("KEKEKE" if "K" in up else None)
        if dst:
            out.append({"box": bx, "src": " ".join(words)[:24], "dst": dst,
                        "conf": -1})
    return out


def scan_dark_bg(img_bgr, dboxes=None, tmp=None):
    """SFX berisi TERANG di atas latar GELAP (batang hitam) - izin reviewer.

    Syarat (ketat, sengaja): komponen terang dengan CINCIN sekitarnya gelap
    (median <100) - bukan memakai medianBlur yang ikut menghitung area luar
    batang tipis; dikelompokkan sebaris; area dibatasi; teks pengganti digambar
    pada skala kotak aslinya.
    """
    import selffix
    m = _map()
    h, w = img_bgr.shape[:2]
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bright = ((g > 200).astype(np.uint8) * 255)
    if dboxes:
        for b in dboxes:
            x0, y0, x1, y1 = [int(v) for v in b]
            cv2.rectangle(bright, (max(0, x0 - 6), max(0, y0 - 6)),
                          (min(w - 1, x1 + 6), min(h - 1, y1 + 6)), 0, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    comps = []
    for k in range(1, n):
        x, y, cw, ch, a = [int(v) for v in st[k]]
        if a < 80 or ch < 18 or ch > 160 or cw < 3 or cw > 6 * ch:
            continue
        msk = (lab[y:y + ch, x:x + cw] == k).astype(np.uint8) * 255
        Y0, X0 = max(0, y - 8), max(0, x - 8)
        Y1, X1 = min(h, y + ch + 8), min(w, x + cw + 8)
        sub = g[Y0:Y1, X0:X1]
        mfull = np.zeros_like(sub)
        mfull[(y - Y0):(y - Y0) + ch, (x - X0):(x - X0) + cw] = msk
        ring = cv2.dilate(mfull, np.ones((9, 9), np.uint8))
        ring[mfull > 0] = 0
        if int((ring > 0).sum()) < 40:
            continue
        if float(np.median(sub[ring > 0])) > 100:
            continue          # bukan latar gelap
        comps.append((x, y, cw, ch))
    if not comps:
        return []
    groups = []
    for x, y, cw, ch in sorted(comps, key=lambda c: c[0]):
        cy = y + ch / 2.0
        for gr in groups:
            if (abs(cy - gr["cy"]) <= 0.4 * max(ch, gr["h"])
                    and 0.6 <= ch / float(gr["h"]) <= 1.7
                    and x - gr["box"][2] <= 1.6 * max(ch, gr["h"])):
                gr["box"] = (gr["box"][0], min(gr["box"][1], y),
                             x + cw, max(gr["box"][3], y + ch))
                gr["n"] += 1
                gr["cy"] = (gr["cy"] + cy) / 2.0
                break
        else:
            groups.append({"box": (x, y, x + cw, y + ch), "n": 1,
                           "cy": cy, "h": ch})
    tmp = tmp or os.path.join(tempfile.gettempdir(), "sfx_dark.png")
    out = []
    for gr in groups:
        x0, y0, x1, y1 = gr["box"]
        if (x1 - x0) < 24 or (y1 - y0) < 18:
            continue
        if (x1 - x0) * (y1 - y0) > 0.05 * w * h or (x1 - x0) > 0.65 * w:
            continue
        if gr["n"] < 2 and (x1 - x0) < 1.6 * (y1 - y0):
            continue          # satu komponen sempit = bukan kata
        txt = selffix.read_hard(img_bgr, gr["box"], tmp)
        words = re.findall(r"[A-Za-z]{3,}", txt or "")
        dst = None
        for wd in words:
            if wd.lower() in m:
                dst = m[wd.lower()]
                break
            if len(wd) >= 6:
                cand = _fuzzy(wd, m, 0.75)
                if cand:
                    dst = cand
                    break
        if not dst and words:
            up = max(words, key=len).upper()
            # Tawa = repetisi KETAT: SEMUA kata harus monoton satu-dua huruf
            # (AAAH, HAHAHA, PUHAHAHA). 'Naa'/'ats'/'Sic' (3 huruf, 3 huruf
            # berbeda) tidak termasuk - dulu lolos karena aturan lama memakai
            # kata TERPANJANG saja dan ambang set<=3, lalu seluruh kotak teks
            # narasi ikut terhapus dan diganti 'AAA' (temuan reviewer ml51).
            if len(set(up)) <= 2 and len(up) >= 4 and all(
                    len(set(w.upper())) <= 2 for w in words):
                dst = "WAHAHA" if set(up) & set("H") else (
                    "KEKEKE" if "K" in up else "AAA")
        if dst:
            out.append({"box": gr["box"], "src": " ".join(words)[:24],
                        "dst": dst, "conf": -2})
    return out

ONO = re.compile(r"^(?:HA|HE|HI|HO|HU|KE|KA|BW?A|CI|NYE|GWA)+[HK]*(?:HA|HE|HI|KE)*$")


def _map():
    try:
        d = json.load(open(_GLOSS, encoding="utf-8"))
        return d.get("sfx_map", {})
    except Exception:
        return {}


def scan(img_bgr, dboxes=None, tmp=None):
    """Kembalikan daftar kandidat SFX: {"box":(x0,y0,x1,y1),"src":kata,"dst":Indonesia}.

    Hanya kata yang ADA di kamus yang dikembalikan: SFX tak dikenal dibiarkan
    (lebih baik tetap bahasa asli daripada salah hapus gambar).
    """
    m = _map()
    h, w = img_bgr.shape[:2]
    tmp = tmp or os.path.join(tempfile.gettempdir(), "sfx_scan.png")
    big = cv2.resize(img_bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(tmp, big)
    try:
        r = subprocess.run([TESS, tmp, "stdout", "-l", "eng", "--psm", "11", "tsv"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=90)
    except subprocess.TimeoutExpired:
        return []
    out = []
    for ln in (r.stdout or "").splitlines()[1:]:
        c = ln.split("\t")
        if len(c) < 12 or not c[11].strip():
            continue
        try:
            conf = float(c[10])
        except ValueError:
            continue
        raw = c[11]
        word = re.sub(r"[^A-Za-z]", "", raw)
        x, y, bw, bh = [int(v) for v in c[6:10]]
        tinggi = bh // 2
        # SFX besar sering dibaca dengan keyakinan 0 ("TREMBLE" -> "TIGUBLE"),
        # jadi token keyakinan rendah tetap dipertimbangkan bila besar & panjang.
        if len(word) < 3 or (conf < 40 and not (len(word) >= 5 and tinggi >= 20)):
            continue
        key = word.lower()
        dst = m.get(key)
        # KATA INGGRIS UMUM tidak boleh dicocokkan MIRIP ke kamus SFX: terukur
        # 'AT LEAST THREE TIMES A WEEK.' (hlm 35) -> 'LEAST' 0,667 jadi
        # 'PLASTIK' dan 'THREE' 0,667 jadi 'GEMETAR', artinya dialog asli
        # dihapus dan diganti bunyi. Kecocokan MIRIP hanya untuk kata yang
        # memang bukan kata umum; kecocokan EKSAK tetap boleh (TURN, REACH).
        import smart as _smart
        umum = _smart.en_level(word) >= 2
        if dst is None and len(word) >= 5 and not umum:
            # Teks bergaya dibaca tidak sempurna ("TREMBLE" -> "TEGUBLE"), jadi
            # cocokkan mirip: rasio huruf >=0.6 dan beda panjang <=2.
            best, score = None, 0.0
            for k, v in m.items():
                if abs(len(k) - len(word)) > 2:
                    continue
                r2 = difflib.SequenceMatcher(None, key, k).ratio()
                if r2 > score:
                    best, score = v, r2
            if score >= (0.45 if conf < 40 else 0.6):
                dst = best
        if dst is None and ONO.match(word.upper()) and len(word) >= 6:
            dst = word.upper()
        if not dst:
            continue
        box = (x // 2, y // 2, (x + bw) // 2, (y + bh) // 2)
        # lewati wilayah yang sudah ditulis jalur kalimat
        if dboxes:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if any(b[0] - 6 <= cx <= b[2] + 6 and b[1] - 6 <= cy <= b[3] + 6
                   for b in dboxes):
                continue
        # SFX asli biasanya besar; kata kecil bergaya normal bukan SFX
        if (box[3] - box[1]) < 14:
            continue
        out.append({"box": box, "src": word, "dst": dst, "conf": conf})
    return out
