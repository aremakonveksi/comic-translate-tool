"""OCR: satu balon = satu unit teks (bukan per baris)."""
import os
import re
import subprocess

import cv2
import numpy as np

try:
    import smart
except Exception:          # smart bisa jadi belum ada saat bootstrap modul
    smart = None

TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
SCALE = 2
MIN_CONF = 55


def _run(png, psm, tmp):
    cv2.imwrite(tmp, png)
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    try:
        r = subprocess.run([TESS, tmp, "stdout", "--psm", str(psm), "-l", "eng", "tsv"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=90)
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout


def _words(tsv, scale=SCALE):
    out = []
    for row in tsv.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        txt = f[11].strip()
        if not txt:
            continue
        try:
            conf = float(f[10])
        except ValueError:
            continue
        # Teks besar & terang di balon gelap dibaca dengan konfidensi rendah
        # ("WON*" = 34-46) padahal bacaannya benar. Terima bila tinggi kata
        # >= 26 px sumber DAN bertetangga dengan kata berkonfidensi tinggi.
        if conf < MIN_CONF:
            # kolom tsv = [left, top, width, height], jadi tinggi = f[9]
            tinggi = int(f[9]) / scale
            if not (tinggi >= 26.0 and f[3] == "1"):
                continue
        out.append({"text": txt, "conf": conf, "line": (f[2], f[3], f[4]),
                    "x0": int(f[6]) / scale, "y0": int(f[7]) / scale,
                    "x1": (int(f[6]) + int(f[8])) / scale,
                    "y1": (int(f[7]) + int(f[9])) / scale})
    return out


_DIG2 = {"0": "O", "1": "I", "3": "E", "4": "A", "5": "S", "7": "T", "8": "B"}


def _fix_digits(t):
    """Digit di tengah kata = salah baca OCR (contoh nyata: "AP4 LO" -> "APA LO")."""
    def rep(m):
        return m.group(1) + _DIG2.get(m.group(2), m.group(2))
    # digit diapit huruf ("AP4 LO" -> "APA LO") atau di akhir kata ("AP4" -> "APA")
    t = re.sub(r"([A-Za-z])([0-9])(?=[A-Za-z])", rep, t)
    return re.sub(r"([A-Za-z])([0-9])(?=[\s.,!?]|$)", rep, t)


def clean(text):
    """Buang artefak OCR yang bukan bahasa: '|', '¦', garis bawah/garis miring lepas.

    Backslash yang menempel di antara huruf adalah goresan gambar yang terbaca
    sebagai karakter (kasus nyata: "DRA\\W/ ANOTHER" = "DRAW ANOTHER") - disambung
    kembali, bukan dipisah spasi, supaya kata tidak patah.
    """
    t = re.sub(r"(?<=[A-Za-z])\\{1,2}(?=[A-Za-z])", "", text)
    t = re.sub(r"[\|\u00a6_]{1,}", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" -—–/|\\")
    # Ekor sampah setelah elipsis: "... sas", "... II", "... ale" adalah pecahan
    # huruf gambar, bukan kata. Dulu diterjemahkan jadi kata nyasar ("SIAL",
    # "Aku") di dalam balon (temuan reviewer hlm 44/34). Kata pendek yang SAH -
    # termasuk kata Inggris umum seperti "the", "you", "and" - tidak boleh dipotong.
    _kata_sah = {
        # Indonesia
        "ya", "eh", "ah", "oh", "ku", "mu", "lu", "kau", "aku", "dia", "ini",
        "itu", "apa", "kan", "lah", "kah", "woi", "hei", "kok", "sih", "deh",
        "nih", "tuh", "dong", "gue", "lo", "kamu", "tak", "pun", "pun",
        # Inggris 1-3 huruf yang lazim
        "the", "and", "you", "for", "but", "not", "was", "are", "has", "had",
        "his", "her", "all", "one", "two", "six", "ten", "out", "get", "got",
        "can", "now", "how", "why", "who", "yes", "yet", "too", "sir", "boy",
        "man", "dad", "mom", "hey", "hi", "oh", "ah", "ok", "okay", "let",
        "did", "does", "our", "your", "my", "me", "we", "he", "she", "it",
        "is", "be", "do", "go", "no", "so", "up", "on", "in", "at", "an",
        "as", "or", "if", "by", "to", "of", "off", "own", "way", "day", "say",
        "see", "try", "use", "new", "old", "big", "bad", "sad", "mad", "ill",
        "him", "us", "them", "this", "that", "with", "what", "when", "will",
    }

    def _buang_ekor(m):
        tok = m.group(0).split()[-1]
        if tok.lower() in _kata_sah:
            return m.group(0)
        return re.sub(r"\s*[A-Za-z]{1,3}\s*$", "", m.group(0))

    t = re.sub(r"(?:\.\.\.|…)\s*[A-Za-z]{1,4}\s*$", _buang_ekor, t)
    return _fix_digits(t)


def _assemble(ws):
    """Susun kata mengikuti struktur baris Tesseract (bukan sekadar koordinat y)."""
    if not ws:
        return ""
    groups = {}
    for w in ws:
        groups.setdefault(w["line"], []).append(w)
    order = sorted(groups.items(), key=lambda kv: float(np.mean([d["y0"] for d in kv[1]])))
    lines = []
    for _, items in order:
        items.sort(key=lambda d: d["x0"])
        t = " ".join(d["text"] for d in items).strip()
        if t:
            lines.append(t)
    return clean(" ".join(lines))


def ocr_box(img_bgr, box, pad=4, tmp=None, mask=None):
    """OCR satu balon: crop -> upscale -> psm 6 (blok teks utuh).

    Kalau `mask` diberi (lobus hasil pecahan balon kembar), piksel di luar
    lobus ditimpa warna rata-rata lobus supaya teks balon tetangga tidak ikut
    terbaca — kotak bbox dua lobus memang saling tumpang-tindih.
    """
    h, w = img_bgr.shape[:2]
    bx0, by0, bx1, by1 = [int(v) for v in box]
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(w, bx1 + pad), min(h, by1 + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return ""
    crop = img_bgr[y0:y1, x0:x1]
    if mask is not None and int(mask.sum()) >= 64:
        m = np.zeros(crop.shape[:2], np.uint8)
        ox, oy = bx0 - x0, by0 - y0
        mh = min(mask.shape[0], crop.shape[0] - oy)
        mw = min(mask.shape[1], crop.shape[1] - ox)
        if mh > 0 and mw > 0:
            m[oy:oy + mh, ox:ox + mw] = mask[:mh, :mw]
        if int(m.sum()) >= 64:
            fill = np.median(crop[m > 0], axis=0)
            crop = crop.copy()
            crop[m == 0] = fill
    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    t = ""
    for psm in (6, 4, 11):
        t = _assemble(_words(_run(gray, psm, tmp)))
        if t:
            break
    # ESCALASI SKALA: balon dengan angka besar + kata kecil ("1,075,300 WON*")
    # sering gagal di SCALE 2. Ulangi di skala lebih besar sebelum menyerah.
    # Terukur di hlm 35: "WON*" hilang di 2x, terbaca utuh di 3x dan 4x.
    # JUGA saat hasilnya RUSAK: banyak huruf terasing di dalam kata (URL
    # 'O-// WW W.UNLOID LLAL LINE' di hlm 1) = bacaan tidak layak dipakai.
    if not t or _bacaan_rusak(t):
        for fx in (4, 6):
            big2 = cv2.resize(crop, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
            g2 = cv2.cvtColor(big2, cv2.COLOR_BGR2GRAY)
            g2 = cv2.copyMakeBorder(g2, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
            for psm in (6, 4):
                t2 = _assemble(_words(_run(g2, psm, tmp)))
                if t2 and not _bacaan_rusak(t2):
                    t = t2
                    break
            if t and not _bacaan_rusak(t):
                break
    # JARING PENGAMAN MASK: mask lobe yang menutup tepi balon memotong huruf
    # terakhir sebuah kata (hlm 45: "MS. KIM." terbaca "MS. IM." karena mask
    # menelan K). Baca ulang KOTAK MENTAH tanpa mask; adopsi hasilnya kalau
    # memuat SEMUA kata hasil bacaan ber-mask plus huruf bertambah (artinya
    # potongan yang hilang ketemu), dan bacaannya tampak seperti kalimat.
    if mask is not None and t:
        t2 = ""
        crop2 = img_bgr[y0:y1, x0:x1]
        big3 = cv2.resize(crop2, None, fx=SCALE, fy=SCALE,
                          interpolation=cv2.INTER_LANCZOS4)
        g3 = cv2.cvtColor(big3, cv2.COLOR_BGR2GRAY)
        g3 = cv2.copyMakeBorder(g3, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
        for psm in (6, 4):
            t2 = _assemble(_words(_run(g3, psm, tmp)))
            if t2:
                break
        if t2 and _looks_sent(t2) and _superset(t2, t):
            t = t2
    return t


def _bacaan_rusak(t):
    """Bacaan OCR tidak layak: pola URL rusak / huruf terasing berantakan.

    Kasus terukur hlm 1: 'PEBASE VISIT O-// WW W.UNLOID LLAL LINE' — hasil
    bacaan 2x terlihat 'berhasil' padahal kacau; eskalasi 4x/6x tidak jalan
    sehingga terjemahan berhenti di 'kunjungi' tanpa tujuan.
    """
    # tanda URL rusak: simbol aneh (//, -) menempel antar huruf ATAU dua token
    # tak dikenal leksikon berturut-turut ('UNLOID LLAL'). Hanya berlaku untuk
    # teks yang jelas berbahasa Inggris (ada >=2 kata level>=2) supaya kalimat
    # Indonesia tidak ikut divonis rusak. Kasus terukur hlm 1: 'PEBASE VISIT
    # O-// WW W.UNLOID LLAL LINE' terbaca 'berhasil' di 2x padahal kacau,
    # sehingga eskalasi 4x/6x tak jalan dan hasil berhenti di 'kunjungi'.
    lvl = (smart.en_level if smart else (lambda _w: 0))
    huruf = re.findall(r"[A-Za-z]{3,}", t)
    if not huruf:
        return True
    if sum(1 for w in huruf if lvl(w) >= 2) < 2:
        return False          # bukan Inggris -> deteksi rusak tak relevan
    asing = 0
    for w in huruf:
        if lvl(w) == 0:
            asing += 1
            if asing >= 2:
                return True
        else:
            asing = 0
    return bool(re.search(r"[A-Za-z]\s?[-/]{2,}\s?[A-Za-z]", t))


def _superset(big, small):
    """Hasil baca-ulang memuat semua kata bacaan lama DAN huruf bertambah.

    Kasus terukur: "IT WAS THIS ASSHOLE, MS. IM." (mask menelan K) vs bacaan
    tanpa mask "IT WAS THIS ASSHOLE, MS. KIM." — sama-sama 6 kata, tapi huruf
    bertambah 2 dan kata 'IM' hilang diganti 'KIM' (hampir sama). Syaratnya:
    kata kecil yang BUKAN substring kata big dianggap tergantikan.
    """
    a = [w.upper() for w in re.findall(r"[A-Za-z]{2,}", big or "")]
    b = [w.upper() for w in re.findall(r"[A-Za-z]{2,}", small or "")]
    if not a or not b:
        return False
    if sum(len(w) for w in a) <= sum(len(w) for w in b):
        return False
    sa = set(a)
    # 5/6 cukup: satu kata tergantikan oleh versi lebih panjang adalah pola
    # "mask menelan huruf" (IM -> KIM), bukan teks tetangga. Tetangga biasanya
    # membuang lebih banyak kata (kasus ocr_grow: hanya 2/6 yang cocok).
    terganti = sum(1 for w in b if w in sa or any(
        w.startswith(s) or s.startswith(w) for s in a if abs(len(s) - len(w)) <= 2))
    return terganti / len(b) >= 0.8


def _looks_sent(t):
    """Tampak seperti kalimat: >=3 kata dan mayoritas huruf, bukan sampah simbol."""
    kata = re.findall(r"[A-Za-z]{2,}", t or "")
    if len(kata) < 3:
        return False
    sampah = re.findall(r"[^A-Za-z .,!?'’-]", t or "")
    return len(sampah) <= 0.15 * len(t)


def _run_text(png, psm, tmp):
    cv2.imwrite(tmp, png)
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    try:
        r = subprocess.run([TESS, tmp, "stdout", "--psm", str(psm), "-l", "eng"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=90)
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout


def _nletters(t):
    return len(re.sub(r"[^A-Za-z]", "", t or ""))


def ocr_grow(img_bgr, box, pad_v=0.85, tmp=None):
    """Baca ulang potongan yang diperluas ke atas/bawah.

    Kalimat dua baris sering hanya baris bawahnya yang lolos filter OCR; membaca
    area yang lebih tinggi membuat kalimat utuh terbaca, jadi tidak ada separuh
    kalimat yang tertinggal dalam bahasa Inggris.
    """
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    bh, bw = max(1, y1 - y0), max(1, x1 - x0)
    gx, gy = int(0.06 * bw) + 2, int(pad_v * bh) + 4
    X0, Y0 = max(0, x0 - gx), max(0, y0 - gy)
    X1, Y1 = min(w, x1 + gx), min(h, y1 + gy)
    crop = img_bgr[Y0:Y1, X0:X1]
    if crop.size == 0:
        return "", (X0, Y0, X1, Y1)
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    best = ""
    for png in (gray, otsu):
        raw = _run_text(png, 6, tmp)
        t = clean(" ".join(ln for ln in (raw or "").splitlines() if ln.strip()))
        if _nletters(t) > _nletters(best):
            best = t
    return best, (X0, Y0, X1, Y1)


def complete_lines(img_bgr, lines, max_gap=0.55):
    """Gabungkan baris glyph asli yang lolos dari ambang OCR ke kotak baris terdekat.

    Kasus nyata (halaman peringatan Ch.0): baris URL putih-di-gelap tidak lolos
    ambang conf OCR sehingga kotak barisnya hanya menutup sebagian glyph; setelah
    dihapus, sisa huruf asli tetap terlihat di PDF. Baris "tinta" (beda signifikan
    dari latar lokal) yang berjarak dekat dari sebuah kotak diserap SELURUHNYA by
    satu pemilik saja - run yang sama tidak dibelah dua kotak, supaya tidak ada
    sliver huruf yang tersisa di garis batas dua kotak.
    """
    if not lines:
        return lines
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    bg = cv2.medianBlur(g, 21)
    ink = cv2.absdiff(g, bg) > 60

    # ---- 1) lebur kotak baris berdekatan (paragraf yang sama) ----
    # Dua kotak yang membelah satu baris glyph menyisakan sliver huruf di garis
    # batasnya (komponen huruf terpotong -> tak terklasifikasi -> tak dihapus).
    # Baris dengan jarak vertikal rapat dan x beririsan dipastikan satu blok:
    # kotaknya digabung, teksnya disambung, jadi satu hapusan utuh.
    def _box(l):
        return l.get("box") or [l["x0"], l["y0"], l["x1"], l["y1"]]
    changed = True
    while changed:
        changed = False
        items = sorted(range(len(lines)), key=lambda k: (_box(lines[k])[1], _box(lines[k])[0]))
        for a, b2 in zip(items, items[1:]):
            la, lb = lines[a], lines[b2]
            ba, bb = _box(la), _box(lb)
            ha = max(1, ba[3] - ba[1])
            hb = max(1, bb[3] - bb[1])
            gap = bb[1] - ba[3]
            ov = min(ba[2], bb[2]) - max(ba[0], bb[0])
            min_w = max(8, min(ba[2] - ba[0], bb[2] - bb[0]))
            # hanya kotak setinggi 1-2 baris teks yang boleh dilebur; kotak grup
            # multi-baris (tinggi ratusan px) membiaskan ambang dan memicu
            # peleburan berantai antar-blok yang berbeda.
            if (0 <= gap <= 0.35 * min(ha, hb) and min(ha, hb) <= 100
                    and ov >= 0.5 * min_w):
                na = [min(ba[0], bb[0]), min(ba[1], bb[1]),
                      max(ba[2], bb[2]), max(ba[3], bb[3])]
                if "box" in la:
                    la["box"] = na
                else:
                    la["x0"], la["y0"], la["x1"], la["y1"] = na
                la["text"] = (la.get("text", "") + " " + lb.get("text", "")).strip()
                lines.remove(lb)
                changed = True
                break

    bs = []
    for l in lines:
        b = l.get("box") or [l["x0"], l["y0"], l["x1"], l["y1"]]
        bs.append([int(v) for v in b])
    inside = np.zeros(H, bool)      # baris di dalam kotak manapun
    claim = np.full(H, -1, np.int32)  # baris run yang sudah jadi milik satu kotak
    # "milik lain": baris yang TAK di dalam kotak ini tetapi di dalam kotak
    # grup lain yang x-nya beririsan. Tanpa penanda ini, kotak pertama bisa
    # menyerap baris milik grup berikutnya (hlm 1 ml51: kotak paragraf 1
    # menyerap baris 'FREEDOM'/'HOW' milik paragraf 2 -> teks digambar dobel).
    for j, (xj0, yj0, xj1, yj1) in enumerate(bs):
        inside[max(0, yj0):min(H, yj1)] = True
    milik_lain = np.zeros(H, bool)
    for j, (xj0, yj0, xj1, yj1) in enumerate(bs):
        if j == 0:
            continue
        milik_lain[max(0, yj0):min(H, yj1)] = True
    for i, (l, b) in enumerate(zip(lines, bs)):
        x0, y0, x1, y1 = b
        if x1 - x0 < 8:
            continue
        h0 = max(1, y1 - y0)
        need = max(3, int(0.04 * (x1 - x0)))
        for d in (-1, 1):
            gap = 0
            y = y1 if d > 0 else y0 - 1
            while 0 <= y < H and gap <= max_gap * h0:
                if inside[y]:
                    break
                if milik_lain[y]:
                    break
                if claim[y] >= 0:
                    # sudah jadi milik kotak lain yang x-nya beririsan -> berhenti
                    j = int(claim[y])
                    ov = min(bs[j][2], x1) - max(bs[j][0], x0)
                    if ov > 0.5 * (x1 - x0):
                        break
                    y += d
                    continue
                if int(ink[y, max(0, x0):min(W, x1)].sum()) < need:
                    gap += 1
                    y += d
                    continue
                # telan SELURUH run tinta (toleransi putus <=2 px di dalam run)
                run_end, z, miss = y, y, 0
                while 0 <= z < H and not inside[z] and miss <= 2:
                    if int(ink[z, max(0, x0):min(W, x1)].sum()) >= need:
                        run_end, miss = z, 0
                    else:
                        miss += 1
                    z += d
                top, bot = (y, run_end) if d > 0 else (run_end, y)
                run_h = bot - top + 1
                new_h = max(bot, y1) - min(top, y0) + 1
                if run_h > 1.6 * h0 or new_h > 2.2 * h0:
                    break  # terlalu tinggi = kemungkinan gambar, bukan baris teks
                claim[top:bot + 1] = i
                if d > 0:
                    b[3] = bot + 1
                else:
                    b[1] = top
                gap = 0
                y = (bot + 1) if d > 0 else (top - 1)
        if b[1] < y0 or b[3] > y1:  # hanya bila memang melebar
            if "box" in l:
                l["box"] = [b[0], b[1], b[2], b[3]]
            else:
                l["x0"], l["y0"], l["x1"], l["y1"] = b
    return lines


def ocr_lines(img_bgr, tmp=None):
    """Fallback: OCR seluruh halaman lalu gabungkan baris (untuk teks di luar balon)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LANCZOS4)
    ws = _words(_run(big, 3, tmp))
    groups = {}
    for w in ws:
        groups.setdefault(w["line"], []).append(w)
    lines = []
    for _, items in groups.items():
        items.sort(key=lambda d: d["x0"])
        text = clean(" ".join(d["text"] for d in items))
        if not re.search(r"[A-Za-z]{2}", text):
            continue
        lines.append({"text": text,
                      "x0": min(d["x0"] for d in items), "y0": min(d["y0"] for d in items),
                      "x1": max(d["x1"] for d in items), "y1": max(d["y1"] for d in items)})
    lines.sort(key=lambda l: (l["y0"], l["x0"]))
    return lines
