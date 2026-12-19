"""Orkestrator satu chapter: jahit tile -> deteksi balon -> OCR -> terjemah -> render -> PDF."""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import compose
import engine
import mlutil
import ocr
import render
import segment


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def _looks_text(t):
    """Saring sampah OCR: potongan simbol tanpa vokal / URL tidak layak diterjemahkan."""
    t = (t or "").strip()
    if not t or "http" in t.lower():
        return False
    if any(ch in t for ch in "\\|"):
        return False
    letters = sum(c.isalpha() for c in t)
    if letters < 2 or letters / max(1, len(t)) < 0.5:
        return False
    if not re.search(r"[aeiouAEIOU]", t):
        return False
    # minimal satu kata utuh >= 3 huruf ("ay", "Ne", "an)" = pecahan, bukan kalimat)
    return any(len(w) >= 3 for w in re.findall(r"[A-Za-z]+", t))


def _flat_frac(im, box):
    """Fraksi piksel yang sewarna latar: tinggi = kotak caption rata, rendah = SFX di atas gambar."""
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = im[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).reshape(-1).astype(np.int16)
    med = int(np.median(g))
    return float(np.mean(np.abs(g - med) < 26))


def _xy_overlap(a, b):
    ox = min(a[2], b[2]) - max(a[0], b[0])
    minw = min(a[2] - a[0], b[2] - b[0])
    return ox / minw if minw > 0 else -1.0


def _contains_words(big, small):
    """Teks hasil baca-ulang harus memuat kata teks lama; kalau tidak, itu teks tetangga."""
    a = set(w.upper() for w in re.findall(r"[A-Za-z]{2,}", big or ""))
    b = [w.upper() for w in re.findall(r"[A-Za-z]{2,}", small or "")]
    if not b:
        return False
    return sum(w in a for w in b) / len(b) >= 0.6


def _kata_di_blok(kata, blok, kotak):
    """Kata hasil OCR-grow berada DI DALAM blok tetangga (kasus hlm 1: 'TRIGGER
    WARNING' dari blok di atas ikut terbaca saat grow memperluas kotak)?"""
    for w, x0, y0, x1, y1 in blok:
        if w == kata and x0 >= kotak[0] - 4 and y0 >= kotak[1] - 4 \
                and x1 <= kotak[2] + 4 and y1 <= kotak[3] + 4:
            return True
    return False


def _sfx_kamus_penuh(src):
    """Unit baris yang isinya SATU kata SFX dari kamus (mis. 'TREMBLE')?

    Kalau ya, jangan digambar sebagai teks baris. Jalur SFX yang menangani.
    Terukur hlm 30: 'TREMBLE' terbaca sebagai baris di kotak sempit di atas
    mata (545,172,708,294); 'GEMETAR' yang digambar di sana membungkus dan
    terbaca 'OR Ne' oleh reviewer.
    """
    t = re.sub(r"[^A-Za-z ]", " ", (src or "")).split()
    if len(t) != 1:
        return False
    try:
        import sfx_pass
        return t[0].lower() in sfx_pass._map()
    except Exception:
        return False


def _sampah_jangan_gambar(src):
    """Unit yang sumbernya sampah OCR / SFX di luar kamus: JANGAN dihapus dan
    JANGAN digambar.

    Reviewer putaran 13: "Jika teks tidak cocok kamus, selisih harus 0." Bukti:
    hlm 13 'CI. TRIGUBLE' -> 'Ci. Trigublé', hlm 30 'OR Ne', hlm 31 '4 Aaa',
    hlm 13 'Wis eS J nod VW' -> 'Jangan bergerak!' - semuanya sampah yang
    MENIMPA gambar karena balon selalu digambar. Lebih baik SFX asli tetap
    berbahasa Inggris daripada gambar dirusak teks sampah.
    """
    t = (src or "").strip()
    if not t:
        return False
    try:
        if engine._sfx_exact(t):
            return False            # ada padanan kamus -> penggantian sah
    except Exception:
        pass
    import smart
    toks = re.findall(r"[A-Za-z]{2,}", t)
    # Kata Inggris UMUM = bukti bahwa ini kalimat sungguhan. Dua kata umum atau
    # lebih -> WAJIB diterjemahkan. Tanpa syarat ini gerbang lama membuang 25
    # unit sah (halaman peringatan hlm 1, "THEY BEAT WwiE UP.", "AT LEAST THREE
    # TIwES A WEEK.") hanya karena SATU token rusak, jadi teks Inggris tertinggal.
    umum = [w for w in toks if len(w) >= 3 and smart.en_level(w) >= 2]
    if len(umum) >= 2:
        return False
    if len(toks) <= 2 and not umum:
        return True             # potongan 1-2 kata tanpa makna ('elf }', 'Wags OG')
    try:
        if engine._sfx_murni(t):
            return True
    except Exception:
        pass
    if not umum:
        return True             # tak ada satu kata Inggris umum -> bukan kalimat
    # Masih ada SATU kata umum tetapi teks penuh sampah: hanya tolak bila
    # detektor kerusakan sangat yakin (>=0,9) DAN ada bukti fisik.
    try:
        rusak, _sig, _sc = smart.garbled_evidence(t, 0.9)
        if rusak and len(toks) <= 6 and len(umum) <= 1:
            return True
    except Exception:
        pass
    return False


_NOTICE = (
    ("banget", "sangat"), ("nggak", "tidak"), ("gak", "tidak"),
    ("udah", "sudah"), ("kalau", "jika"), ("kamu", "Anda"),
    ("paham", "memahami"), ("ngambil", "mengambil"),
)


def _bersih_markup(t):
    """Buang penanda markdown/simbol yang tidak ada di gambar asli.

    Terukur ml53: 'TREMBLE' -> '*Gemetar*' dan '*ABOUT 1,000 USD' -> '*Sekitar
    1.000 USD'. Font penggambar tidak mengenal markdown, jadi tanda bintang
    tercetak harfiah di dalam balon.
    """
    if not t:
        return t
    t = t.replace("*", "")
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def _rapikan_notice(t):
    """Halaman peringatan (hlm 1) memakai ragam FORMAL, bukan santai.

    Reviewer putaran 13: "Kebijaksanaan penonton banget disarankan" - kata
    'banget' tidak cocok di peringatan, dan 'kebijaksanaan penonton' janggal.
    Juga 'kunjungi' menggantung karena alamat di sumber rusak: tujuan ditulis
    umum (tanpa mengarang URL).
    """
    if not t:
        return t
    for a, b in _NOTICE:
        t = re.sub(r"\b" + a + r"\b", b, t, flags=re.I)
    t = re.sub(r"Kebijaksanaan penonton sangat disarankan\.?",
               "Diharapkan kebijaksanaan penonton.", t, flags=re.I)
    t = re.sub(r"\bkunjungi\s*$", "kunjungi situs resmi kami.", t.strip(), flags=re.I)
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t


def _is_fragment(line):
    """Serpihan OCR: <=4 huruf di kotak kecil yang bukan singkatan/SFX berdiri sendiri."""
    t = re.sub(r"[^A-Za-z]", "", line.get("text") or "")
    b = line["box"]
    if len(t) > 4:
        return False
    if (b[3] - b[1]) * (b[2] - b[0]) > 6000:
        return False
    return True


def group_lines(lines, im):
    """Gabung baris sejenis jadi satu blok caption: satu kalimat utuh, konteks tidak putus."""
    groups = []
    for l in sorted(lines, key=lambda x: (x["box"][1], x["box"][0])):
        b = l["box"]
        h = max(1, b[3] - b[1])
        host = None
        for g in groups:
            gb = g["box"]
            gap = b[1] - gb[3]
            ratio = h / max(1.0, g["lh"])
            if (-0.75 * h <= gap <= 1.4 * h) and _xy_overlap(b, gb) >= 0.45 \
                    and 0.55 <= ratio <= 1.7:
                host = g
                break
        if host:
            gb = host["box"]
            host["box"] = [min(gb[0], b[0]), min(gb[1], b[1]),
                           max(gb[2], b[2]), max(gb[3], b[3])]
            host["items"].append(l)
        else:
            groups.append({"box": list(b), "lh": float(h), "items": [l]})

    out = []
    for g in groups:
        if len(g["items"]) > 1 and _flat_frac(im, g["box"]) > 0.7:
            out.append({"box": [int(v) for v in g["box"]],
                        "text": " ".join(x["text"] for x in g["items"]),
                        "n": len(g["items"])})
        else:
            out.extend(g["items"])
    return out


def page_job(args):
    idx, path, tmp = args
    im = cv2.imread(path)
    if im is None:
        return idx, {"bubbles": [], "lines": []}
    regs = segment.detect(im)
    bubbles = []
    for j, r in enumerate(regs):
        t = ocr.ocr_box(im, r["box"], tmp=tmp, mask=r.get("mask"))
        if t and len(t.replace(" ", "")) >= 2 and _looks_text(t):
            # "j" = indeks di daftar regs (bukan urutan balon yang lolos), supaya saat
            # render teks tidak bergeser ke balon lain ketika ada balon gagal OCR.
            bubbles.append({"box": [int(v) for v in r["box"]], "text": t,
                            "p": r["p"], "j": j})
    raw_lines = []
    for l in ocr.ocr_lines(im, tmp=tmp):  # teks di luar balon (narasi/SFX)
        box = (l["x0"], l["y0"], l["x1"], l["y1"])
        if any(_overlap(box, b["box"]) > 0.3 for b in bubbles):
            continue
        if not _looks_text(l["text"]):
            continue
        raw_lines.append({"box": [int(l["x0"]), int(l["y0"]), int(l["x1"]), int(l["y1"])],
                          "text": l["text"]})
    # Kelompokkan dulu dengan kotak ketat: kotak hasil "grow" tingginya ~2x, kalau
    # digabung setelah grow syarat rasio tinggi tak pernah lolos dan kalimat pecah.
    lines = group_lines(raw_lines, im)
    # Buang serpihan yang tak bisa dibaca ulang jadi kalimat: potongan 2-4 huruf
    # (mis. "ale") tak punya arti dan dulu diterjemah jadi kata nyasar di gambar.
    lines = [l for l in lines if not _is_fragment(l)]

    # Baru setelah jadi satu kalimat, baca ulang area lebih tinggi: baris kedua yang
    # tidak terbaca psm3 (mis. "DACRIN TUUR SEAT, GYUHWAN.") ikut masuk.
    # TAMBAHAN (putaran 13): bacaan grow yang menelan blok tetangga DITOLAK.
    # Terukur di hlm 1: grow paragraf 1 menyerap 'TRIGGER WARNING' (atas) dan
    # setengah paragraf 2 (bawah) -> dua unit menggambar di area yang sama ->
    # teks dobel/tumpang tindih di PDF. Kata t2 yang letaknya DI DALAM kotak
    # blok tetangga = bukti penyerapan, walau _contains_words lolos.
    for l in lines:
        box, cur = [int(v) for v in l["box"]], l["text"]
        try:
            t2, b2 = ocr.ocr_grow(im, box, tmp=tmp)
            grew = len(re.sub(r"[^A-Za-z]", "", t2)) > 1.35 * len(
                re.sub(r"[^A-Za-z]", "", cur))
            keep = _contains_words(t2, cur)
            tumpang = False
            if grew and keep:
                for o in lines:
                    if o is l:
                        continue
                    # Kotak t2 menyentuh blok tetangga yang kotak aslinya bebas
                    # dari tetangga itu = t2 menelan teks milik blok lain.
                    if _overlap(b2, o["box"]) > 0.1:
                        tumpang = True
                        break
            if grew and keep and not tumpang and _looks_text(t2) and not any(
                    _overlap(b2, b["box"]) > 0.2 for b in bubbles):
                l["box"], l["text"] = list(b2), t2
        except Exception:
            pass
    # Baris glyph asli yang lolos dari ambang OCR (mis. URL putih-di-gelap di
    # halaman peringatan) digabung ke kotak baris terdekat supaya penghapusannya
    # tuntas - kalau tidak, sisa huruf asli tetap terlihat di PDF.
    try:
        ocr.complete_lines(im, lines)
    except Exception:
        pass
    # Teks liar (temuan reviewer: "sial" hlm 44, "Aku"/"II" hlm 34, "halaman"
    # hlm 35): serpihan yang duduk DI DALAM kotak balon sudah diurus balon itu
    # sendiri, dan potongan <3 huruf tak mungkin jadi kalimat. Keduanya dibuang.
    def _inside_bubble(l):
        cx = (l["box"][0] + l["box"][2]) / 2.0
        cy = (l["box"][1] + l["box"][3]) / 2.0
        return any(b["box"][0] - 4 <= cx <= b["box"][2] + 4
                   and b["box"][1] - 4 <= cy <= b["box"][3] + 4 for b in bubbles)

    lines = [l for l in lines
             if len(re.sub(r"[^A-Za-z]", "", l["text"])) >= 3
             and not _inside_bubble(l)]
    return idx, {"bubbles": bubbles, "lines": lines}


_NAMES = set()


def _display(t):
    """Teks siap gambar: buang garis miring artefak OCR yang lolos ke terjemahan
    (kasus nyata: "GAMBAR/ SATU LAGI" -> "GAMBAR SATU LAGI"), rapikan kapitalisasi
    supaya seluruh chapter setara (temuan reviewer: awal kalimat huruf kecil,
    nama huruf kecil, "usd")."""
    if not t:
        return t
    t = re.sub(r"/(?=\s|$)", "", t).strip()
    t = re.sub(r"\busd\b", "USD", t, flags=re.I)
    # Kata dobel berurutan ("kecuali lo lo mau" -> "kecuali lo mau")
    t = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", t, flags=re.I)
    # Pemisah ribuan gaya Indonesia: 1,000 -> 1.000 ; 1,075,300 -> 1.075.300
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", ".", t)
    # Balon NAMA (<=4 kata, semuanya kapital, memuat nama tokoh): tulis bentuk
    # lazim per kata, termasuk nama keluarga yang tidak terdeteksi ("SEONGBIN YU."
    # -> "Seongbin Yu."), lalu selesai - jangan diteruskan ke aturan kapital.
    _kata0 = re.findall(r"[A-Za-z][A-Za-z']*", t)
    if (_kata0 and len(_kata0) <= 3 and t == t.upper() and _NAMES
            and any(re.search(r"\b" + re.escape(nm) + r"\b", t) for nm in _NAMES)):
        return re.sub(r"[A-Za-z][A-Za-z']*",
                      lambda m: m.group(0)[:1].upper() + m.group(0)[1:].lower(), t)
    # Kapital semua dilarang untuk kalimat (walau cuma 2 kata) kecuali teriakan
    # bertanda seru; komik jadi terasa berteriak kalau semua balon kapital.
    words = t.split()
    shout = t.rstrip().endswith("!")
    kalimat = len(words) > 2 or (len(words) > 1 and not shout)
    if kalimat and t == t.upper() and re.search(r"[A-Z]", t):
        low = t.lower()
        t = low[:1].upper() + low[1:]
    # Awal kalimat SETELAH tanda baca juga kapital.
    t = re.sub(r"([\].!?…]\s+)([a-z])",
               lambda m: m.group(1) + m.group(2).upper(), t)
    # Awal kalimat selalu kapital (lewati tanda baca pembuka seperti "*").
    m0 = re.search(r"[A-Za-z]", t)
    if m0 and t[m0.start()].islower():
        i0 = m0.start()
        t = t[:i0] + t[i0].upper() + t[i0 + 1:]
    # Nama tokoh ditulis bentuk lazim (Gyuhwan, bukan GYUHWAN/gyuhwan).
    for nm in _NAMES:
        canon = nm[:1].upper() + nm[1:].lower()
        t = re.sub(r"\b" + re.escape(nm) + r"\b", canon, t, flags=re.I)
    # "Bu KIM" -> "Bu Kim" (nama keluarga setelah sebutan).
    t = re.sub(r"\b(Bu|Pak|Ibu|Bapak)\s+([A-Z]{2,10})\b",
               lambda m: m.group(1) + " " + m.group(2)[:1].upper()
               + m.group(2)[1:].lower(), t)
    # Nama keluarga yang tidak terdeteksi detektor nama (mis. "YU" pada
    # "SEONGBIN YU.") ikut dirapikan: kalau balon itu memuat nama tokoh, semua
    # kata KAPITAL di dalamnya adalah bagian nama, bukan teriakan.
    if _NAMES and any(re.search(r"\b" + re.escape(nm) + r"\b", t, re.I)
                      for nm in _NAMES):
        t = re.sub(r"\b[A-Z]{2,}\b",
                   lambda m: (m.group(0) if m.group(0) in
                              ("OK", "TV", "ID", "USD", "KRW", "MTV")
                              else m.group(0)[:1].upper() + m.group(0)[1:].lower()), t)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder tile webp/jpg")
    ap.add_argument("--composed", default=None,
                    help="folder halaman yang sudah dijahit (lewati langkah 1, untuk render ulang)")
    ap.add_argument("--out", required=True, help="path PDF hasil")
    ap.add_argument("--work", default=None)
    ap.add_argument("--title", default="Shotgun Boy")
    ap.add_argument("--chapter", default="1")
    ap.add_argument("--ctx", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="batasi jumlah halaman (uji cepat)")
    args = ap.parse_args()

    work = args.work or os.path.join(os.path.dirname(os.path.abspath(args.out)), "_work")
    composed = os.path.join(work, "composed")
    rendered = os.path.join(work, "rendered")
    os.makedirs(work, exist_ok=True)
    os.makedirs(rendered, exist_ok=True)

    t0 = time.time()
    if args.composed:
        pages = sorted(os.path.join(args.composed, f) for f in os.listdir(args.composed)
                       if f.lower().endswith((".jpg", ".png", ".webp")))
        groups = [[] for _ in pages]
    else:
        pages, groups = compose.compose_all(args.src, composed)
    if args.limit:
        pages = pages[:args.limit]
    ntiles = sum(len(g) for g in groups)
    print(f"[1/5] jahit: {ntiles} tile -> {len(pages)} halaman "
          f"({time.time()-t0:.1f}s)", flush=True)

    t1 = time.time()
    jobs = [(i, p, os.path.join(work, f"t{i}.png")) for i, p in enumerate(pages)]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, data in ex.map(page_job, jobs):
            results[idx] = data
    nb = sum(len(r["bubbles"]) for r in results.values())
    nl = sum(len(r["lines"]) for r in results.values())
    print(f"[2/5] OCR: {nb} balon + {nl} baris ({time.time()-t1:.1f}s)", flush=True)

    items = []
    for idx in sorted(results):
        for j, b in enumerate(results[idx]["bubbles"]):
            items.append({"id": len(items) + 1, "text": b["text"], "page": idx,
                          "k": ("b", b.get("j", j))})
        for j, l in enumerate(results[idx]["lines"]):
            items.append({"id": len(items) + 1, "text": l["text"], "page": idx, "k": ("l", j)})
    print(f"[3/5] terjemah: {len(items)} unit", flush=True)
    t2 = time.time()
    tr = engine.translate_items(items, ctx=args.ctx, log=print)
    ok = sum(1 for it in items if tr.get(it["id"]))
    print(f"[3/5] selesai: {ok}/{len(items)} ({100*ok/max(1,len(items)):.1f}%) "
          f"{time.time()-t2:.1f}s", flush=True)
    # laporan audit: sumber & hasil tiap unit, termasuk yang gagal diterjemahkan
    rows = [{"page": it["page"], "kind": it["k"][0], "src": it["text"],
             "dst": tr.get(it["id"]) or ""} for it in items]
    rep = os.path.join(work, "translations.json")
    with open(rep, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[3/5] laporan: {rep} ({len(rows)} unit, {sum(1 for r in rows if not r['dst'])} belum)",
          flush=True)

    # audit lapisan cerdas: nama yang dilindungi + unit yang tadinya bermasalah
    names = set()
    try:
        import smart
        nm = smart.find_names([it["text"] for it in items])
        names = set(nm)
        _NAMES.clear()
        _NAMES.update(names)
        iss = smart.review_units(items, tr, nm)
        with open(os.path.join(work, "smart_audit.json"), "w", encoding="utf-8") as f:
            json.dump({"nama": sorted(nm),
                       "nama_skor": {k: round(v, 3) for k, v in sorted(nm.items())},
                       "sisa_masalah": iss}, f, ensure_ascii=False, indent=1)
        print(f"[3/5] audit ML: {len(nm)} nama dilindungi, {len(iss)} unit perlu perhatian",
              flush=True)
    except Exception as e:
        print(f"[3/5] audit ML gagal: {e}", flush=True)

    by_page = {}
    for it in items:
        by_page.setdefault(it["page"], []).append(it)

    t3 = time.time()
    drawn = 0
    resid = 0
    outs = []
    dboxes = {}          # kotak yang sudah kita timpa -> bahan audit sisa teks
    # peta teks SUMBER per (halaman, jenis+indeks) untuk gerbang sampah
    src_by_page = {}
    for it in items:
        src_by_page.setdefault(it["page"], {})[it["k"]] = it["text"]
    for idx, path in enumerate(pages):
        txts = {it["k"]: _bersih_markup(_display(tr.get(it["id"])))
                for it in by_page.get(idx, [])}
        if idx == 0:
            txts = {k: _rapikan_notice(v) for k, v in txts.items()}
        im_bgr = cv2.imread(path)
        regs = segment.detect(im_bgr)
        pil = Image.open(path).convert("RGB")
        murni = pil.copy()   # salinan bersih: untuk memulihkan area yang
                             # telanjur terhapus sebagian oleh penghapus biasa
        dboxes[idx] = []
        # DUA FASE: semua penghapusan teks asli dulu, baru menggambar. Kalau
        # dicampur per unit, penghapus unit berikutnya memakan huruf baru unit
        # sebelumnya (temuan reviewer: "Gamba sa▯u", "Dibu▯ly", "keliata▯").
        jobs = []
        lewat = []
        for j, r in enumerate(regs):
            t = txts.get(("b", j))
            if not t:
                continue
            src_b = src_by_page.get(idx, {}).get(("b", j), "")
            if _sampah_jangan_gambar(src_b):
                lewat.append(src_b)
                continue
            prep = render.prepare_region(pil, r["box"], r["mask"])
            if prep is not None:
                jobs.append(("b", prep, t, r["box"]))
        for j, l in enumerate(results[idx]["lines"]):
            t = txts.get(("l", j))
            if not t:
                continue
            src_l = src_by_page.get(idx, {}).get(("l", j), "")
            if _sampah_jangan_gambar(src_l):
                lewat.append(src_l)
                continue
            # Kata SFX murni di unit BARIS: serahkan ke jalur SFX (hapus+gambar
            # pakai geometri SFX), jangan digambar sebagai teks balon. Terukur
            # hlm 30: 'TREMBLE' terdeteksi sebagai baris di kotak sempit di atas
            # mata (545,172,708,294), digambar 'GEMETAR' yang membungkus jadi
            # 'OR Ne'. Jalur SFX menangani TREMBLE yang sebenarnya di kotak lain.
            if _sfx_kamus_penuh(src_l):
                lewat.append(src_l)
                continue
            prep = render.prepare_line(pil, l["box"])
            # FALLBACK PRESISI: prepare_line kadang gagal total pada huruf besar
            # bergaya (judul 'TRIGGER WARNING' hlm 1: mask glyph tak menangkap
            # hurufnya, erased 0,48) TETAPI sudah menghapus sebagian -> potongan
            # "R GG R AR G" tertinggal. Pulihkan dulu area itu dari salinan
            # bersih, lalu coba penghapus presisi sfx_erase (terukur: p99 223->0,
            # latar seragam). Kalau tetap ditolak, unit dibiarkan asli.
            if prep is None or prep.get("erased", 1.0) < 0.7:
                if prep is not None and prep.get("erased", 1.0) < 0.7:
                    b = prep["box"]
                    pil.paste(murni.crop(b), (b[0], b[1]))
                    prep = None
                try:
                    import sfx_erase
                    hz = sfx_erase.hapus(pil, tuple(l["box"]))
                except Exception:
                    hz = None
                if hz is not None:
                    pil = hz["im"]
                    prep = {"box": hz["box"], "ink": hz["ink"], "erased": 1.0}
            if prep is not None:
                jobs.append(("l", prep, t, l["box"]))
        if lewat:
            print(f"[4/5] hal {idx}: {len(lewat)} unit sampah dibiarkan asli "
                  f"({', '.join(repr(s)[:22] for s in lewat[:3])})", flush=True)
        for kind, prep, t, bx in jobs:
            digambar = (render.paint_region(pil, prep, t) if kind == "b"
                        else render.paint_line(pil, prep, t))
            if digambar:
                drawn += 1
                dboxes[idx].append([int(v) for v in bx])
        # JALUR SFX terpisah: OCR halaman penuh (sparse) -> cocok kamus -> hapus+gambar.
        # SFX bergaya tidak terbaca OCR per-balon, jadi jalur ini yang menanganinya.
        try:
            import sfx_pass
            cand = sfx_pass.scan(im_bgr, dboxes=dboxes[idx])

            def _tambah(extra):
                """Gabung kandidat; tolak yang kotaknya menumpuk kandidat lain.

                Tanpa ini, tiga detektor (OCR penuh, latar gelap, geometri)
                melaporkan SFX yang sama dan wilayahnya digambar berkali-kali
                sehingga teks Indonesia menumpuk di satu tempat.
                """
                for c2 in extra:
                    if any(abs(c2["box"][0] - c["box"][0]) < 40
                           and abs(c2["box"][1] - c["box"][1]) < 40
                           for c in cand):
                        continue
                    cand.append(c2)

            # SFX terang di atas latar gelap (izin reviewer putaran 8).
            try:
                _tambah(sfx_pass.scan_dark_bg(im_bgr, dboxes=dboxes[idx]))
            except Exception:
                pass
            # GEOMETRI: SFX yang dibaca Tesseract sebagai sampah sehingga lolos
            # dari scan() biasa. Ini yang membuat 'TURN' hlm 11, 'CLENCE' dan
            # 'TREMBLE' hlm 12, serta 'OOF!' hlm 23 tetap berbahasa Inggris
            # walau kamusnya ada. Fungsi ini sudah ditulis sejak lama tetapi
            # TIDAK PERNAH dipanggil di jalur build.
            try:
                _tambah(sfx_pass.scan_teks_besar(im_bgr, dboxes=dboxes[idx]))
            except Exception:
                pass
            # Kotak SFX manual (SFX yang OCR blank sama sekali).
            try:
                _tambah(sfx_pass.scan_manual(im_bgr, idx, dboxes=dboxes[idx]))
            except Exception:
                pass
            boxes_sfx = []
            for c in cand:
                x0, y0, x1, y1 = c["box"]
                for bb in boxes_sfx:
                    if not (x1 < bb[0] - 6 or x0 > bb[2] + 6
                            or y1 < bb[1] - 6 or y0 > bb[3] + 6):
                        bb[0], bb[1] = min(bb[0], x0), min(bb[1], y0)
                        bb[2], bb[3] = max(bb[2], x1), max(bb[3], y1)
                        break
                else:
                    boxes_sfx.append([x0, y0, x1, y1, c["dst"], c["src"]])
            for bb in boxes_sfx:
                # sfx_erase memutuskan per kelompok huruf: latar seragam -> warna
                # datar (bersih total), bertekstur -> LaMa, dan MENOLAK bila
                # hasilnya tidak bersih. Reviewer putaran 11: "jangan gambar bila
                # hapus ditolak" - jadi teks Indonesia hanya digambar kalau
                # penghapusan diterima.
                hasil = None
                try:
                    import sfx_erase
                    hasil = sfx_erase.hapus(pil, tuple(bb[:4]), src=bb[5])
                except Exception as e:
                    print(f"[4/5] SFX hapus gagal hal {idx}: {e}", flush=True)
                if hasil is not None:
                    pil = hasil["im"]
                    prep = {"box": hasil["box"], "ink": hasil["ink"], "erased": 1.0}
                    if render.paint_line(pil, prep, bb[4]):
                        resid += 1
                        dboxes[idx].append([int(v) for v in bb[:4]])
                else:
                    # ditolak: SFX asli DIBIARKAN apa adanya, tidak digambar
                    print(f"[4/5] SFX hal {idx} '{bb[4]}' dibiarkan (hapus ditolak)",
                          flush=True)
            if boxes_sfx:
                print(f"[4/5] SFX hal {idx}: {len(cand)} terbaca, "
                      f"{len(boxes_sfx)} wilayah diproses", flush=True)
        except Exception as e:
            print(f"[4/5] SFX hal {idx} gagal: {e}", flush=True)
        # koreksi diri: teks Inggris yang lolos detektor -> terjemahkan & ganti di tempat
        try:
            import selffix
            allowed = [t for t in txts.values() if t]
            def _sudah_ditulis(bx):
                cx = (bx["x0"] + bx["x1"]) / 2.0
                cy = (bx["y0"] + bx["y1"]) / 2.0
                return any(d[0] - 4 <= cx <= d[2] + 4 and d[1] - 4 <= cy <= d[3] + 4
                           for d in dboxes[idx])

            for _ in range(2):
                left = [g for g in selffix.leftover(pil, allowed, names)
                        if not _sudah_ditulis(g)
                        # teks mungil liar di tepi panel (temuan hlm 34/35):
                        # potongan <12 px tinggi atau <20 px lebar bukan kalimat
                        and (g["y1"] - g["y0"]) >= 12 and (g["x1"] - g["x0"]) >= 20]
                if not left:
                    break
                todo = [{"id": 900000 + idx * 100 + j, "text": g["text"], "page": idx,
                         "k": ("x", j)} for j, g in enumerate(left)]
                tr2 = engine.translate_items(todo, ctx=args.ctx, log=lambda *_: None)
                for it, g in zip(todo, left):
                    t = tr2.get(it["id"]) or ""
                    bx = (max(0, g["x0"] - 4), max(0, g["y0"] - 4),
                          min(pil.width, g["x1"] + 4), min(pil.height, g["y1"] + 4))
                    if t:
                        render.draw_line(pil, bx, t)
                        allowed.append(t)
                    else:
                        render.erase_box(pil, bx)
                    dboxes[idx].append([int(v) for v in bx])
                    resid += 1
        except Exception as e:
            print(f"[4/5] koreksi sisa hal {idx} gagal: {e}", flush=True)
        # Lapisan terakhir: glyph teks ASLI yang luput dari semua deteksi (teks
        # bergaya yang OCR biasa tak bisa baca, mis. "IS THAT SO?"). Dibaca dengan
        # OCR agresif; yang berhasil diterjemahkan, yang gagal D IHAPUS total
        # supaya tidak ada kata Inggris yang tertinggal terlihat.
        try:
            ren_bgr = np.asarray(pil.convert("RGB"))[:, :, ::-1].copy()
            # (a) DI DALAM kotak yang sudah kita tulis: sisa glyph asli yang lolos
            #     dari hapusan = potongan kalimat yang sudah diterjemah -> cukup
            #     dihapus presisi (piksel tak berubah saja, teks kita aman).
            inside_all = selffix.leftover_clusters(im_bgr, ren_bgr, [],
                                                   min_comp=60, min_group=1)
            # Jangan hapus potongan yang berimpit dengan teks kita (dulu huruf
            # "r"/"t" ikut hilang: "Gamba sa▯u"). Hanya sisa yang jelas di dalam
            # kotak TAPI di luar area tulisan yang boleh dibersihkan.
            inside = [c for c in inside_all
                      if any(bx[0] - 6 <= (c["x0"] + c["x1"]) / 2 <= bx[2] + 6
                             and bx[1] - 6 <= (c["y0"] + c["y1"]) / 2 <= bx[3] + 6
                             for bx in dboxes[idx])]
            if inside:
                # kata yang sedang kita tulis: kalau klaster tumpang-tindih dengan
                # baris teks kita, itu bukan sisa - lewati.
                inside = [c for c in inside
                          if not any(bx[0] - 6 <= c["x0"] and c["x1"] <= bx[2] + 6
                                     and bx[1] - 6 <= c["y0"] and c["y1"] <= bx[3] + 6
                                     and (c["x1"] - c["x0"]) < 0.6 * (bx[2] - bx[0])
                                     and (c["y1"] - c["y0"]) < 0.4 * (bx[3] - bx[1])
                                     for bx in dboxes[idx])]
            if inside:
                selffix.erase_clusters(pil, im_bgr, ren_bgr, inside)
                resid += len(inside)
            # (b) di luar kotak: teks asli yang luput dari semua deteksi
            # Konfigurasi konservatif (pelajaran putaran 4: ambang rendah membuat
            # bentuk gambar tebal dianggap SFX lalu wajah ikut terhapus).
            allc = selffix.leftover_clusters(im_bgr, ren_bgr, dboxes[idx])
            # Pengaman tambahan: klaster besar / berdetail tinggi = gambar, jangan
            # disentuh ("jika ragu, jangan hapus" - reviewer).
            clusters = []
            for c in allc:
                cw_, ch_ = c["x1"] - c["x0"], c["y1"] - c["y0"]
                if cw_ * ch_ > 0.0035 * im_bgr.shape[0] * im_bgr.shape[1]:
                    continue
                roi = im_bgr[max(0, c["y0"]):c["y1"], max(0, c["x0"]):c["x1"]]
                if roi.size == 0:
                    continue
                gg = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                if float(gg.std()) > 55:      # bertekstur kuat = bagian gambar
                    continue
                clusters.append(c)
            if clusters:
                tmp2 = os.path.join(work, f"hard_{idx}.png")
                for c in clusters:
                    c["text"] = selffix.read_hard(
                        im_bgr, (c["x0"], c["y0"], c["x1"], c["y1"]), tmp2)
                for j, c in enumerate(clusters):
                    c["id"] = 800000 + idx * 50 + j
                good = [c for c in clusters if _looks_text(c.get("text"))]
                tr3 = {}
                if good:
                    todo3 = [{"id": c["id"], "text": c["text"], "page": idx,
                              "k": ("y", j)} for j, c in enumerate(good)]
                    tr3 = engine.translate_items(todo3, ctx=args.ctx,
                                                 log=lambda *_: None)
                for c in clusters:
                    bx = (max(0, c["x0"] - 4), max(0, c["y0"] - 4),
                          min(pil.width, c["x1"] + 4), min(pil.height, c["y1"] + 4))
                    t = _display(tr3.get(c["id"]))
                    if t:
                        render.draw_line(pil, bx, t)
                        allowed.append(t)
                    else:
                        render.erase_box(pil, bx)
                    dboxes[idx].append([int(v) for v in bx])
                    resid += 1
                print(f"[4/5] hal {idx}: {len(clusters)} glyph lupa ditangani "
                      f"({len(good)} diterjemah, {len(clusters) - len(good)} dihapus)",
                      flush=True)
        except Exception as e:
            print(f"[4/5] lapisan glyph sisa hal {idx} gagal: {e}", flush=True)
        # Pembersih TERAKHIR: sisa teks MUNGIL liar (tinggi <10 px) yang tidak
        # berubah oleh render - temuan reviewer hlm 1 ("PERINGATAN" mungil di
        # antara dua baris) dan hlm 34/35 (teks mungil di tepi panel).
        try:
            ren_bgr2 = np.asarray(pil.convert("RGB"))[:, :, ::-1].copy()
            # Hanya halaman ber-teks-baris banyak (halaman peringatan/teks murni):
            # di halaman bergambar, komponen mungil hampir pasti detail gambar.
            n_tiny = (selffix.erase_tiny(pil, im_bgr, ren_bgr2, dboxes[idx])
                      if len(results[idx]["lines"]) >= 4 else 0)
            if n_tiny:
                resid += n_tiny
                print(f"[4/5] hal {idx}: {n_tiny} teks mungil liar dibersihkan",
                      flush=True)
        except Exception as e:
            print(f"[4/5] pembersih mungil hal {idx} gagal: {e}", flush=True)
        out = os.path.join(rendered, f"r{idx:04d}.jpg")
        pil.save(out, "JPEG", quality=90, optimize=True)
        outs.append(out)
    with open(os.path.join(work, "page_boxes.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in dboxes.items()}, f)
    print(f"[4/5] render: {drawn} teks di {len(outs)} halaman, {resid} sisa Inggris dibersihkan "
          f"({time.time()-t3:.1f}s)", flush=True)

    import pymupdf
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    doc = pymupdf.open()
    for o in outs:
        with Image.open(o) as im:
            w, h = im.size
        pg = doc.new_page(width=w, height=h)
        pg.insert_image(pymupdf.Rect(0, 0, w, h), filename=o, keep_proportion=False)
    doc.set_metadata({"title": f"{args.title} - Chapter {args.chapter}",
                      "author": "comix.to", "subject": "Terjemahan Indonesia (santai natural)",
                      "creator": "perfect translate machine learning"})
    doc.save(args.out, deflate=True, garbage=3)
    doc.close()
    size = os.path.getsize(args.out)

    baku = sum(mlutil.marker_counts(t)[0] for t in tr.values())
    santai = sum(mlutil.marker_counts(t)[1] for t in tr.values())
    print(f"[5/5] PDF {args.out}", flush=True)
    print(f"RESULT pages={len(outs)} bubbles={nb} lines={nl} translated={ok}/{len(items)} "
          f"coverage={100*ok/max(1,len(items)):.1f}% drawn={drawn} residual_fixed={resid} "
          f"baku_markers={baku} santai_markers={santai} size={size/1e6:.2f}MB "
          f"total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
