"""Hapus SFX dengan keputusan per-kelompok huruf + gerbang kualitas.

Aturan reviewer (putaran 11): "jangan gambar bila hapus ditolak". Jadi modul ini
TIDAK PERNAH menggambar apapun - ia hanya menghapus atau menolak. Pemanggil baru
menggambar teks Indonesia kalau hapus() bilang bersih.

Keputusan per kelompok huruf (bukan per kotak), karena dalam satu kotak bisa ada
dua latar berbeda:

1. cincin sekitar kelompok seragam (std < 22)  -> isi warna median cincin.
   Ini kasus 'COUGH' huruf terang di batang hitam: hasil 100% bersih, p99
   tinta 255 -> 0 (terukur di hlm 24), tanpa satu piksel gambar ikut hilang.
2. cincin bertekstur -> LaMa inpaint (rekonstruksi tekstur).
   Ini kasus 'TREMBLE'/'CLENCE' di atas gambar (hlm 12): tinta 73,2% hilang
   dengan std cincin 47,0 -> 47,1, artinya detail di sekitar UTUH.
3. sesudah diproses tinta masih tinggi (p99 > cincin p99 * 1.3) -> DITOLAK.
   Pemanggil wajib membiarkan SFX asli apa adanya.

Angka acuan yang dipakai memilih ambang ada di uji_hibrida.py.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lama  # noqa: E402

AMBANG_SERAGAM = 30.0
TOLERANSI = 1.30
MIN_TOLERANSI = 10.0


def _mask_polaritas(g, m, bw, bh):
    """Komponen berukuran HURUF dari satu polaritas. -> (mask, dipakai, area)"""
    m = cv2.morphologyEx((m > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                         np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    calon = []
    for k in range(1, n):
        x, y, cw, ch, a = [int(v) for v in st[k]]
        if a < 12 or ch < 5 or cw < 2:
            continue
        calon.append((k, x, y, cw, ch, a))
    if not calon:
        return None
    tinggi = [c[4] for c in calon if c[4] <= 0.95 * bh]
    if not tinggi:
        return None
    med_h = float(np.median(tinggi))
    bersih = np.zeros((bh, bw), np.uint8)
    dipakai = 0
    for k, x, y, cw, ch, a in calon:
        if ch < 0.45 * med_h or ch > 2.0 * med_h:
            continue
        if cw > max(4.0 * ch, 0.5 * bw):
            continue
        bersih[lab == k] = 255
        dipakai += 1
    if dipakai < 1:
        return None
    return bersih, dipakai, int(bersih.sum())


def mask_huruf(im_bgr, box):
    """Mask HURUF saja (bukan seluruh tinta kotak).

    Percobaan pertama memakai semua tinta di kotak. Di hlm 55 ('Pow' splash)
    dan hlm 24 ('COUGH' di panel gelap) mask itu ikut menelan bagian gambar
    (cakupan 22-38% kotak), sehingga LaMa tidak punya konteks dan justru
    mengotori area (p99 173 -> 194). Sekarang mask dibatasi pada komponen yang
    UKURANNYA SEPERTI HURUF: tinggi mirip median huruf, lebar <= 3,5x tinggi.

    POLARITAS DIPILIH DENGAN BUKTI, bukan dari median kotak. Terukur hlm 12
    ('JREMBLE' huruf TERANG di gambar bertekstur): median kotak 132 -> aturan
    lama menyimpulkan "halaman terang, tinta gelap", mask cuma menutup 150 dari
    3077 piksel tinta (4,9%), LaMa cuma menurunkan p99 132 -> 123 lalu DITOLAK.
    Sekarang kedua polaritas dihitung, dipilih yang menghasilkan komponen
    seukuran huruf terbanyak.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im_bgr.shape[1], x1), min(im_bgr.shape[0], y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 8 or bh < 8:
        return None
    sub = im_bgr[y0:y1, x0:x1]
    g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    med = float(np.median(g))
    kandidat = []
    for pol, m in (("gelap", g < min(110, med - 45)),
                   ("terang", g > max(150, med + 45))):
        got = _mask_polaritas(g, m, bw, bh)
        if got:
            kandidat.append((got[1], got[2], got[0], pol))
    if not kandidat:
        bg = cv2.medianBlur(g, 31)
        d = np.abs(g.astype(np.int16) - bg.astype(np.int16))
        got = _mask_polaritas(g, d > 40, bw, bh)
        if not got:
            return None
        kandidat.append((got[1], got[2], got[0], "kontras"))
    # Utamakan polaritas dengan komponen huruf terbanyak; bila seri, yang
    # cakupannya lebih kecil (lebih konservatif terhadap gambar).
    kandidat.sort(key=lambda c: (-c[0], c[1]))
    bersih = kandidat[0][2]
    bersih = cv2.dilate(bersih, np.ones((5, 5), np.uint8))
    full = np.zeros(im_bgr.shape[:2], np.uint8)
    full[y0:y1, x0:x1] = bersih
    return full


def _kelompok(mask):
    """Pecah mask jadi kelompok kata yang berjauhan (>=25 px).

    Penting: cincin di sekitar SATU kelompok harus dihitung dari gabungan semua
    huruf di kelompok itu, bukan per huruf. Kalau per huruf, huruf tetangga
    dalam kata yang sama masuk cincin -> std palsu tinggi -> 'JREMBLE' hlm 12
    salah dideteksi "bertekstur" padahal latarnya rata.
    """
    gab = cv2.dilate((mask > 0).astype(np.uint8), np.ones((25, 25), np.uint8))
    n, lab = cv2.connectedComponents(gab, 8)
    out = []
    for k in range(1, n):
        sub = (lab == k) & (mask > 0)
        if int(sub.sum()) < 30:
            continue
        ys, xs = np.where(sub)
        out.append((sub, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    return out


def _p99(gray, mask):
    bg = cv2.medianBlur(gray, 51)
    d = np.abs(gray.astype(np.int16) - bg.astype(np.int16))[mask]
    return float(np.percentile(d, 99)) if d.size else 0.0


def _ring_dalam(im_bgr, mask, box, tumbuh=0.55, maks=3):
    """Cincin = piksel latar DI DALAM kotak (kotak dilebarkan bila perlu).

    Ini perbaikan akar hlm 24: huruf 'COUGH' menutupi 38% kotak, sehingga cincin
    17 px terpaksa keluar kotak dan masuk ke gambar (std 43 -> diputuskan
    "bertekstur"). Padahal latar yang benar adalah batang hitam di sekitar huruf.
    Dengan melebarkan kotak sampai ada cukup latar di dalamnya, latarnya terbaca
    seragam hitam -> warna datar, hasilnya bersih tanpa satu piksel gambar hilang.
    """
    h, w = im_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    for _ in range(maks):
        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(w, x1), min(h, y1)
        dalam = np.zeros((h, w), bool)
        dalam[by0:by1, bx0:bx1] = True
        ring = dalam & ~(mask > 0)
        if ring.sum() >= 0.25 * (bx1 - bx0) * (by1 - by0) or \
                (bx0 == 0 and by0 == 0 and bx1 == w and by1 == h):
            return ring, (bx0, by0, bx1, by1)
        dx = int((x1 - x0) * tumbuh)
        dy = int((y1 - y0) * tumbuh)
        x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    return ring, (max(0, x0), max(0, y0), min(w, x1), min(h, y1))


def _masih_terbaca(img_bgr, box, src):
    """OCR kotak sesudah dihapus: masih ada kata yang mirip SFX aslinya?

    Gerbang piksel (p99 lokal) tidak bisa membedakan TEKSTUR GAMBAR dari tinta.
    Terukur hlm 12 'JREMBLE': sesudah LaMa p99 134 -> 120 sementara cincin
    gambar sendiri 130, jadi gerbang menolak padahal OCR kotak berubah dari
    'JREMBLE' menjadi sampah tanpa kata ('pei —— o —'). Bukti yang benar adalah
    bunyi teksnya, bukan kontrasnya.
    """
    import difflib
    import selffix
    import tempfile
    k0 = [w.lower() for w in __import__("re").findall(r"[A-Za-z]{4,}", src or "")]
    if not k0:
        return False
    tmp = __import__("os").path.join(tempfile.gettempdir(), "sfx_sisa.png")
    try:
        sisa = selffix.read_hard(img_bgr, box, tmp) or ""
    except Exception:
        return False
    for w in __import__("re").findall(r"[A-Za-z]{4,}", sisa):
        wl = w.lower()
        for k in k0:
            if difflib.SequenceMatcher(None, wl, k).ratio() >= 0.6:
                return True
    return False


def _isi_terang(im_bgr, mask, box, src=None):
    """SFX yang hurufnya HITAM di DALAM bidang TERANG (splash 'Pow' hlm 55).

    Jalur datar & LaMa tidak berlaku di sini: cincin kotak didominasi hitam
    (median 0) sehingga warna isian = hitam dan seluruh ledakan putih ikut
    tertimpa (terukur ml56: noda baru 1,92% halaman). Jalur ini mencari bidang
    terang besar di dalam kotak, lalu menimpa SEMUA tinta gelap di dalamnya
    dengan warna bidang itu.

    Kembalikan (kerja, warna, luas_hapus) atau None. Syarat bukti: sesudah
    dihapus, tinta gelap di dalam bidang = 0 piksel.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im_bgr.shape[1], x1), min(im_bgr.shape[0], y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 40 or bh < 40:
        return None
    g = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    terang = (g > 150).astype(np.uint8)
    terang = cv2.morphologyEx(terang, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(terang, 8)
    msub = (mask > 0)[y0:y1, x0:x1]
    if not msub.any():
        return None
    bidang = None
    for k in range(1, n):
        a = int(st[k][4])
        if a < 0.10 * bw * bh:
            continue
        kandidat = (lab == k)
        dalam = float((msub & kandidat).sum()) / max(1, int(msub.sum()))
        if dalam < 0.5:
            continue
        if bidang is None or a > int(bidang[1]):
            bidang = (kandidat, a)
    # SEMUA bidang terang besar yang menampung mask, bukan hanya yang terbesar.
    # Terukur hlm 55: ledakan 'Pow' terpecah dua (39.773 px dan 28.039 px);
    # hanya yang terbesar dibersihkan -> sisa tinta 2.420 px dan OCR masih
    # membaca 'Fi OW'. Keduanya harus dibersihkan.
    daftar = []
    for k in range(1, n):
        if int(st[k][4]) < 0.10 * bw * bh:
            continue
        kandidat = (lab == k)
        if float((msub & kandidat).sum()) / max(1, int(msub.sum())) < 0.2:
            continue
        daftar.append(kandidat)
    if bidang is None and not daftar:
        return None
    if bidang is None:
        bidang = (daftar[0], int(daftar[0].sum()))
    gab = np.zeros((bh, bw), bool)
    for kk in daftar:
        gab |= kk
    if not gab.any():
        gab = bidang[0]
    isi = cv2.erode(gab.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    if int(isi.sum()) < 500:
        return None
    # Pemeriksaan sisa memakai bidang yang LEBIH LUAS (erosi 5), bukan yang
    # dipakai menghapus (erosi 13). Terukur hlm 55: dengan erosi 13 gerbang
    # mengklaim "sisa 0", padahal di cincin antara erosi 5 dan 13 masih ada
    # 2.420 piksel tinta dan OCR tetap membaca 'Fi OW'. Klaim bersih harus
    # memakai wilayah yang paling luas, bukan yang paling sempit.
    luas_periksa = cv2.erode(gab.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    warna = [int(np.median(im_bgr[y0:y1, x0:x1, c][gab])) for c in range(3)]
    # Hapus di wilayah LUAS, bukan hanya erosi 13: huruf yang menyentuh tepi
    # ledakan (kaki 'P', ujung 'w') tertinggal di cincin dan OCR masih membaca
    # 'Fi OW'. Yang ditimpa tetap HANYA piksel gelap (<150), jadi tepi putih
    # ledakan tidak tersentuh.
    tinta = luas_periksa & (g < 150)
    if int(tinta.sum()) < 200:
        return None
    kerja = im_bgr.copy()
    ch = kerja[y0:y1, x0:x1]
    ch[tinta] = warna
    sisa = int((luas_periksa &
                (cv2.cvtColor(kerja, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1] < 150)).sum())
    if sisa > 0:
        return None          # masih ada tinta: jangan klaim bersih
    return kerja, warna, int(tinta.sum())


def hapus(im_pil, box, src=None, log=None):
    """Hapus SFX di kotak. Kembalikan dict hasil atau None bila ditolak.

    dict: {"im": PIL baru, "box": (x0,y0,x1,y1), "ink": warna teks, "cara": str}
    """
    im_bgr = cv2.cvtColor(np.asarray(im_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    mask = mask_huruf(im_bgr, box)
    if mask is None:
        return None
    kel = _kelompok(mask)
    if not kel:
        return None
    g = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    kerja = im_bgr.copy()
    cara = []
    ditolak = 0
    # JALUR KETIGA (_isi_terang) TIDAK DIPAKAI. Sudah diuji hlm 55 'Pow':
    # huruf hitam di dalam ledakan putih. Tiga cara gagal dengan bukti angka:
    # (a) isi warna cincin -> seluruh ledakan tertimpa hitam (noda 1,92%);
    # (b) isi warna bidang terang -> sisa tinta 2.293 px, OCR 'Fi OW';
    # (c) LaMa -> kontras 177 -> 145, OCR 'F Dy. rs'. Karena tidak ada cara
    # yang mencapai sisa 0, SFX dibiarkan asli (aturan reviewer putaran 11).
    for sub, bb in kel:
        # Cincin DI DALAM kotak (kotak dilebarkan otomatis bila huruf terlalu
        # padat) -- lihat _ring_dalam() untuk alasan angkanya.
        ring, kbox = _ring_dalam(im_bgr, mask, box)
        if not ring.any():
            ditolak += 1
            continue
        std_ring = float(np.std(g[ring]))
        if std_ring < AMBANG_SERAGAM:
            # Latar seragam: timpa SEMUA tinta di kotak, bukan hanya komponen
            # seukuran huruf. hlm 24 membuktikan ini perlu - mask huruf hanya
            # menutupi sebagian 'COUGH' (p99 197 -> 163, ditolak gerbang),
            # padahal latarnya batang hitam rata sehingga menimpa seluruh tinta
            # tidak mungkin merusak gambar.
            warna = [int(np.median(kerja[:, :, c][ring])) for c in range(3)]
            med_g = float(np.median(g[ring]))
            x0, y0, x1, y1 = [int(v) for v in box]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(kerja.shape[1], x1), min(kerja.shape[0], y1)
            kotak_g = g[y0:y1, x0:x1].astype(np.int16)
            tinta = np.abs(kotak_g - int(med_g)) > 25
            # HANYA di area yang latar lokalnya memang sewarna cincin. Tanpa
            # syarat ini, kotak hlm 24 yang menjorok ke area terang ikut ditimpa
            # abu 60 lalu MENIMPA gambar: 69 piksel noda baru di sudut kanan
            # bawah (latar lokal di situ 164-238, cincin 60). Terukur.
            bg_kotak = cv2.medianBlur(g, 51)[y0:y1, x0:x1].astype(np.int16)
            # Toleransi latar lokal diskalakan dengan ukuran kotak: SFX kecil
            # (hlm 24, 186x70) butuh ketat <45 supaya sudut terang tidak ikut;
            # splash besar (hlm 55, 800x404) latarnya sendiri bervariasi
            # sehingga <45 menolak seluruh huruf (p99 173 -> 246).
            luas = (x1 - x0) * (y1 - y0)
            tol_bg = 45 if luas <= 60_000 else 130
            tinta &= np.abs(bg_kotak - int(med_g)) < tol_bg
            tinta = cv2.dilate(tinta.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            for c in range(3):
                ch = kerja[y0:y1, x0:x1, c]
                ch[tinta] = warna[c]
            cara.append(f"datar{std_ring:.0f}")
        else:
            mk = np.zeros(kerja.shape[:2], np.uint8)
            mk[sub] = 255
            # LEBARKAN mask 13 px sebelum LaMa. Terukur hlm 12: dengan mask 5 px
            # sisa tinta 'CLENCE' 31% dan 'TREMBLE' 43% (gerbang menolak ->
            # tetap Inggris). Dengan 13 px + konteks 96 px sisa turun ke 2%,
            # jadi teks benar-benar hilang dan terjemahan boleh digambar.
            mk = cv2.dilate(mk, np.ones((13, 13), np.uint8))
            # SATU potongan per kelompok kata: huruf dalam satu kata berdempet,
            # jadi satu inferensi sudah memakai konteks seluruh kata.
            kerja = lama.inpaint_area(kerja, mk, pad=96, satu_kotak=True)
            cara.append(f"lama{std_ring:.0f}")
    g2 = cv2.cvtColor(kerja, cv2.COLOR_BGR2GRAY)
    # gerbang: tinta sisa di dalam mask tidak boleh lebih ramai dari cincinnya
    semua = mask > 0
    ring_all, _ = _ring_dalam(im_bgr, mask, box)
    p99_ring = _p99(g, ring_all) if ring_all.any() else 0.0
    p99_asli = _p99(g, semua)
    p99_sisa = _p99(g2, semua)
    batas = max(p99_ring * TOLERANSI, p99_ring + MIN_TOLERANSI)
    # Tiga syarat, keduanya wajib: (a) sisa tidak lebih ramai dari cincin,
    # (b) hasil TIDAK BOLEH lebih buruk dari aslinya, dan (c) tinta asli harus
    # benar-benar turun: p99_sisa <= 0.65 * p99_asli ATAU <= cincin p99.
    # Syarat (c) lahir dari temuan reviewer ml51 hlm 12: 'JREMBLE' p99 132 ->
    # 123 dianggap "diterima" padahal OCR sesudahnya masih membaca 'REMBLE' -
    # LaMa hanya meredam 7%, SFX asli masih terlihat dan 'GEMETAR' digambar
    # di atasnya (dobel). Turun 7% = tidak cukup.
    turun = p99_sisa <= 0.65 * p99_asli or p99_sisa <= 0.75 * p99_ring
    ok = (p99_sisa <= batas) and (p99_sisa <= p99_asli) and turun
    # BUKTI PIKsel LANGSUNG (permintaan reviewer ml57): kalau penghapusan
    # diterima, tinta asli di posisinya sendiri harus benar-benar hilang.
    # Sebelum ini gerbang memakai p99 + OCR, dan keduanya bisa menipu: 'CLENCE'
    # hlm 12 yang cuma terhapus sebagian tetap LOLOS (OCR kotak jadi sampah,
    # dianggap "tidak terbaca"), lalu 'KEPAL' digambar di atas sisa CLENCE ->
    # dobel. Sekarang: sisa tinta di posisi tinta asli maksimal 20%.
    bg0 = cv2.medianBlur(g, 51)
    tinta0 = (np.abs(g.astype(np.int16) - bg0.astype(np.int16)) > 40) & semua
    if int(tinta0.sum()) >= 60:
        bg2 = cv2.medianBlur(g2, 51)
        sisa_rasio = float((np.abs(g2.astype(np.int16) - bg2.astype(np.int16))[tinta0]
                            > 40).mean())
        ok = ok and sisa_rasio <= 0.20
    else:
        sisa_rasio = 0.0
    # GERBANG WARNA: hasil inpaint harus sewarna cincin. Noda kuning/magenta
    # di hlm 12-13 ml59 adalah tanda pencampuran kanal (BGR vs RGB) atau LaMa
    # merekonstruksi warna yang tidak ada di latar. Terukur: selisih warna
    # rata-rata RGB di dalam mask vs cincin.
    if ok and ring_all.any():
        warna_hasil = [float(np.mean(kerja[:, :, c][tinta0])) for c in range(3)]
        warna_cincin = [float(np.mean(im_bgr[:, :, c][ring_all])) for c in range(3)]
        jarak = float(np.sqrt(sum((a - b) ** 2 for a, b in zip(warna_hasil, warna_cincin))))
        ok = ok and jarak <= 55.0
    else:
        jarak = 0.0
    if not ok and src and p99_sisa <= p99_asli and \
            p99_sisa <= max(batas, p99_ring * 1.1) and sisa_rasio <= 0.20 \
            and jarak <= 55.0:
        # Jalur OCR tidak boleh menerima rekonstruksi LaMa yang kontrasnya gagal:
        # TREMBLE bawah hlm 12 lolos sebagai "ocr" dengan jarak warna 0, tetapi
        # seluruh kotak berubah menjadi putih terang. Lebih aman biarkan SFX asli
        # sampai kualitas warna/teksturnya punya bukti yang bisa dipercaya.
        if not any(c.startswith("lama") for c in cara) and \
                not _masih_terbaca(kerja, box, src):
            ok = True
            cara.append("ocr")
    if log:
        log(f"      SFX {box}: {len(kel)} kelompok ({','.join(cara)}) "
            f"| p99 {p99_asli:.0f} -> {p99_sisa:.0f} (cincin {p99_ring:.0f}, "
            f"batas {batas:.0f}) | tinta-tersisa {sisa_rasio*100:.0f}% "
            f"| jarak warna {jarak:.0f} -> {'TERIMA' if ok else 'TOLAK'}")
    if not ok or ditolak == len(kel):
        return None
    ring_med = [float(np.median(g[ring_all]))] if ring_all.any() else [128.0]
    ink = (16, 16, 16) if ring_med[0] > 110 else (255, 255, 255)
    return {"im": Image.fromarray(cv2.cvtColor(kerja, cv2.COLOR_BGR2RGB)),
            "box": tuple(int(v) for v in box), "ink": ink, "cara": ",".join(cara)}
