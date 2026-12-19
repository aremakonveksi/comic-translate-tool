---
name: perfect-translate-comic
description: Terjemahkan webtoon/komik Inggris ke Indonesia (gaya santai natural) lengkap jadi PDF per chapter — deteksi balon dengan classifier terlatih, OCR per balon, terjemah LLM dengan konteks cerita + glosarium, render teks rapi, dan penjahitan halaman yang tidak memotong gambar. Pakai skill ini kalau ada tugas menerjemahkan komik/webtoon/manhwa ke Bahasa Indonesia.
---

# Perfect Translate Comic (EN → ID)

Sistem ML + LLM untuk menerjemahkan webtoon menjadi PDF per chapter dengan teks Indonesia
yang **santai natural** dan **rapi menimpa balon aslinya**, tanpa memotong gambar antar halaman.

Lokasi sistem: `C:\Rpg\RPG Area\ANIME\Tempat Komik\Terjemahan Komik english ke indo\perfect translate machine learning`

## Kapan dipakai
- Ada folder berisi tile gambar chapter (hasil unduh dari situs komik), ingin jadi PDF terjemahan Indonesia.
- Perlu memperbaiki PDF lama yang terjemahannya kaku/baku, teksnya berantakan, atau halamannya terpotong.

## Prasyarat
- Windows, Python 3.11+ (teruji 3.14), `opencv-python`, `numpy`, `pillow`, `pymupdf`.
- Tesseract OCR di `C:\Program Files\Tesseract-OCR\tesseract.exe` (bahasa `eng`).
- API key Gemini di `config/api_key.txt` (atau env `GEMINI_API_KEY`). Key bisa dibuat di
  https://aistudio.google.com/apikey — model yang dipakai: `gemini-3.6-flash` (fallback otomatis ke model lain).

## Cara pakai (3 langkah)
```bash
cd "C:\Rpg\RPG Area\ANIME\Tempat Komik\Terjemahan Komik english ke indo\perfect translate machine learning"

# 0) sekali saja / kalau ada data baru: latih model
python src/train.py --tiles "<folder tile chapter>" --sample 232 --workers 8

# 1) jalankan satu chapter
python src/run.py \
  --src "<folder tile chapter>" \
  --out "<folder output>\Shotgun Boy - Ch.12.pdf" \
  --chapter 12 \
  --workers 8 \
  --ctx "ringkasan konteks cerita: tokoh, latar, nada"

# 2) cek hasil
python src/evaluate.py
python src/verify.py --work "<folder work>"     # angka before/after: teks Inggris hilang, art utuh
```

Kalau `engine.py`/gaya diperbaiki dan chapter lama ingin ikut membaik tanpa OCR ulang:
```bash
python src/polish_cache.py        # tulis ulang entri cache yang masih baku
```

Output akhir: PDF 1 file per chapter, nama `Judul - Ch.N.pdf`, 1 halaman PDF = 1 halaman webtoon
(bisa terdiri dari 1–9 tile yang disambung di sambungan bersih).

## Arsitektur pipeline (src/run.py)
1. `compose.py` — **jahit tile**: 800×1000 tile dari situs TIDAK punya overlap, jadi memotong tiap tile
   membuat gambar terbelah. `seam_is_clean()` mengukur simpangan baku baris tepi (ambang `TOL=12`);
   tile hanya disambung kalau sambungannya bersih, dan halaman baru dimulai hanya di sambungan bersih
   (maks tinggi 9000 px). Hasil terukur: potongan gambar 107/231 → 1/125.
2. `segment.py` — **deteksi balon**: mask piksel terang → connected components → 12 fitur
   (geometri + fotometri) → `bubble_clf` (logistic regression terlatih). Threshold 0.5.
3. `ocr.py` — **OCR per balon** (bukan per baris): crop → 2× LANCZOS → psm 6/4/11 → kata disusun
   mengikuti struktur baris Tesseract. Satu balon = satu unit terjemahan (ini yang membuat hasil
   tidak lagi berupa potongan kalimat).
4. `engine.py` — **terjemah**: Gemini dengan style guide + glosarium + konteks cerita, output JSON per id,
   cache `data/cache_translate.json`, validasi panjang/identik, pemetaan `baku_to_santai`, dan
   pass perbaikan gaya untuk hasil yang masih terdeteksi baku oleh `register_clf`.
5. `render.py` — **render rapi**: plat warna diambil dari median piksel balon, hanya dicat di dalam
   bentuk balon (lubang huruf ikut ditutup, art luar balon utuh), font seragam maks 32 px,
   auto-shrink + stroke tipis supaya teks selalu terbaca.
6. `run.py` — orkestrasi 5 tahap + cetak `RESULT ...` (pages, bubbles, coverage, drawn, baku_markers).

## Model ML (semua logistic regression numpy murni, tanpa torch/sklearn)
| Model | Fungsi | Data latih | Akurasi CV 5-fold |
|---|---|---|---|
| `models/bubble_clf.npz` | balon vs bukan balon | 539 region dari 232 tile (102 balon) — label lemah dari keterbacaan OCR | 0.9110 |
| `models/register_clf.npz` | santai vs baku | 195 kalimat (seed 45 pasangan + korpus lama) | 0.8308 |
| `models/rerank_clf.npz` | pilih kandidat terjemahan terbaik | 855 pasangan (distilasi rubrik) | 0.9427 |

Metrik lengkap: `models/metrics.json` + `models/*.json`. Latih ulang: `python src/train.py`.
`src/evaluate.py` menampilkan metrik tersimpan tanpa perlu latih ulang.
Ambang `bubble_clf` 0,5 dipilih karena precision 0,732 / recall 0,900 (lebih seimbang daripada 0,7).

## Bukti empiris (chapter 1, 126 halaman)
`python src/verify.py` membandingkan halaman sebelum/sesudah render dengan OCR ulang:
- stopword Inggris 186 → 6 (-96,8%), penanda Indonesia 0 → 170
- piksel berubah di luar area balon 0,4255% dari 173.408.759 px (art tidak terganggu)

## Konfigurasi
- `config/style_guide.md` — aturan gaya santai natural (aku/kamu, nggak/udah/gimana, larangan kata baku).
- `config/glossary.json` — `terms` (istilah wajib konsisten) + `baku_to_santai` (pemetaan pasca-terjemah).
- `config/api_key.txt` — API key Gemini (jangan di-commit/ disebar).
- `data/cache_translate.json` — translation memory; hapus entri kalau ingin terjemahan ulang.

## Tips & troubleshooting
- **Teks balon tidak tergantikan**: cek `bubble_clf` — jalankan `python src/train.py` dengan tile chapter tsb.
- **Hasil masih baku**: tambah pasangan baku→santai di `config/style_guide.md` atau `baku_to_santai`, lalu
  hapus cache untuk teks itu.
- **API 503/429**: engine otomatis pindah model + retry; kalau semua gagal, cek kuota key.
- **Halaman sangat tinggi** (9000 px) itu sengaja: memilih menunggu sambungan bersih daripada memotong gambar.
- Jangan menjalankan beberapa `run.py` sekaligus pada folder `work` yang sama (file sementara bentrok).
