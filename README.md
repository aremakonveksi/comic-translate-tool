# comic-translate-tool

Alat penerjemah komik/webtoon Inggris → Indonesia: deteksi & skoring balon (ML), OCR per balon,
terjemahan LLM dengan konteks cerita + glosarium, render teks rapi di dalam balon, penjahitan tile
tanpa memotong gambar, dan pembentukan PDF per chapter.

Ini kumpulan alat dan kode pengembangan, bukan hasil terjemahan. **Hasil terjemahan tidak disimpan
di repo ini** (lihat `.gitignore`).

## Isi
```
SKILL.md                 cara pakai lengkap untuk agent AI
src/                     pipeline + model ML
  run.py                 orkestrator: jahit -> OCR -> terjemah -> render -> PDF
  segment.py             deteksi & skoring balon (bubble_clf)
  ocr.py                 OCR per balon (Tesseract)
  engine.py              mesin terjemah (konteks, glosarium, cache, perbaikan gaya)
  render.py              render teks di dalam bentuk balon
  sfx_pass.py            deteksi SFX
  sfx_erase.py           penghapusan SFX bergerbang (warna, sisa tinta, penurunan tinta)
  lama.py                inpainting LaMa (ONNX)
  compose.py             jahit tile di sambungan bersih
  rerank.py              pemeringkat kandidat terjemahan
  mlutil.py              logistic regression numpy + hashing fitur teks
  train.py, evaluate.py  latih & evaluasi model
  verify.py              bukti empiris before/after
  polish_cache.py        tulis ulang cache terjemahan tanpa OCR ulang
config/                  gaya bahasa, glosarium, SFX manual (TANPA kunci API)
models/                  model kecil (.npz/.json) + metrik + leksikon
data/labels/             set latih (seed & *_set.npz)
data/dict/               kamus Inggris
data/corpus/             korpus pasangan lama
tools/                   skrip bantu latih/tuning glyph
```

## Yang TIDAK ikut di repo
- `config/api_key.txt` (kunci API) - sediakan sendiri lewat env `GEMINI_API_KEY` atau file lokal.
- `models/lama_fp32.onnx` (~208 MB) dan bobot besar lain.
- Semua hasil: PDF chapter, gambar render, work dir, crop, cache terjemahan.

## Prasyarat
Windows/Python 3.11+ (teruji 3.14), `opencv-python`, `numpy`, `pillow`, `pymupdf`,
Tesseract OCR, serta kunci API Gemini untuk tahap terjemahan.

## Lisensi dan hak cipta
Belum ada berkas lisensi. Sebelum repo dianggap publik-final, pemilik repo perlu memutuskan
lisensi (mis. MIT) dan memastikan isi `data/` serta `models/` memang boleh dipublikasikan.
