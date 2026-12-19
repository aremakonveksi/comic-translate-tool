"""Inpainting generatif (LaMa ONNX) untuk menghapus teks di atas GAMBAR.

Kenapa perlu: metode klasik (blok warna / TELEA) terbukti gagal di SFX yang
menempel pada gambar - blok warna jadi tambalan, TELEA "luntur" (detail turun
44-74% area). LaMa merekonstruksi tekstur dari konteks sekitarnya.

Catatan model: lama_fp32.onnx (Carve/LaMa-ONNX) MENGUNCI input 512x512 untuk
kedua tensor (image & mask), jadi setiap gambar dipad ke persegi dengan
replicate lalu diskalakan 512. Karena itu jangan mengecilkan seluruh halaman
tinggi (800x3000) - pakai inpaint_area() yang memotong sekitar mask dulu.

Pakai:
    import lama
    out = lama.inpaint_area(img_bgr, mask_u8)   # mask 255 di area yang dibuang
"""
import os

import cv2
import numpy as np

_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "models", "lama_fp32.onnx")
_sess = None
SIZE = 512


def tersedia():
    return os.path.exists(_MODEL) and os.path.getsize(_MODEL) > 10_000_000


def _session():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        _sess = ort.InferenceSession(_MODEL, so, providers=["CPUExecutionProvider"])
    return _sess


def _jalan(img_bgr, mask_u8):
    """Jalankan LaMa pada potongan apa pun -> potongan BGR ukuran sama."""
    h, w = img_bgr.shape[:2]
    s = max(h, w)
    pt, pl = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(img_bgr, pt, s - h - pt, pl, s - w - pl,
                             cv2.BORDER_REPLICATE)
    m = cv2.copyMakeBorder(mask_u8, pt, s - h - pt, pl, s - w - pl,
                           cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    m = (m > 127).astype(np.float32)
    x = img[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None]   # RGB 0-255
    sess = _session()
    args = {}
    for inp in sess.get_inputs():
        args[inp.name] = m[None, None] if "mask" in inp.name.lower() else x
    out = np.asarray(sess.run(None, args)[0])[0]
    out = np.transpose(out, (1, 2, 0))
    if out.max() <= 1.5:
        out = out * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)[:, :, ::-1]
    out = cv2.resize(out, (s, s), interpolation=cv2.INTER_CUBIC)
    return out[pt:pt + h, pl:pl + w]


def inpaint(img_bgr, mask_u8):
    """Inpaint seluruh gambar. Untuk halaman tinggi pakai inpaint_area()."""
    if not tersedia():
        raise RuntimeError("model LaMa tidak ada di models/lama_fp32.onnx")
    hasil = _jalan(img_bgr, mask_u8)
    alfa = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (5, 5), 0)[:, :, None]
    return (hasil * alfa + img_bgr * (1 - alfa)).astype(np.uint8)


def inpaint_area(img_bgr, mask_u8, pad=48, satu_kotak=False):
    """Inpaint hanya potongan di sekitar mask, lalu tempel balik.

    pad: ruang konteks di sekeliling mask (px).
    satu_kotak: satu potongan untuk semua mask (default). Kalau False, tiap
    kelompok mask terpisah diproses sendiri - lebih lambat tapi detail lebih
    tajam bila mask tersebar jauh.
    """
    if not tersedia():
        raise RuntimeError("model LaMa tidak ada di models/lama_fp32.onnx")
    ys, xs = np.where(mask_u8 > 0)
    if len(ys) == 0:
        return img_bgr.copy()
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    if satu_kotak:
        kotak = [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]
    else:
        n, lab, st, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), 8)
        # st = [x, y, w, h, area] -> jadikan (x0, y0, x1, y1)
        kotak = [(int(st[k][0]), int(st[k][1]),
                  int(st[k][0]) + int(st[k][2]), int(st[k][1]) + int(st[k][3]))
                 for k in range(1, n) if st[k][4] > 0]
    for (bx0, by0, bx1, by1) in kotak:
        y0, y1 = max(0, by0 - pad), min(h, by1 + pad)
        x0, x1 = max(0, bx0 - pad), min(w, bx1 + pad)
        crop = out[y0:y1, x0:x1]
        mcrop = mask_u8[y0:y1, x0:x1]
        if not (mcrop > 0).any():
            continue
        hasil = _jalan(crop, mcrop)
        alfa = cv2.GaussianBlur((mcrop > 0).astype(np.float32), (5, 5), 0)[:, :, None]
        out[y0:y1, x0:x1] = (hasil * alfa + crop * (1 - alfa)).astype(np.uint8)
    return out
