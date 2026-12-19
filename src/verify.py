"""Verifikasi empiris hasil render: teks Inggris hilang, teks Indonesia masuk, art luar balon utuh."""
import argparse
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlutil
import ocr
import segment

EN = set("the you that and this was were are is of with for have has not what who why how "
         "don't can't won't i'm it's he's she's they're there here your my our his her their "
         "get out now just like look come back go all one two will would could should".split())
ID = set("nggak gak udah aku kamu kita kalian banget gimana kenapa itu ini yang dan dengan "
         "untuk dari tidak cuma tapi kayak emang aja deh sih kok dong nih sama juga ada apa "
         "mau bisa harus pergi sini sana mereka dia aku".split())


def _words(text):
    return re.findall(r"[a-zA-Z']+", (text or "").lower())


def _job(args):
    idx, comp, rend = args
    a = cv2.imread(comp)
    b = cv2.imread(rend)
    if a is None or b is None:
        return idx, None
    t_a = ocr.ocr_lines(a, tmp=f"{rend}.ta.png")
    t_b = ocr.ocr_lines(b, tmp=f"{rend}.tb.png")
    wa = _words(" ".join(l["text"] for l in t_a))
    wb = _words(" ".join(l["text"] for l in t_b))
    en_a = sum(1 for w in wa if w in EN)
    en_b = sum(1 for w in wb if w in EN)
    id_a = sum(1 for w in wa if w in ID)
    id_b = sum(1 for w in wb if w in ID)
    # art di luar balon harus sama persis
    regs = segment.detect(a)
    keep = np.ones(a.shape[:2], bool)
    for r in regs:
        x0, y0, x1, y1 = r["box"]
        m = cv2.dilate(r["mask"], np.ones((9, 9), np.uint8))
        keep[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] &= ~m.astype(bool)
    diff = int((np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(axis=2)[keep] > 24).sum())
    total = int(keep.sum())
    return idx, {"en_a": en_a, "en_b": en_b, "id_a": id_a, "id_b": id_b,
                 "words_a": len(wa), "words_b": len(wb), "bubbles": len(regs),
                 "art_diff": diff, "art_px": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(mlutil.ROOT, "data", "work_ch1"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    comps = sorted(glob.glob(os.path.join(args.work, "composed", "*.jpg")))
    rends = sorted(glob.glob(os.path.join(args.work, "rendered", "*.jpg")))
    jobs = [(i, c, r) for i, (c, r) in enumerate(zip(comps, rends))]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, d in ex.map(_job, jobs):
            if d:
                rows.append(d)
    tot = {k: sum(r[k] for r in rows) for k in rows[0]}
    nb = tot["bubbles"]
    art_ratio = tot["art_diff"] / max(1, tot["art_px"])
    en_drop = 100 * (1 - tot["en_b"] / max(1, tot["en_a"]))
    print(f"halaman={len(rows)} balon={nb}")
    print(f"kata Inggris (stopword): sebelum={tot['en_a']} sesudah={tot['en_b']} turun={en_drop:.1f}%")
    print(f"kata Indonesia        : sebelum={tot['id_a']} sesudah={tot['id_b']} naik="
          f"{100*(tot['id_b']/max(1,tot['id_a'])-1):.0f}%")
    print(f"piksel berubah di luar balon: {tot['art_diff']}/{tot['art_px']} ({100*art_ratio:.4f}%)")
    print(f"VERIFY pages={len(rows)} bubbles={nb} en_before={tot['en_a']} en_after={tot['en_b']} "
          f"id_before={tot['id_a']} id_after={tot['id_b']} art_changed_pct={100*art_ratio:.4f}")

    # contoh gaya terjemahan dari cache
    import json
    try:
        with open(os.path.join(mlutil.ROOT, "data", "cache_translate.json"), encoding="utf-8") as f:
            c = json.load(f)
        vals = [v for v in c.values() if len(v.split()) >= 4][:12]
        print("\ncontoh hasil terjemahan:")
        for v in vals:
            b, s = mlutil.marker_counts(v)
            print(f"  [baku={b} santai={s}] {v}")
        bb = sum(mlutil.marker_counts(v)[0] for v in c.values())
        print(f"total entri cache={len(c)} penanda baku={bb}")
    except Exception as e:
        print("cache tidak terbaca:", e)


if __name__ == "__main__":
    main()
