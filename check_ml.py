"""Uji lapisan cerdas pada teks chapter nyata (tanpa unduh apa pun).

Pemakaian:
    python -I check_ml.py            # hanya audit deteksi (cepat, tanpa API)
    python -I check_ml.py --full     # + jalankan translate_items (pakai API)

Yang diperiksa: nama terlindungi, deteksi sumber rusak, unit yang dibiarkan,
dan (kalau --full) hasil terjemahan + audit alur.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import engine  # noqa: E402
import smart   # noqa: E402
import corrupt  # noqa: E402

OUT = (r"C:\Rpg\RPG Area\ANIME\Tempat Komik\Terjemahan Komik english ke indo"
       r"\shotgun boy\_work\translations.json")


def main():
    rows = json.load(open(OUT, encoding="utf-8"))
    items = [{"id": i, "text": r["src"]} for i, r in enumerate(rows) if r.get("src")]
    print(f"unit uji: {len(items)} (dari {OUT})\n")

    names = smart.find_names([it["text"] for it in items])
    print(f"nama dilindungi ({len(names)}): {sorted(names)}")

    print("\ndeteksi sumber rusak (skor >= 0.6 divonis rusak):")
    flagged = 0
    for it in items:
        r = corrupt.detect(it["text"])
        if r["score"] >= 0.5:
            tag = "RUSAK" if r["score"] >= 0.6 else "batas"
            print(f"  {r['score']:.3f} {tag:5s} {r['signals']}  {it['text'][:60]}")
            flagged += r["score"] >= 0.6
    print(f"  total divonis rusak: {flagged}/{len(items)}")

    print("\nunit yang dibiarkan apa adanya (_passthrough):")
    pt = [it["text"] for it in items if engine._passthrough(it["text"])]
    for t in pt:
        print(f"  {t}")
    print(f"  total: {len(pt)}")

    if "--full" not in sys.argv:
        print("\n(selesai audit deteksi; tambahkan --full untuk uji terjemahan)")
        return

    print("\nmenjalankan translate_items ...")
    tr = engine.translate_items(items)
    issues = smart.review_units(items, tr, names)
    empty = [it["id"] for it in items if not tr.get(it["id"])]
    print(f"\nhasil: {len(items) - len(empty)}/{len(items)} unit terisi "
          f"({100 * (len(items) - len(empty)) / len(items):.1f}%)")
    print(f"audit alur: {len(issues)} unit perlu perhatian")
    for i in issues[:10]:
        print(f"  id={i['id']} {i['reason']}")

    lost = []
    for it in items:
        dst = tr.get(it["id"], "")
        for n in names:
            import re
            if re.search(r"\b" + re.escape(n) + r"\b", it["text"], re.I) and \
               not re.search(r"\b" + re.escape(n) + r"\b", dst, re.I):
                lost.append((n, it["text"][:40]))
    print(f"nama hilang di hasil: {len(lost)}")
    for n, s in lost[:10]:
        print(f"  {n} <- {s}")

    if empty:
        print("\nunit kosong:")
        for it in items:
            if not tr.get(it["id"]):
                print(f"  id={it['id']} {it['text'][:70]}")

    out = {"nama": sorted(names),
           "pasangan": [{"src": it["text"], "dst": tr.get(it["id"], "")}
                        for it in items]}
    p = os.path.join(HERE, "data", "test_smart.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nhasil uji ditulis: {p}")


if __name__ == "__main__":
    main()
