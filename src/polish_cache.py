"""Rapikan ulang isi translation memory: entri yang masih memakai penanda baku ditulis ulang santai.

Dipakai setelah engine.py diperbaiki, supaya chapter lama ikut bersih tanpa OCR ulang:
    python src/polish_cache.py            # perbaiki semua entri baku
    python src/polish_cache.py --dry      # hanya tampilkan mana yang akan diperbaiki
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine
import mlutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()

    path = os.path.join(mlutil.ROOT, "data", "cache_translate.json")
    with open(path, encoding="utf-8") as f:
        c = json.load(f)

    todo = [(k, v) for k, v in c.items() if mlutil.marker_counts(v)[0] > 0]
    nb_tot = sum(mlutil.marker_counts(v)[0] for _, v in todo)
    print(f"entri cache={len(c)} entri baku={len(todo)} penanda baku={nb_tot}")
    for _, v in todo:
        print(f"  - {v}")
    if args.dry or not todo:
        return

    fixed = 0
    for i in range(0, len(todo), args.batch):
        part = todo[i:i + args.batch]
        items = [{"id": j + 1, "text": v} for j, (_, v) in enumerate(part)]
        try:
            data, model, _ = engine._call_json(
                engine._prompt(items, "Ini hasil terjemahan yang masih terlalu baku. "
                                      "Tulis ulang lebih santai, makna tetap sama.")
                .replace("Inggris -> Indonesia", "Indonesia -> Indonesia (perhalus gaya)"),
                temperature=0.4)
        except Exception as e:
            print("  gagal:", str(e)[:120])
            continue
        for row in data if isinstance(data, list) else []:
            try:
                j = int(row.get("id")) - 1
                s = str(row.get("text", "")).strip()
                if not s or j < 0 or j >= len(part):
                    continue
                k = part[j][0]
                if mlutil.marker_counts(s)[0] < mlutil.marker_counts(c[k])[0]:
                    c[k] = engine._apply_glossary(s)
                    fixed += 1
            except Exception:
                continue
        print(f"  [{i + len(part)}/{len(todo)}] via {model} total diperbaiki={fixed}")
        time.sleep(0.5)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=1)
    sisa = sum(mlutil.marker_counts(v)[0] for v in c.values())
    print(f"POLISH fixed={fixed} sisa_penanda_baku={sisa}")


if __name__ == "__main__":
    main()
