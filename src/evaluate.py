"""Evaluasi model terlatih: metrik CV dari set tersimpan + uji cepat perilaku model."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlutil

LAB = os.path.join(mlutil.ROOT, "data", "labels")


def _cv(name, kw):
    p = os.path.join(LAB, name + ".npz")
    if not os.path.exists(p):
        return None
    with np.load(p) as z:
        X, y = z["X"], z["y"]
    acc, folds = mlutil.cv_accuracy(X, y, k=5, **kw)
    return {"n": int(len(y)), "pos": int(y.sum()), "cv_acc": round(acc, 4),
            "folds": folds}


def main():
    rep = {}
    rep["bubble_clf"] = _cv("bubble_set", dict(l2=3e-3, lr=0.5, epochs=2500))
    rep["register_clf"] = _cv("register_set", dict(l2=1e-3, lr=0.5, epochs=1500))
    rep["rerank_clf"] = _cv("rerank_set", dict(l2=5e-3, lr=0.4, epochs=3000))

    print("== metrik cross-validation 5-fold (dihitung ulang dari set tersimpan) ==")
    for k, v in rep.items():
        if v is None:
            print(f"{k:14s} : (set tidak ada — latih dulu: python src/train.py)")
            continue
        print(f"{k:14s} : akurasi={v['cv_acc']:.4f} n={v['n']} positif={v['pos']} "
              f"fold={v['folds']}")

    rs = mlutil.load_model("register_clf")
    if rs is not None:
        print("\n== uji register_clf ==")
        cases = [("Anda harus segera pergi dari tempat ini.", 0),
                 ("Kamu harus buruan pergi dari sini.", 1),
                 ("Apakah kamu telah melihatnya?", 0),
                 ("Kamu udah liat itu belum?", 1),
                 ("Saya tidak dapat melakukan hal tersebut.", 0),
                 ("Aku nggak bisa ngelakuin itu.", 1)]
        ok = 0
        for t, want in cases:
            p = float(mlutil.predict_logreg(rs, [mlutil.text_features(t)])[0])
            got = 1 if p >= 0.5 else 0
            ok += got == want
            print(f"  p(santai)={p:.3f} harap={want} dapat={got} | {t}")
        print(f"  benar {ok}/{len(cases)}")

    rk = mlutil.load_model("rerank_clf")
    if rk is not None:
        import rerank
        print("\n== uji rerank_clf ==")
        src = "You don't have to do this alone."
        best, sc = rerank.pick(rk, src, ["Anda tidak perlu melakukan hal ini sendirian.",
                                        "Kamu nggak harus ngelakuin ini sendirian."])
        print(f"  pilihan: {best!r} (skor {sc:.3f})")
        print(f"  {'BENAR' if 'nggak' in best else 'SALAH'} memilih versi santai")

    bc = mlutil.load_model("bubble_clf")
    if bc is not None:
        p = os.path.join(LAB, "bubble_set.npz")
        if os.path.exists(p):
            with np.load(p) as z:
                X, y = z["X"], z["y"]
            ps = mlutil.predict_logreg(bc, X)
            print("\n== uji bubble_clf (ambang) ==")
            for th in (0.3, 0.5, 0.7):
                tp = int(((ps >= th) & (y > 0.5)).sum())
                fp = int(((ps >= th) & (y < 0.5)).sum())
                fn = int(((ps < th) & (y > 0.5)).sum())
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                print(f"  ambang {th}: precision={prec:.3f} recall={rec:.3f} (tp={tp} fp={fp} fn={fn})")

    with open(os.path.join(mlutil.MODELS, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("\nEVAL " + json.dumps({k: (v or {}).get("cv_acc") for k, v in rep.items()}))


if __name__ == "__main__":
    main()
