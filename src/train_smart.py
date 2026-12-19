"""Latih lapisan cerdas: name_clf (deteksi nama) + garbled_clf (deteksi sumber rusak).

Data:
- korpus pasangan EN->ID dari data/work_ch*/translations.json dan _work chapter terakhir
- leksikon kata Inggris nyata dari korpus itu sendiri (bukan kamus tebakan)
- augmentasi korupsi OCR sintetis untuk kelas "sumber rusak"

Algoritma yang dibandingkan (semua murni numpy):
CART, Random Forest, GBDT, k-NN, Gaussian NB, Logistic Regression, dan Stacking.
Pemenang per tugas disimpan ke models/smart_<tugas>.json + laporan smart_metrics.json.
"""
import glob
import json
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cart  # noqa: E402
import ensemble  # noqa: E402
import smart  # noqa: E402

ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
OUT_ROOT = (r"C:\Rpg\RPG Area\ANIME\Tempat Komik\Terjemahan Komik english ke indo"
            r"\shotgun boy")

CHAR_NAMES = {"GYUHWAN", "MIRA", "SEONGBIN", "SANGGWON", "CHANHYEOK",
              "HAN", "KIM", "SUJIN", "LEE", "HAYEONG"}


def load_pairs():
    paths = glob.glob(os.path.join(ROOT, "data", "work_ch*", "translations.json"))
    paths.append(os.path.join(OUT_ROOT, "_work", "translations.json"))
    rows, seen = [], set()
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            data = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for r in data:
            key = (r["src"].strip(), r.get("dst", "").strip())
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
    return rows


def build_roster(rows):
    """Daftar nama kanon: token yang DIPERTAHANKAN apa adanya di hasil terjemahan.

    Bukti ini lebih kuat daripada tebakan kamus: kalau nama Korea tetap utuh di
    keluaran Indonesia lintas chapter, itu memang nama tokoh/tempat cerita.
    """
    cnt, lvl = {}, {}
    for r in rows:
        dst = r.get("dst") or ""
        for w in set(re.findall(r"[A-Za-z][A-Za-z'-]+", r["src"])):
            if len(w) < 3 or not w[:1].isupper():
                continue
            lv = smart.en_level(w)
            if lv >= 2:
                continue
            if not re.search(r"\b" + re.escape(w) + r"\b", dst, re.I):
                continue
            key = w.upper()
            if re.search(r"(.{2,4})\1+", key.lower()):   # tawa/teriakan: HAHAHA, PUHAHAHA
                continue
            cnt[key] = cnt.get(key, 0) + 1
            lvl[key] = lv
    roster = {k: v for k, v in cnt.items() if lvl[k] == 0 or v >= 2}
    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, "roster.json"), "w", encoding="utf-8") as f:
        json.dump(roster, f, ensure_ascii=False, indent=0)
    return roster


def build_lexicon(rows):
    """Kosakata: corpus chapter + dua daftar kata Inggris (umum 10k, lengkap 370k)."""
    cnt = {}
    for r in rows:
        for tok in re.findall(r"[A-Za-z][A-Za-z'-]{1,}", r["src"]):
            k = tok.lower()
            cnt[k] = cnt.get(k, 0) + 1
    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, "lexicon.json"), "w", encoding="utf-8") as f:
        json.dump(cnt, f, ensure_ascii=False, indent=0)
    for src, dst in (("en10k.txt", "en_common.txt"), ("en_all.txt", "en_all.txt")):
        p = os.path.join(ROOT, "data", "dict", src)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                words = [w.strip().lower() for w in f if w.strip()]
            with open(os.path.join(MODELS, dst), "w", encoding="utf-8") as f:
                f.write("\n".join(words))
    return cnt


# --------------------------------------------------------------- augmentasi
def corrupt(s, rs):
    """Tiru salah baca OCR: hapus/sisip/tukar huruf, pecah kata, buang vokal."""
    chars = list(s)
    for _ in range(rs.randint(1, 4)):
        op = rs.choice(["del", "ins", "swap", "split", "dropv", "junk"])
        if not chars:
            break
        i = rs.randrange(len(chars))
        if op == "del":
            chars[i] = ""
        elif op == "ins":
            chars[i] = chars[i] + rs.choice("ilrnm|/\\")
        elif op == "swap" and i + 1 < len(chars):
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif op == "split" and chars[i] == " ":
            chars[i] = " " + rs.choice(["l", "I", "1", "-"])
        elif op == "dropv" and chars[i] in "aeiouAEIOU":
            chars[i] = ""
        elif op == "junk":
            chars[i] = chars[i] + rs.choice(["<", "|", "~", "^"])
    out = "".join(chars)
    return re.sub(r"\s{2,}", " ", out).strip()


def looks_noisy(s):
    toks = [t for t in re.findall(r"[A-Za-z][A-Za-z'-]*", s)]
    if not toks:
        return False
    novowel = sum(1 for t in toks if not re.search(r"[aeiouAEIOU]", t))
    weird = sum(1 for ch in s if ch in smart.NOISE_CHARS)
    return (novowel >= 1 and novowel / len(toks) > 0.25) or weird >= 1 or bool(re.search(r"[A-Za-z]\d|\d[A-Za-z]", s))


# ------------------------------------------------------------------ dataset
def garbled_dataset(rows):
    rs = random.Random(11)
    clean = [r["src"] for r in rows if r.get("dst") and not looks_noisy(r["src"])]
    X, y = [], []
    for s in clean:
        X.append(smart.garbled_features(s)); y.append(0)
    for s in clean:                      # satu varian korupsi per kalimat bersih
        X.append(smart.garbled_features(corrupt(s, rs))); y.append(1)
    for r in rows:                       # contoh nyata yang memang rusak
        if r["src"] and looks_noisy(r["src"]):
            X.append(smart.garbled_features(r["src"])); y.append(1)
    return np.array(X), np.array(y)


def name_dataset(rows, lex):
    X, y = [], []
    chap_freq = {}
    for r in rows:
        for w in re.findall(r"[A-Za-z][A-Za-z'-]+", r["src"]):
            chap_freq[w] = chap_freq.get(w, 0) + 1
    for r in rows:
        toks = r["src"].split()
        for i, tk in enumerate(toks):
            w = re.sub(r"[^A-Za-z'-]", "", tk)
            if len(w) < 3 or not w[:1].isupper():
                continue
            low = w.lower()
            dst = r.get("dst", "") or ""
            preserved = bool(re.search(r"\b" + re.escape(w) + r"\b", dst, re.I))
            feat = smart.name_features(w, toks, i, chap_freq.get(w, 0), lex.get(low, 0))
            lvl = smart.en_level(w)
            if w.upper() in CHAR_NAMES:
                X.append(feat); y.append(1)                     # label pasti
            elif lvl >= 2:
                X.append(feat); y.append(0)                     # kata Inggris umum
            elif lvl == 0 and preserved:
                X.append(feat); y.append(1)                     # nama yang memang dipertahankan
    return np.array(X), np.array(y)


# ------------------------------------------------------------------ evaluasi
def models_for(n_feat):
    """Pabrik model (dipanggil ulang tiap fold supaya tidak ada kebocoran state)."""
    return {
        "CART": lambda: ensemble.factory("tree", max_depth=5, min_leaf=6),
        "RandomForest": lambda: ensemble.factory("forest", n_trees=60, max_depth=6,
                                                 min_leaf=4),
        "GBDT": lambda: ensemble.factory("gbdt", n_estimators=60, lr=0.2,
                                         max_depth=3),
        "KNN": lambda: ensemble.factory("knn", k=7),
        "GaussianNB": lambda: ensemble.factory("nb"),
        "LogReg": lambda: ensemble.factory("logreg"),
    }


def cv_eval(base_factories, X, y, k=5, seed=7):
    n = len(y)
    idx = np.random.RandomState(seed).permutation(n)
    acc = {name: [] for name in base_factories}
    acc["Stacking"] = []
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        for name, mk in base_factories.items():
            m = mk().fit(X[tr], y[tr])
            p = (m.predict_proba(X[te]) >= 0.5).astype(int)
            acc[name].append(float((p == y[te]).mean()))
        st = ensemble.Stacking([mk() for mk in base_factories.values()], folds=4).fit(X[tr], y[tr])
        p = (st.predict_proba(X[te]) >= 0.5).astype(int)
        acc["Stacking"].append(float((p == y[te]).mean()))
    return {k2: (float(np.mean(v)) if v else None, [round(x, 3) for x in v])
            for k2, v in acc.items()}


def to_dict(m):
    """Serialisasi seragam semua model (dibaca smart._rebuild)."""
    if isinstance(m, cart.CART):
        return {"algo": "CART",
                "params": {"max_depth": m.max_depth, "min_leaf": m.min_leaf,
                           "bins": m.bins},
                "state": m.to_dict()["tree"]}
    if isinstance(m, ensemble.RandomForest):
        return {"algo": "RandomForest",
                "params": {"n_trees": m.n_trees, "max_depth": m.max_depth,
                           "min_leaf": m.min_leaf, "bins": m.bins,
                           "sub_feat": m.sub_feat, "seed": m.seed},
                "state": {"trees": [t.to_dict()["tree"] for t in m.trees],
                          "cols": [c.tolist() for c in m.cols]}}
    if isinstance(m, ensemble.GBDT):
        return {"algo": "GBDT",
                "params": {"n_estimators": m.n_estimators, "lr": m.lr,
                           "max_depth": m.max_depth, "min_leaf": m.min_leaf,
                           "bins": m.bins},
                "state": {"base": m.base, "trees": [t.root for t in m.trees]}}
    if isinstance(m, ensemble.KNN):
        return {"algo": "KNN", "params": {"k": m.k, "metric": m.metric},
                "state": {"X": m.X.tolist(), "y": m.y.tolist(),
                          "mu": m.mu.tolist(), "sd": m.sd.tolist(),
                          "Zn": m.Zn.tolist()}}
    if isinstance(m, ensemble.GaussianNB):
        return {"algo": "GaussianNB", "params": {},
                "state": {"mu": m.mu.tolist(), "var": m.var.tolist(),
                          "prior": m.prior.tolist()}}
    if isinstance(m, ensemble.LogReg):
        return {"algo": "LogReg", "params": {"l2": m.l2, "lr": m.lr,
                                             "epochs": m.epochs},
                "state": {"mu": m.mu.tolist(), "sd": m.sd.tolist(),
                          "w": m.w.tolist()}}
    if isinstance(m, ensemble.Stacking):
        return {"algo": "Stacking", "params": {"folds": m.folds},
                "state": {"bases": [to_dict(b) for b in m.fitted],
                          "meta": {"mu": m.meta.mu.tolist(),
                                   "sd": m.meta.sd.tolist(),
                                   "w": m.meta.w.tolist()}}}
    raise TypeError(type(m))


def save_model(path, m, feat_names, cv):
    d = to_dict(m)
    d["fitur"] = feat_names
    d["cv"] = cv
    os.makedirs(MODELS, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    return path


def run_task(name, X, y, feat_names):
    print(f"\n=== tugas: {name}  n={len(y)} positif={int(y.sum())} fitur={X.shape[1]}")
    facs = models_for(X.shape[1])
    res = cv_eval(facs, X, y)
    for m, (acc, folds) in sorted(res.items(), key=lambda kv: -(kv[1][0] or 0)):
        print(f"  {m:14s} CV acc={acc:.4f} folds={folds}")
    best = max((k for k in res if res[k][0] is not None), key=lambda k: res[k][0])
    print(f"  -> pemenang: {best}")
    path = os.path.join(MODELS, f"smart_{name}.json")
    if best == "Stacking":
        model = ensemble.Stacking([mk() for mk in facs.values()], folds=5).fit(X, y)
    else:
        model = facs[best]().fit(X, y)
    save_model(path, model, feat_names, {k2: v[0] for k2, v in res.items()})
    return {"n": int(len(y)), "pos": int(y.sum()), "fitur": feat_names,
            "cv": {k2: v[0] for k2, v in res.items()}, "pemenang": best,
            "model": os.path.basename(path)}


def main():
    rows = load_pairs()
    print(f"pasangan latih: {len(rows)}")
    lex = build_lexicon(rows)
    print(f"leksikon: {len(lex)} kata (dipakai sebagai bukti kata nyata)")
    roster = build_roster(rows)
    print(f"roster nama kanon: {len(roster)} -> {sorted(roster)[:12]}")

    Xg, yg = garbled_dataset(rows)
    Xn, yn = name_dataset(rows, lex)
    print(f"dataset garbled {Xg.shape} positif={int(yg.sum())}")
    print(f"dataset nama    {Xn.shape} positif={int(yn.sum())}")

    rep = {"dibuat": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
           "korpus_pasangan": len(rows), "leksikon": len(lex)}
    rep["garbled"] = run_task("garbled", Xg, yg, smart.GARBLED_FEATS)
    rep["name"] = run_task("name", Xn, yn, smart.NAME_FEATS)

    with open(os.path.join(MODELS, "smart_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    # gerbang kewajaran: model tersimpan harus memisahkan kalimat bersih vs rusak
    for task in ("garbled", "name"):
        smart._models.pop(task, None)
    clean = ["SEONGBIN?", "MIRA! MIRA!", "I TOLD YOU TO STAY HERE.", "WHAT IS THIS?",
             "WHERE ARE YOU GOING?", "FINE. ACCEPT MY FATE.", "DON'T KILL"]
    broken = ["scho0l lS a pl4ce wh3re |", "thE gYuhwAn w4s HER3", "1T wAs A D4RK N1GHT"]
    sc = [smart.garbled_score(t) for t in clean]
    sb = [smart.garbled_score(t) for t in broken]
    print("\ngerbang deteksi sumber rusak:")
    print("  bersih  max=%.3f  " % max(sc) + " ".join("%.2f" % v for v in sc))
    print("  rusak   min=%.3f  " % min(sb) + " ".join("%.2f" % v for v in sb))
    nm = smart.find_names(clean + ["GYUHWAN!", "HAN HWANG.", "CARNBY KIM."])
    print("  nama terdeteksi:", sorted(nm))
    print("\nlaporan: models/smart_metrics.json")


if __name__ == "__main__":
    main()
