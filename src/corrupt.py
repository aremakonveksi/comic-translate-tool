"""Detektor khusus teks sumber rusak (salah baca OCR) — algoritma tersendiri.

Bukan aturan tempelan: ada model yang dilatih dan diukur.

1. CharTrigramLM  : model bahasa karakter orde-3 + backoff (Katz-style), dilatih dari
                    120k kata Inggris. Kata rusak punya log-prob karakter jauh di
                    bawah wajar ("scho0l" -> "schol", "gYuhwAn" -> "gyuhwan").
2. ClusterLM      : sebaran gugus konsonan (maximal consonant run) dari kamus.
                    "GYUHWAN" wajar, "kngrts" tidak wajar.
3. SignalDFA      : automaton 5 sinyal fisik — angka nyasar, simbol aneh, kapital
                    campur di tengah kata, kata tanpa vokal, sisa satu huruf.
4. Klasifikasi    : CART / RandomForest / GBDT / GaussianNB / LogReg / Stacking
                    dilatih dari kata kamus (negatif) vs kata yang sengaja dirusak
                    seperti OCR (positif) + nama palsu sebagai negatif sulit.
                    Pemenang F1 disimpan ke models/corrupt_detector.json.

Level unit (satu balon) = agregasi token: skor unit = skor token terburuk, naik
sedikit kalau banyak token rusak sekaligus. Satu kata rusak di kalimat bersih
tetap tertangkap, sementara nama tokoh tidak.

Jalankan:  python src/corrupt.py
"""
import glob
import json
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS, "corrupt_detector.json")
METRICS_PATH = os.path.join(MODELS, "corrupt_metrics.json")

sys.path.insert(0, HERE)
import cart      # noqa: E402
import ensemble  # noqa: E402

NOISE = set("<>|_~^`={}[]")
# token harus menangkap angka juga: "w4s" / "HER3" adalah bukti kerusakan,
# kalau angkanya dipotong tokennya berubah jadi kata bersih ("HER") dan bukti hilang.
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’_-]*")
VOWELS = set("aeiou")


# ------------------------------------------------------- 1. char trigram LM
class CharTrigramLM:
    """Model bahasa karakter orde-3 dengan backoff trigram -> bigram -> unigram."""

    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.tri, self.bi, self.uni, self.ctx = {}, {}, {}, {}
        self.total = 0
        self.mu, self.sd = 0.0, 1.0

    def fit(self, words):
        for w in words:
            s = "^" + w.lower() + "$"
            for i in range(2, len(s)):
                a, b, c = s[i - 2], s[i - 1], s[i]
                self.tri[a + b + c] = self.tri.get(a + b + c, 0) + 1
                self.ctx[a + b] = self.ctx.get(a + b, 0) + 1
                self.bi[b + c] = self.bi.get(b + c, 0) + 1
                self.uni[c] = self.uni.get(c, 0) + 1
                self.total += 1
        return self

    def _p(self, a, b, c):
        al, v = self.alpha, 27.0
        n3, d3 = self.tri.get(a + b + c, 0), self.ctx.get(a + b, 0)
        if n3 and d3:
            return (n3 + al) / (d3 + al * v)
        n2, d2 = self.bi.get(b + c, 0), self.uni.get(b, 0)
        if n2 and d2:
            return 0.6 * (n2 + al) / (d2 + al * v)
        n1 = self.uni.get(c, 0)
        return 0.4 * (n1 + al) / (self.total + al * v)

    def score(self, token):
        """Rata-rata log-prob per karakter; makin negatif = makin tidak wajar."""
        s = "^" + token.lower() + "$"
        if len(s) < 4:
            return -4.0
        if len(s) < 5:
            return -3.0
        vals = [np.log(max(1e-12, self._p(s[i - 2], s[i - 1], s[i])))
                for i in range(2, len(s))]
        return float(np.mean(vals))

    def to_dict(self):
        return {"alpha": self.alpha, "tri": self.tri, "ctx": self.ctx,
                "bi": self.bi, "uni": self.uni, "total": self.total,
                "mu": self.mu, "sd": self.sd}

    @classmethod
    def from_dict(cls, d):
        lm = cls(d.get("alpha", 0.4))
        lm.tri, lm.ctx = d["tri"], d["ctx"]
        lm.bi, lm.uni = d["bi"], d["uni"]
        lm.total, lm.mu, lm.sd = d["total"], d["mu"], d["sd"]
        return lm


# ---------------------------------------------------------- 2. cluster model
class ClusterLM:
    """Sebaran gugus konsonan dari kamus; deretan konsonan mustahil = rusak."""

    def __init__(self):
        self.cnt, self.tot = {}, 1
        self.mu, self.sd = 0.0, 1.0

    def fit(self, words):
        for w in words:
            for run in re.findall(r"[bcdfghjklmnpqrstvwxyz]+", w.lower()):
                self.cnt[run] = self.cnt.get(run, 0) + 1
        self.tot = sum(self.cnt.values()) or 1
        return self

    def score(self, token):
        runs = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", token.lower())
        if not runs:
            return -1.0
        return float(np.mean([np.log((self.cnt.get(r, 0) + 0.5) / self.tot)
                              for r in runs]))

    def to_dict(self):
        return {"cnt": self.cnt, "tot": self.tot, "mu": self.mu, "sd": self.sd}

    @classmethod
    def from_dict(cls, d):
        cl = cls()
        cl.cnt, cl.tot, cl.mu, cl.sd = d["cnt"], d["tot"], d["mu"], d["sd"]
        return cl


# ------------------------------------------------------------- 3. sinyal DFA
SIGNAL_NAMES = ["angka_nyasar", "simbol_aneh", "kapital_campur", "tanpa_vokal",
                "sisa_satu_huruf"]


def signal_dfa(token, raw=None):
    """Lima sinyal fisik kerusakan OCR. raw = bentuk asli (angka/simbol ikut dinilai)."""
    t = raw if raw is not None else token
    letters = re.sub(r"[^A-Za-z]", "", token)
    flat = re.sub(r"\s", "", t)
    return [
        1 if re.search(r"[A-Za-z]\d|\d[A-Za-z]", flat) else 0,
        1 if any(c in NOISE for c in t) else 0,
        1 if re.search(r"[a-z][A-Z]", letters) else 0,
        1 if len(letters) >= 2 and not (set(letters.lower()) & VOWELS) else 0,
        1 if len(letters) == 1 else 0,
    ]


CONTR = {"dont", "cant", "wont", "isnt", "arent", "wasnt", "werent", "didnt",
         "doesnt", "couldnt", "wouldnt", "shouldnt", "havent", "hasnt", "hadnt",
         "youre", "youve", "youll", "youd", "hes", "shes", "its", "theyre",
         "theyve", "theyll", "weve", "were", "ive", "im", "thats", "whats",
         "hows", "whos", "lets", "aint", "gonna", "wanna", "gotta"}


def shape_flags(raw):
    """Bentuk tipografi komik yang SAH: teriakan, kontraksi, gagap, nama.

    Sinyal fisik (``signal_dfa``) sengaja tidak memakai ini karena bentuk-bentuk
    ini bukan kerusakan. Fitur ini memberi model bukti bahwa token yang "aneh"
    secara statistik (AAHHHH, YOU'RE, P-PLEASE) justru normal di komik.
    """
    letters = re.sub(r"[^A-Za-z]", "", raw)
    low = raw.lower()
    ulang = 1 if re.search(r"(.)\1{2,}", letters) else 0        # AAHHHH, NOOO
    kontraksi = 0
    if "'" in raw or "’" in raw:
        base = re.sub(r"[^a-z]", "", low)
        if base in CONTR or re.search(r"'[a-z]{1,2}$", low):
            kontraksi = 1
    gagap = 0
    m = re.match(r"^([A-Za-z]{1,2})-([A-Za-z]{2,})$", raw)      # P-PLEASE, N-NO
    if m and m.group(2).upper().startswith(m.group(1).upper()):
        gagap = 1
    return [ulang, kontraksi, gagap]


SHAPE_NAMES = ["teriakan", "kontraksi", "gagap"]

FEATS = (["char_lm", "cluster_lm"] + SIGNAL_NAMES + SHAPE_NAMES
         + ["rasio_vokal", "panjang", "kamus"])

_VOCAB = None
_ROSTER = None


def roster():
    """Nama kanon cerita: nama tokoh bukan kerusakan OCR, jadi tidak ikut divonis."""
    global _ROSTER
    if _ROSTER is None:
        try:
            with open(os.path.join(MODELS, "roster.json"), encoding="utf-8") as f:
                _ROSTER = {k.upper() for k in json.load(f)}
        except Exception:
            _ROSTER = set()
    return _ROSTER


def vocab():
    """Kamus kata Inggris (bukti terkuat bahwa token itu *bukan* hasil salah baca)."""
    global _VOCAB
    if _VOCAB is None:
        p = os.path.join(MODELS, "corrupt_vocab.json")
        try:
            with open(p, encoding="utf-8") as f:
                _VOCAB = set(json.load(f))
        except Exception:
            _VOCAB = set()
    return _VOCAB


def token_features(lm, cl, tok, raw=None):
    letters = re.sub(r"[^A-Za-z]", "", tok)
    if not letters:
        return None
    cs = (lm.score(letters) - lm.mu) / (lm.sd or 1.0)
    ks = (cl.score(letters) - cl.mu) / (cl.sd or 1.0)
    vowels = sum(c.lower() in VOWELS for c in letters)
    return ([cs, ks] + signal_dfa(tok, raw) + shape_flags(raw or tok) + [
        vowels / max(1, len(letters)), min(len(letters), 15) / 15.0,
        1.0 if letters.lower() in vocab() else 0.0])


def _set_norms(lm, cl, words):
    ls = [lm.score(w) for w in words]
    cs = [cl.score(w) for w in words]
    lm.mu, lm.sd = float(np.mean(ls)), float(np.std(ls)) or 1.0
    cl.mu, cl.sd = float(np.mean(cs)), float(np.std(cs)) or 1.0
    return lm.mu, lm.sd, cl.mu, cl.sd


# ------------------------------------------------------ data latih sintetis
DIGIT = {"o": "0", "l": "1", "i": "1", "e": "3", "s": "5", "a": "4", "t": "7",
         "g": "9", "b": "8"}
SYL = ["GYU", "HWAN", "SEONG", "BIN", "MIRA", "CHAN", "HYEOK", "SANG", "GWON",
       "JAE", "HO", "MIN", "SU", "JIN", "HAN", "KWANG", "YOUNG", "SHIN", "KYUNG",
       "DO", "YUN", "TAE", "JUN", "HEE", "SOO", "BUM", "SEO", "CARN", "BY"]


def corrupt_word(w, rs, hard=True):
    """Tiru salah baca OCR: huruf hilang/tertukar, angka masuk, simbol nyasar."""
    chars = list(w)
    ops = ["del", "swap", "digit", "junk", "dropv", "dup", "case", "shift"]
    for _ in range(rs.randint(1, 3 if hard else 2)):
        if not chars:
            break
        i = rs.randrange(len(chars))
        op = rs.choice(ops)
        if op == "del":
            chars[i] = ""
        elif op == "swap" and i + 1 < len(chars):
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif op == "digit" and chars[i].isalpha():
            chars[i] = DIGIT.get(chars[i].lower(), "4")
        elif op == "junk":
            chars[i] = chars[i] + rs.choice("|<>~^_")
        elif op == "dropv" and chars[i].lower() in VOWELS:
            chars[i] = ""
        elif op == "dup":
            chars[i] = chars[i] * 2
        elif op == "case":
            chars[i] = chars[i].swapcase()
        elif op == "shift" and len(chars) > 3:
            j = rs.randrange(len(chars))
            chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def name_like(rs, roster):
    """Nama palsu bergaya Korea/Inggris — negatif sulit supaya nama tidak divonis rusak."""
    if roster and rs.random() < 0.5:
        return str(rs.choice(list(roster)))
    return "".join(rs.choice(SYL) for _ in range(rs.randint(1, 3)))


SHOUTS = ["AAHHHH", "AAARGH", "NOOO", "HMMM", "HAHAHA", "GRRR", "UGH", "SHHH",
          "AAAAH", "OOHH", "HEHEHE", "WAAAH", "DAMN", "GASP", "EH", "OHH"]
STUTTERS = ["P-PLEASE", "N-NO", "I-IT", "Y-YOU", "W-WHAT", "S-STOP", "T-THAT",
            "D-DON'T", "I-IM"]
CONTRACTIONS = ["DON'T", "CAN'T", "WON'T", "ISN'T", "AREN'T", "DIDN'T", "COULDN'T",
                "YOU'RE", "YOU'VE", "I'LL", "I'M", "HE'S", "SHE'S", "IT'S",
                "THAT'S", "WHAT'S", "WE'VE", "THEY'RE", "LET'S", "I'VE"]


def build_dataset(rs, words, roster, n_clean=4000, real_lines=None):
    """Negatif = kata kamus + bentuk sah komik + token nyata chapter.

    Token nyata dari chapter (yang tidak punya sinyal fisik sama sekali) dipakai
    sebagai negatif sulit: teks komik asli penuh huruf kapital, teriakan,
    kontraksi, dan nama — persis yang dulu salah divonis oleh model sintetis.
    """
    pos, neg = [], []
    pool = [w.upper() for w in words if w.isalpha() and 4 <= len(w) <= 12]
    rs.shuffle(pool)
    for w in pool[:n_clean]:
        neg.append(w)
        pos.append(corrupt_word(w, rs, hard=True))
        if rs.random() < 0.4:                       # varian lebih ringan
            pos.append(corrupt_word(w, rs, hard=False))
    for _ in range(max(300, n_clean // 3)):
        nm = name_like(rs, roster)
        neg.append(nm)
        if rs.random() < 0.5:                       # nama pun bisa salah baca
            pos.append(corrupt_word(nm, rs))

    shapes = SHOUTS + STUTTERS + CONTRACTIONS
    for w in shapes:
        neg.append(w)
        if rs.random() < 0.7:                       # versi rusak dari bentuk yang sama
            pos.append(corrupt_word(w, rs, hard=True))

    # negatif dari teks chapter nyata: hanya token tanpa sinyal fisik
    seen = set()
    if real_lines:
        for line in real_lines:
            for tok in WORD.findall(line or ""):
                letters = re.sub(r"[^A-Za-z]", "", tok)
                if len(letters) < 2 or tok.upper() in seen:
                    continue
                if any(signal_dfa(tok, tok)):
                    continue
                seen.add(tok.upper())
                neg.append(tok)
                if rs.random() < 0.25:
                    pos.append(corrupt_word(tok, rs, hard=False))
    return pos, neg


# --------------------------------------------------------- serialisasi model
def describe(m):
    """Format seragam {algo, params, state} — dibaca rebuild()."""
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
    if isinstance(m, ensemble.GaussianNB):
        return {"algo": "GaussianNB", "params": {},
                "state": {"mu": m.mu.tolist(), "var": m.var.tolist(),
                          "prior": m.prior.tolist()}}
    if isinstance(m, ensemble.LogReg):
        return {"algo": "LogReg",
                "params": {"l2": m.l2, "lr": m.lr, "epochs": m.epochs},
                "state": {"mu": m.mu.tolist(), "sd": m.sd.tolist(),
                          "w": m.w.tolist()}}
    if isinstance(m, ensemble.Stacking):
        return {"algo": "Stacking", "params": {"folds": m.folds},
                "state": {"bases": [describe(b) for b in m.fitted],
                          "meta": {"mu": m.meta.mu.tolist(),
                                   "sd": m.meta.sd.tolist(),
                                   "w": m.meta.w.tolist()}}}
    raise TypeError(type(m))


def rebuild(d):
    algo, st, par = d["algo"], d.get("state", {}), d.get("params", {})
    if algo == "CART":
        return cart.CART.from_dict(dict(par, tree=st))
    if algo == "RandomForest":
        m = ensemble.RandomForest(**par)
        m.trees = [cart.CART.from_dict({"tree": t}) for t in st["trees"]]
        m.cols = [np.asarray(c, int) for c in st["cols"]]
        return m
    if algo == "GBDT":
        m = ensemble.GBDT(**par)
        m.base, m.trees = st["base"], []
        for root in st["trees"]:
            t = ensemble._RegTree()
            t.root = root
            m.trees.append(t)
        return m
    if algo == "GaussianNB":
        m = ensemble.GaussianNB()
        m.mu = np.asarray(st["mu"], float)
        m.var = np.asarray(st["var"], float)
        m.prior = np.asarray(st["prior"], float)
        return m
    if algo == "LogReg":
        m = ensemble.LogReg(**par)
        m.mu = np.asarray(st["mu"], float)
        m.sd = np.asarray(st["sd"], float)
        m.w = np.asarray(st["w"], float)
        return m
    if algo == "Stacking":
        m = ensemble.Stacking([])
        m.fitted = [rebuild(b) for b in st["bases"]]
        m.meta = ensemble.LogReg()
        m.meta.mu = np.asarray(st["meta"]["mu"], float)
        m.meta.sd = np.asarray(st["meta"]["sd"], float)
        m.meta.w = np.asarray(st["meta"]["w"], float)
        return m
    raise ValueError(algo)


# ------------------------------------------------------------------- latihan
def _facs():
    return {
        "CART": lambda: ensemble.factory("tree", max_depth=6, min_leaf=8),
        "RandomForest": lambda: ensemble.factory("forest", n_trees=40, max_depth=7,
                                                 min_leaf=4),
        "GBDT": lambda: ensemble.factory("gbdt", n_estimators=50, lr=0.2,
                                         max_depth=3),
        "GaussianNB": lambda: ensemble.factory("nb"),
        "LogReg": lambda: ensemble.factory("logreg"),
    }


def train(verbose=True):
    global _VOCAB
    os.makedirs(MODELS, exist_ok=True)
    common, allw = [], []
    for fn, box in (("en_all.txt", allw), ("en_common.txt", common)):
        p = os.path.join(MODELS, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                box += [w.strip().lower() for w in f if w.strip()]
    # Pakai SELURUH kamus (10k umum + 370k lengkap). Dulu hanya tiap kata ke-3
    # yang diambil sehingga DISPOSED/BRAINLESS dianggap "bukan kata" (kamus=0)
    # dan model memvonisnya rusak. Ukuran set 380k tidak masalah untuk lookup.
    words = sorted(set(common) | set(allw))
    if not words:
        raise SystemExit("kamus Inggris tidak ditemukan di models/en_all.txt")
    with open(os.path.join(MODELS, "corrupt_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(words, f)
    _VOCAB = set(words)
    roster = {}
    rp = os.path.join(MODELS, "roster.json")
    if os.path.exists(rp):
        roster = json.load(open(rp, encoding="utf-8"))

    # Negatif nyata: baris sumber dari chapter yang sudah diterjemahkan.
    real_lines = []
    for pat in ("data/work_ch*/translations.json",):
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            try:
                real_lines += [r["src"] for r in json.load(open(p, encoding="utf-8"))
                               if r.get("src")]
            except Exception:
                pass
    try:                                   # chapter yang sedang dikerjakan
        p = os.path.join(os.path.dirname(ROOT), "shotgun boy", "_work",
                         "translations.json")
        if os.path.exists(p):
            real_lines += [r["src"] for r in json.load(open(p, encoding="utf-8"))
                           if r.get("src")]
    except Exception:
        pass

    # Nama yang ditemukan model nama ikut dilindungi (SHINYEONG belum ada di roster).
    try:
        import smart
        found = smart.find_names(real_lines)
        baru = {n: roster.get(n, 1) for n in found if n not in roster}
        if baru:
            roster.update(baru)
            with open(rp, "w", encoding="utf-8") as f:
                json.dump(roster, f, ensure_ascii=False, indent=0)
            if verbose:
                print(f"roster diperluas: {sorted(baru)}")
    except Exception as e:
        if verbose:
            print(f"(roster tidak diperluas: {e})")

    if verbose:
        print(f"melatih model bahasa karakter dari {len(words)} kata ...")
        print(f"baris nyata untuk negatif: {len(real_lines)}")
    lm = CharTrigramLM().fit(words)
    cl = ClusterLM().fit(words)
    _set_norms(lm, cl, words[:20000])

    rs = random.Random(7)
    pos, neg = build_dataset(rs, list(words), roster, real_lines=real_lines)
    X, y = [], []
    for w in neg:
        f = token_features(lm, cl, w)
        if f:
            X.append(f); y.append(0)
    for w in pos:
        f = token_features(lm, cl, w)
        if f:
            X.append(f); y.append(1)
    X, y = np.array(X, float), np.array(y, float)
    if verbose:
        print(f"dataset token {X.shape} negatif={int((y == 0).sum())} "
              f"positif={int((y == 1).sum())}")

    idx = np.random.RandomState(3).permutation(len(y))
    cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    facs = _facs()
    res, best = {}, None
    for name, mk in facs.items():
        m = mk().fit(X[tr], y[tr])
        p = (m.predict_proba(X[te]) >= 0.5).astype(int)
        tp = int(((p == 1) & (y[te] == 1)).sum())
        fp = int(((p == 1) & (y[te] == 0)).sum())
        fn = int(((p == 0) & (y[te] == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        res[name] = {"acc": round(float((p == y[te]).mean()), 4),
                     "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(f1, 4), "fp": fp, "fn": fn}
        if verbose:
            print(f"  {name:13s} acc={res[name]['acc']:.4f} P={prec:.4f} "
                  f"R={rec:.4f} F1={f1:.4f}  fp={fp} fn={fn}")
        if best is None or res[name]["f1"] > res[best]["f1"]:
            best = name

    model = facs[best]().fit(X, y)
    out = {"algo_terbaik": best, "fitur": FEATS, "hasil": res,
           "n": int(len(y)), "lm": lm.to_dict(), "cluster": cl.to_dict(),
           "model": describe(model)}
    with open(MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"dibuat": __import__("datetime").datetime.now().isoformat(
            timespec="seconds"), "pemenang": best, "hasil": res,
            "n_token": int(len(y))}, f, indent=2)
    return out


# ------------------------------------------------------------------ pemakaian
_D = None


def detector():
    global _D
    if _D is None:
        with open(MODEL_PATH, encoding="utf-8") as f:
            d = json.load(f)
        _D = {"lm": CharTrigramLM.from_dict(d["lm"]),
              "cluster": ClusterLM.from_dict(d["cluster"]),
              "model": rebuild(d["model"]),
              "algo": d["model"]["algo"]}
    return _D


def token_scores(text):
    """[(token, skor 0..1, sinyal aktif)] untuk tiap kata yang panjangnya >= 2."""
    d = detector()
    out = []
    for raw in WORD.findall(text or ""):
        if len(raw) < 2 or not re.search(r"[A-Za-z]", raw):
            continue
        if re.sub(r"[^A-Za-z]", "", raw).upper() in roster():
            continue                                    # nama tokoh, bukan kerusakan
        f = token_features(d["lm"], d["cluster"], raw, raw)
        if f is None:
            continue
        sig = signal_dfa(raw, raw)
        # Teriakan (AAHHHH), gagap (P-PLEASE), kontraksi (DON'T) memang "aneh"
        # secara statistik tapi sah di komik. Kalau TIDAK ada satu pun sinyal
        # fisik, tidak ada bukti kerusakan -> token tidak boleh jadi bukti.
        if not any(sig) and any(shape_flags(raw)):
            continue
        p = float(np.asarray(d["model"].predict_proba([f])).ravel()[0])
        out.append((raw, p,
                    [n for n, v in zip(SIGNAL_NAMES, sig) if v]))
    return out


def detect(text, thr=0.6):
    """Audit satu unit: skor, token terburuk, sinyal aktif."""
    ts = token_scores(text)
    if not ts:
        return {"score": 0.0, "tokens": [], "signals": [], "n_flag": 0}
    worst = max(ts, key=lambda x: x[1])
    flagged = [t for t in ts if t[1] >= thr]
    sig = sorted({s for _, p, ss in flagged for s in ss})
    score = min(0.995, worst[1] + 0.08 * (len(flagged) - 1)) if flagged else worst[1]
    return {"score": round(float(score), 3), "n_flag": len(flagged),
            "tokens": [(t, round(p, 3)) for t, p, _ in
                       sorted(ts, key=lambda x: -x[1])[:3]],
            "signals": sig}


PROBE_CLEAN = ["FINE. ACCEPT MY FATE.", "SEONGBIN?", "MIRA! MIRA!",
               "I TOLD YOU TO STAY HERE.", "WHAT IS THIS?", "GYUHWAN",
               "CARNBY KIM.", "WE HAVE A VISITOR FROM ABROAD.", "HAN HWANG.",
               "DON'T KILL", "HE'S DEAD.", "THANK YOU, SIR."]
PROBE_BROKEN = ["scho0l lS a pl4ce wh3re |", "thE gYuhwAn w4s HER3",
                "1T wAs A D4RK N1GHT", "w4s HER3", "hE w4s st|ll al1ve",
                "wh3re 1s th3 g1rl", "SH1NYE0NG K4NG"]


def self_test(verbose=True, thr=0.6):
    """Uji terarah: kalimat bersih tidak boleh divonis, kalimat rusak harus kena."""
    c = [(t, detect(t)) for t in PROBE_CLEAN]
    b = [(t, detect(t)) for t in PROBE_BROKEN]
    if verbose:
        print("\nuji terarah detektor kerusakan:")
        print("  BERSIH (harus < %.1f):" % thr)
        for t, r in c:
            top = r["tokens"][0] if r["tokens"] else ("-", 0)
            print(f"    {r['score']:.3f} {'LOLOS' if r['score'] < thr else 'SALAH!'}  "
                  f"{t:36s} terburuk={top[0]}:{top[1]:.2f}")
        print("  RUSAK (harus >= %.1f):" % thr)
        for t, r in b:
            print(f"    {r['score']:.3f} {'KENA' if r['score'] >= thr else 'LUPUT!'}  "
                  f"{t}  {r['signals']}")
    tp = sum(1 for _, r in b if r["score"] >= thr)
    fp = sum(1 for _, r in c if r["score"] >= thr)
    return {"bersih_total": len(c), "salah_vonis": fp, "rusak_total": len(b),
            "tertangkap": tp,
            "akurasi_unit": round((len(c) - fp + tp) / (len(c) + len(b)), 4)}


def main():
    out = train()
    print(f"\npemenang F1: {out['algo_terbaik']}  data token: {out['n']}")
    st = self_test()
    print(f"\nringkas: {st['bersih_total'] - st['salah_vonis']}/{st['bersih_total']} "
          f"bersih aman, {st['tertangkap']}/{st['rusak_total']} rusak tertangkap, "
          f"akurasi unit={st['akurasi_unit']}")
    print(f"model  : {MODEL_PATH}")
    print(f"metrik : {METRICS_PATH}")


if __name__ == "__main__":
    main()
