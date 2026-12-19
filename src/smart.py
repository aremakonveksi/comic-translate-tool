"""Lapisan "cerdas": deteksi nama tokoh + deteksi teks sumber rusak (OCR), plus koreksi.

Dua model ensemble (lihat ensemble.py) dilatih dari korpus chapter yang sudah ada:
- name_clf   : token ini nama orang/tempat?  -> nama dilindungi, tidak diterjemahkan
- garbled_clf: baris ini hasil OCR rusak?    -> sumber direkonstruksi dulu, baru diterjemah

Selain itu ada review_units(): menandai unit yang perlu dikoreksi alur percakapannya
(nama hilang, hasil kosong, hasil tidak nyambung) supaya engine bisa memperbaiki.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cart  # noqa: E402
import ensemble  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
LEX_PATH = os.path.join(MODELS, "lexicon.json")

VOCATIVE = {"HI", "HEY", "OH", "HELLO", "YO", "THANKS", "SORRY", "OK", "OKAY",
            "MISS", "MR", "MRS", "MS", "CAPTAIN", "SIR", "MA'AM", "GOOD"}
NOISE_CHARS = set("<>|_~^`@#$%&*/\\{}[]=+")

_lex = None
_models = {}


# ------------------------------------------------------------------ lexicon
def lexicon():
    """Kata Inggris yang benar-benar muncul di korpus (bukan tebakan kamus)."""
    global _lex
    if _lex is None:
        try:
            with open(LEX_PATH, encoding="utf-8") as f:
                _lex = json.load(f)
        except Exception:
            _lex = {}
    return _lex


def known(word):
    return lexicon().get(word.lower(), 0) >= 2


_low = None
_en = None


def _load_sets():
    """Kosakata Inggris dua tingkat: umum (10k) dan lengkap (370k kata)."""
    global _en
    if _en is None:
        common, allw = set(), set()
        for name, target in (("en_common.txt", common), ("en_all.txt", allw)):
            p = os.path.join(MODELS, name)
            try:
                with open(p, encoding="utf-8") as f:
                    target.update(w.strip().lower() for w in f if w.strip())
            except Exception:
                pass
        _en = (common, allw)
    return _en


def en_level(word):
    """2 = kata Inggris umum, 1 = kata Inggris langka, 0 = bukan kata Inggris (nama?)."""
    common, allw = _load_sets()
    w = word.lower()
    if w in common:
        return 2
    if w in allw:
        return 1
    return 0


def lower_freq(word):
    return 0


def is_english_word(word):
    """Kata umum berbahasa Inggris (bukan nama tokoh)."""
    return en_level(word) >= 2


# ------------------------------------------------- perbaikan kata hasil OCR
# Kontraksi/fungsi yang bentuk apostrofnya sering hilang atau salah huruf di
# balon komik ("PLL" = I'LL, "ITS" = IT'S, "DONT" = DON'T). Bentuk tanpa
# apostrof dipakai supaya cukup dibandingkan jarak-1.
_CONTRACTIONS = [
    "i'll", "i'm", "i've", "i'd", "it's", "that's", "what's", "there's",
    "here's", "who's", "how's", "let's", "he's", "she's", "you're", "you've",
    "we're", "they're", "don't", "can't", "won't", "didn't", "doesn't",
    "isn't", "aren't", "wasn't", "weren't", "couldn't", "wouldn't",
    "shouldn't", "haven't", "hasn't", "hadn't", "gonna", "wanna", "gotta",
]


def _squash(w):
    return re.sub(r"[^a-z]", "", w.lower())


def _edit1(a, b):
    """True kalau a dan b berbeda tepat satu huruf (sisip/hapus/ganti/tukar)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        dif = [i for i in range(la) if a[i] != b[i]]
        if len(dif) == 1:
            return True
        if len(dif) == 2 and dif[1] == dif[0] + 1 and a[dif[0]] == b[dif[1]] \
                and a[dif[1]] == b[dif[0]]:
            return True
        return False
    s, l = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(s) and s[i] == l[i]:
        i += 1
    return s[i:] == l[i + 1:]


def contraction_like(word):
    """Kata rusak ringan yang bentuk aslinya kontraksi Inggris (bukan nama)."""
    w = _squash(word)
    if not (2 <= len(w) <= 8):
        return False
    ros = roster()
    if word.upper() in ros:
        return False
    for c in _CONTRACTIONS:
        k = _squash(c)
        if _edit1(w, k) and (len(w) >= 3 or len(k) >= 3):
            return True
    return False


_REPAIR_CACHE = {}


def repair_word(word):
    """Kata tak dikenal yang meleset satu huruf dari kata Inggris umum -> bentuk benar."""
    low = word.lower()
    if low in _REPAIR_CACHE:
        return _REPAIR_CACHE[low]
    fix = None
    if len(low) < 5:
        # token pendek: hanya dua pola yang cukup pasti, dan hanya pada teks
        # kapital (balon komik). Selain itu risikonya terlalu besar (KID -> I'D).
        if len(low) >= 3 and low.isalpha() and word.isupper() and en_level(low) == 0:
            for c in _CONTRACTIONS:
                sq, sc = _squash(low), _squash(c)
                if sq == sc:                                   # DONT -> DON'T
                    fix = c
                    break
                if len(sq) == len(sc) and _edit1(sq, sc):       # PLL -> I'LL
                    fix = c
                    break
        _REPAIR_CACHE[low] = fix
        return fix
    if en_level(low) == 0 and low.isalpha() and word.upper() not in roster():
        common, _ = _load_sets()
        freq = lexicon()
        letters = "abcdefghijklmnopqrstuvwxyz"
        cand = []
        for i in range(len(low)):                       # hapus 1
            cand.append(low[:i] + low[i + 1:])
        for i in range(len(low) + 1):                   # sisip 1
            for ch in letters:
                cand.append(low[:i] + ch + low[i:])
        for i in range(len(low)):                       # ganti 1
            for ch in letters:
                if ch != low[i]:
                    cand.append(low[:i] + ch + low[i + 1:])
        for i in range(len(low) - 1):                   # tukar 2
            if low[i] != low[i + 1]:
                cand.append(low[:i] + low[i + 1] + low[i] + low[i + 2:])
        hits = [c for c in cand if c in common]
        if hits:
            hits.sort(key=lambda c: -freq.get(c, 0))
            fix = hits[0]
    _REPAIR_CACHE[low] = fix
    return fix


_MIRROR = {"0": "O", "1": "I", "2": "Z", "3": "E", "4": "A",
           "5": "S", "6": "G", "7": "T", "8": "B", "9": "G"}
_I_AFTER = {"DID", "DO", "DOES", "AM", "IS", "ARE", "WAS", "WERE", "CAN", "COULD",
            "WILL", "WOULD", "SHOULD", "MAY", "MIGHT", "MUST", "IF", "WHEN", "WHILE",
            "BECAUSE", "SO", "THAN", "THAT", "KNOW", "THINK", "SAY", "SAID"}


def repair_digits(text, names=None):
    """Angka yang menyelinap ke dalam kata (salah baca OCR) -> huruf kembarannya.

    Bukti wajib, supaya angka sungguhan tidak dirusak: hasil penggantian harus kata
    Inggris yang dikenal leksikon ("W0ULD" -> "WOULD", "1T'S" -> "IT'S"), atau pola
    gramatikal yang jelas seperti "DID 1" -> "DID I". Angka utuh ("24 HOURS",
    "CH.1", "3.14") dibiarkan apa adanya.
    """
    names = names or {}
    toks = text.split(" ")
    for i, tk in enumerate(toks):
        core = re.sub(r"[^A-Za-z0-9']", "", tk)
        if not core or not any(ch.isdigit() for ch in core) or core.upper() in names:
            continue
        if core.isdigit():
            prev = re.sub(r"[^A-Za-z]", "", toks[i - 1]).upper() if i else ""
            if core == "1" and prev in _I_AFTER:
                toks[i] = tk.replace(core, "I")
            continue
        cand = "".join(_MIRROR.get(ch, ch) for ch in core)
        if not cand.replace("'", "").isalpha():
            continue
        if en_level(cand.lower()) == 0 and not known(cand):
            continue
        if core.isupper():
            cand = cand.upper()
        elif core[:1].isupper():
            cand = cand[:1].upper() + cand[1:].lower()
        else:
            cand = cand.lower()
        toks[i] = tk.replace(core, cand)
    return " ".join(toks)


def split_merged(word, names=None):
    """Kata gabungan karena spasi hilang di OCR ("GOTA" -> "GOT A").

    Algoritma: segmentasi minimum-biaya dengan pemrograman dinamis di atas
    frekuensi korpus (Norvig, "How to Write a Spelling Corrector", bagian
    word segmentation). Kata yang sudah dikenal TIDAK dipecah, dan nama tokoh
    tidak pernah dipecah.
    """
    w = re.sub(r"[^A-Za-z]", "", word or "")
    if len(w) < 4 or known(w) or en_level(w) > 0:
        return None
    if names and int(names.get(w.upper(), 0) or 0) >= 2:
        return None
    if int(roster().get(w.upper(), 0) or 0) >= 2:
        return None
    lex = lexicon()
    s = w.lower()
    n = len(s)
    # setiap potongan wajib kata Inggris UMUM: nama Korea tidak boleh dipecah
    # ("DACRIN" pernah jadi "DA CR IN" waktu syaratnya longgar)
    if n < 4 or n > 14:
        return None
    best = [float("inf")] * (n + 1)
    back = [None] * (n + 1)
    best[0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(0, i - 10), i):
            if j == 0 and i == n:
                continue        # utuh tanpa dipecah = tidak ada gunanya
            part = s[j:i]
            if len(part) == 1:
                if part not in ("a", "i"):
                    continue
            elif lex.get(part, 0) < 1:
                continue   # kamus umum terlalu longgar ("da", "cr"); pakai bukti korpus
            f = lex.get(part, 0)
            c = best[j] + (-np.log(f) if f else 6.0) + 1.6
            if c < best[i]:
                best[i], back[i] = c, j
    if back[n] is None:
        return None
    parts, i = [], n
    while i:
        j = back[i]
        if j is None:
            return None
        parts.append(w[j:i])
        i = j
    parts.reverse()
    if not 2 <= len(parts) <= 3:
        return None
    return parts


def repair_ocr(text, names=None):
    """Betulkan kata yang jelas rusak di sisi sumber; nama terlindungi tidak disentuh.

    Nama hanya dilindungi kalau buktinya kuat (>=2 kemunculan di korpus). Entri roster
    berbukti lemah (GOTA, DORK, DEFICTIONS) ternyata sampah OCR yang justru menghalangi
    pembetulan: "YOU GOTA PROBLEM" harus jadi "YOU GOT A PROBLEM".
    """
    names = names or {}
    text = repair_digits(text, names)
    parts = []
    for tk in text.split(" "):
        core = re.sub(r"[^A-Za-z'-]", "", tk)
        strong = int(names.get(core.upper(), 0) or 0) >= 2 if core else False
        if core and core.isalpha() and not strong:
            sp = split_merged(core, names)
            if sp:
                parts.append(" ".join(p.upper() if core.isupper() else p for p in sp)
                             + re.sub(r"[A-Za-z'-]", "", tk))
                continue
            fix = repair_word(core)
            if fix:
                if core.isupper():
                    fix = fix.upper()
                elif core[:1].isupper():
                    fix = fix[:1].upper() + fix[1:]
                tk = tk.replace(core, fix)
        parts.append(tk)
    return " ".join(parts)


# -------------------------------------------------------------------- fitur
def name_features(tok, ctx_tokens, pos, freq_chap, global_freq):
    t = re.sub(r"[^A-Za-z'-]", "", tok)
    low = t.lower()
    n = max(1, len(t))
    vowels = sum(c in "aeiou" for c in low)
    runs = re.findall(r"[^aeiou]+", low)
    max_run = max((len(r) for r in runs), default=0)
    syl = len(re.findall(r"[aeiou]+", low))
    prev = ctx_tokens[pos - 1].strip(".,!?\"'").upper() if pos > 0 else ""
    nxt = ctx_tokens[pos + 1] if pos + 1 < len(ctx_tokens) else ""
    caps_neigh = 0
    for j in (pos - 1, pos + 1):
        if 0 <= j < len(ctx_tokens):
            w = re.sub(r"[^A-Za-z]", "", ctx_tokens[j])
            if len(w) >= 2 and w.isupper():
                caps_neigh += 1
    return [
        min(n, 14) / 14.0,                       # 0 panjang ternormalisasi
        vowels / n,                              # 1 rasio vokal
        max_run / n,                             # 2 gugus konsonan (nama Korea sering)
        float(np.log1p(freq_chap)),              # 3 frekuensi di chapter
        float(np.log1p(global_freq)),            # 4 frekuensi global
        1.0 - en_level(low) / 2.0,               # 5 seberapa "bukan kata Inggris"
        float(low[-1] in "aioun") if t else 0.0, # 6 akhiran khas nama
        1.0 if t[:1].isupper() else 0.0,         # 7 huruf kapital
        1.0 if "-" in t else 0.0,                # 8 ada tanda hubung
        min(syl, 5) / 5.0,                       # 9 jumlah suku kata
        1.0 if prev.upper() in VOCATIVE else 0.0,  # 10 didahului sapaan
        1.0 if re.search(r"[?!,.]", nxt or "") else 0.0,  # 11 diikuti tanda baca
        caps_neigh / 2.0,                        # 12 tetangga juga kapital
        1.0 if len(t) >= 4 and en_level(low) == 0 else 0.0,  # 13 panjang & asing
    ]


NAME_FEATS = ["len_n", "vowel_ratio", "cons_run", "freq_chap", "freq_global",
              "unknown_en", "ends_vowel", "capital", "hyphen", "syllables",
              "prev_vocative", "next_punct", "caps_neigh", "long_unknown"]


def _suspect_unknown(tok):
    """Kata di luar kamus: apakah *kecurigaan rusak* atau cuma nama tokoh?

    Nama tokoh (SEONGBIN, GYUHWAN, Hongpil) memang tidak ada di kamus Inggris,
    jadi tidak boleh dihitung sebagai bukti OCR rusak.
    """
    if en_level(tok) != 0:
        return False
    if tok.upper() in roster():
        return False
    if re.fullmatch(r"[A-Z]{3,}", tok) and re.search(r"[AEIOU]", tok.upper()):
        return False                                   # KAPITAL penuh = nama
    if re.fullmatch(r"[A-Z][a-z]{2,}", tok):
        return False                                   # Huruf besar di awal = nama diri
    return True


def garbled_features(text):
    toks = (text or "").split()
    n = max(1, len(toks))
    clean = [re.sub(r"[^A-Za-z'-]", "", t) for t in toks]
    clean = [c for c in clean if c]
    nc = max(1, len(clean))
    # "asing" = tidak ada di kamus DAN bukan nama tokoh (nama bukan bukti OCR rusak)
    unk = sum(1 for c in clean if len(c) >= 3 and _suspect_unknown(c))
    short = sum(1 for t in toks if len(t) <= 2)
    novowel = sum(1 for c in clean if not re.search(r"[aeiouAEIOU]", c))
    weird = sum(1 for ch in (text or "") if ch in NOISE_CHARS)
    digits = sum(1 for ch in (text or "") if ch.isdigit())
    runs = re.findall(r"([^aeiouAEIOU\s])\1{1,}", text or "")
    maxrep = max((len(r) for r in runs), default=0)
    caps1 = sum(1 for c in clean if len(c) == 1 and c.isupper())
    return [
        unk / nc,                                             # 0 rasio kata asing
        short / n,                                            # 1 rasio kata <=2 huruf
        novowel / nc,                                         # 2 kata tanpa vokal
        weird / max(1, len(text or "")),                      # 3 rasio simbol aneh
        digits / max(1, len(text or "")),                     # 4 rasio angka
        float(np.mean([len(c) for c in clean])) if clean else 0.0,  # 5 panjang rata2
        maxrep / 10.0,                                        # 6 huruf berulang
        caps1 / nc,                                           # 7 huruf tunggal kapital
        n / 40.0,                                             # 8 jumlah kata
        1.0 if re.search(r"\s{2,}", text or "") else 0.0,     # 9 spasi ganda
        1.0 - unk / nc,                                       # 10 rasio kata dikenal
        1.0 if re.search(r"[A-Za-z]{1,2}\d|\d[A-Za-z]", text or "") else 0.0,  # 11 campur angka
    ]


GARBLED_FEATS = ["unk_ratio", "short_ratio", "novowel_ratio", "weird_ratio",
                 "digit_ratio", "avg_len", "repeat_run", "single_caps",
                 "n_words", "double_space", "known_ratio", "mix_digit"]


CORRUPT_CHARS = set("<>|_~^`={}[]")


def garbled_signals(text):
    """Sinyal kerusakan yang aktif menurut detektor khusus (src/corrupt.py)."""
    try:
        import corrupt
        return corrupt.detect(text)["signals"]
    except Exception:
        return []


def corruption_evidence(text):
    """Berapa sinyal fisik kerusakan pada teks ini (0 = bersih).

    Sumber utama: detektor khusus dilatih di src/corrupt.py (model bahasa karakter
    + sebaran gugus konsonan + 5 sinyal fisik, diklasifikasi RandomForest).
    Kalau modelnya belum ada, dipakai hitungan manual yang sama sinyalnya.
    """
    try:
        import corrupt
        return len(corrupt.detect(text)["signals"])
    except Exception:
        pass
    t = text or ""
    ev = 0
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", t):
        ev += 1
    if any(c in CORRUPT_CHARS for c in t):
        ev += 1
    if re.search(r"[a-z][A-Z]", t):
        ev += 1
    toks = [re.sub(r"[^A-Za-z]", "", x) for x in t.split()]
    toks = [x for x in toks if len(x) >= 2]
    if toks and sum(1 for x in toks if not re.search(r"[aeiouAEIOU]", x)) / len(toks) >= 0.34:
        ev += 1
    if sum(1 for x in t.split() if len(x) == 1 and x.isupper()) >= 2:
        ev += 1
    return ev


def garbled_likely(text, thr=0.6):
    """Sumber rusak? Diputuskan detektor khusus kerusakan (src/corrupt.py).

    Detektor itu menilai kewajaran rangkaian huruf (model bahasa karakter),
    kewajaran gugus konsonan, dan sinyal fisik (angka nyasar, simbol aneh,
    kapital campur, kata tanpa vokal). Nama tokoh dikecualikan lewat roster.
    """
    try:
        import corrupt
        return corrupt.detect(text, thr)["score"] >= thr
    except Exception:
        return corruption_evidence(text) > 0 and garbled_score(text) >= thr


def garbled_evidence(text, thr=0.6):
    """(rusak?, sinyal, skor) — menuduh rusak HANYA kalau ada bukti.

    Skor model saja tidak cukup: kalimat balon komik yang wajar ("AGHH... IS
    THAT...?") bisa dapat skor 0.82 karena bahasanya pendek dan berupa teriakan.
    Bukti yang diterima: satu sinyal fisik (angka nyasar, simbol aneh, kapital
    campur, kata tanpa vokal, kapital tunggal), simbol rusak yang menempel, atau
    skor ekstrem >= 0.9. Tanpa bukti, kalimat bersih tidak dituduh rusak.
    """
    try:
        import corrupt
        d = corrupt.detect(text, thr)
        sc, sg = float(d.get("score") or 0.0), list(d.get("signals") or [])
    except Exception:
        sc, sg = float(garbled_score(text)), list(garbled_signals(text))
    proof = bool(sg) or sc >= 0.9 or bool(re.search(r"[=<>~|\\^]", text or ""))
    return (sc >= thr and proof), sg, sc


# -------------------------------------------------------------------- model
def _rebuild(d):
    """Bangun kembali model apa pun (CART/RF/GBDT/KNN/NB/LogReg/Stacking) dari dict."""
    algo = d["algo"]
    st = d.get("state", {})
    par = d.get("params", {})
    if algo == "CART":
        return cart.CART.from_dict(dict(par, tree=st))
    if algo == "RandomForest":
        m = ensemble.RandomForest(**par)
        m.trees = [cart.CART.from_dict({"tree": t}) for t in st["trees"]]
        m.cols = [np.asarray(c, int) for c in st["cols"]]
        return m
    if algo == "GBDT":
        m = ensemble.GBDT(**par)
        m.base = st["base"]
        m.trees = []
        for root in st["trees"]:
            t = ensemble._RegTree()
            t.root = root
            m.trees.append(t)
        return m
    if algo == "KNN":
        m = ensemble.KNN(**d.get("params", {}))
        m.X = np.asarray(st["X"], float)
        m.y = np.asarray(st["y"], float)
        m.mu = np.asarray(st["mu"], float)
        m.sd = np.asarray(st["sd"], float)
        m.Zn = np.asarray(st["Zn"], float)
        return m
    if algo == "GaussianNB":
        m = ensemble.GaussianNB()
        m.mu = np.asarray(st["mu"], float)
        m.var = np.asarray(st["var"], float)
        m.prior = np.asarray(st["prior"], float)
        return m
    if algo == "LogReg":
        m = ensemble.LogReg(**d.get("params", {}))
        m.mu = np.asarray(st["mu"], float)
        m.sd = np.asarray(st["sd"], float)
        m.w = np.asarray(st["w"], float)
        return m
    if algo == "Stacking":
        m = ensemble.Stacking([])
        m.fitted = [_rebuild(b) for b in st["bases"]]
        m.meta = ensemble.LogReg()
        m.meta.mu = np.asarray(st["meta"]["mu"], float)
        m.meta.sd = np.asarray(st["meta"]["sd"], float)
        m.meta.w = np.asarray(st["meta"]["w"], float)
        return m
    raise ValueError(f"algo tidak dikenal: {algo}")


def _load(task):
    if task in _models:
        return _models[task]
    path = os.path.join(MODELS, f"smart_{task}.json")
    if not os.path.exists(path):
        _models[task] = None
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    try:
        m = _rebuild(d)
    except Exception:
        m = None
    _models[task] = m
    return m


def garbled_score(text):
    m = _load("garbled")
    if m is None:
        return 0.0
    return float(m.predict_proba([garbled_features(text)])[0])


def name_score(tok, ctx_tokens, pos, freq_chap, global_freq):
    m = _load("name")
    if m is None:
        return 0.0
    x = name_features(tok, ctx_tokens, pos, freq_chap, global_freq)
    return float(m.predict_proba([x])[0])


# --------------------------------------------- kesahihan fonotaktik (bukan nama?)
# Dasar algoritma: Sonority Sequencing Principle (Sievers 1881; Kenstowicz,
# "Phonology in Generative Grammar"). Setiap gugus konsonan harus bisa dibaca:
# bagian awal (onset) menanjak sonoritasnya, bagian akhir (coda) menurun.
# Nama Korea berhuruf Latin (GYUHWAN, SEONGBIN, HONG) lolos; sampah OCR
# (CLHAAT, TTA, VWVIEIAN, RAQKACKITC) tidak mungkin diucapkan, jadi tidak boleh
# dianggap nama — kalau dianggap nama, sampahnya ikut masuk teks terjemahan.
_SON = {"P": 1, "T": 1, "K": 1, "B": 1, "D": 1, "G": 1, "Q": 1, "C": 1, "J": 1,
        "F": 2, "V": 2, "S": 2, "Z": 2, "H": 2, "X": 2, "W": 5, "Y": 5,
        "M": 3, "N": 3, "L": 4, "R": 4}
_VOWELS = set("AEIOU")
# onset yang memang ada di bahasa Inggris + romanisasi Korea (GYU, HWA, DAE...)
_ONSETS = set("""
B C D F G H J K L M N P Q R S T V W X Y Z
BL BR CH CL CR DR DW FL FR GL GR GW GY HY HW KL KN KR KW KY
LY MY NY PH PL PR PY QU RY SC SH SK SL SM SN SP ST SW TH TR TW TY WH WR
SS KK TT PP BB DD GG JJ
SCH SCR SHR SKR SKW SPL SPR SQU STR THR CHR PHR
""".split())
# coda yang lazim meski sonoritasnya tidak menurun ketat
_CODAS = set("""
NTS NCE NGE NCH RCH RTH STS CTS LTS RTS RDS RST MPT NKT NST SKS SPT TCH NG
NGTH NGST LTH KST
""".split())


def _onset_ok(cl):
    if not cl:
        return True
    if len(cl) > 3:
        return False
    if cl in _ONSETS:
        return True
    seq = [_SON.get(c, 2) for c in cl]
    return all(a < b for a, b in zip(seq, seq[1:]))


def _coda_ok(cl):
    if not cl:
        return True
    if len(cl) > 4:
        return False
    if cl in _CODAS:
        return True
    seq = [_SON.get(c, 2) for c in cl]
    return all(a >= b for a, b in zip(seq, seq[1:]))


def pronounceable(tok):
    """True kalau token berbentuk kata yang mungkin diucapkan manusia."""
    t = re.sub(r"[^A-Za-z]", "", tok or "").upper()
    if len(t) < 3 or not (set(t) & _VOWELS):
        return False
    if "Q" in t.replace("QU", ""):
        return False  # Q tanpa U tidak pernah muncul di kata yang wajar
    # pola: konsonan - vokal - konsonan - vokal ...
    blocks, i, n = [], 0, len(t)
    while i < n:
        j = i
        while i < n and t[i] not in _VOWELS:
            i += 1
        blocks.append(t[j:i])
        j = i
        while i < n and t[i] in _VOWELS:
            i += 1
        blocks.append(t[j:i])
    cons = [b for k, b in enumerate(blocks) if k % 2 == 0]
    if not _onset_ok(cons[0]):
        return False
    if len(cons) > 1 and not _coda_ok(cons[-1]):
        return False
    for cl in cons[1:-1]:            # gugus di tengah: coda + onset
        if _onset_ok(cl) or _coda_ok(cl):
            continue
        if not any(_coda_ok(cl[:k]) and _onset_ok(cl[k:]) for k in range(1, len(cl))):
            return False
    return True


# ------------------------------------------------------------ nama & proteksi
_roster = None


def roster():
    """Nama kanon hasil bukti korpus (lihat train_smart.build_roster)."""
    global _roster
    if _roster is None:
        try:
            with open(os.path.join(MODELS, "roster.json"), encoding="utf-8") as f:
                _roster = json.load(f)
        except Exception:
            _roster = {}
    return _roster


def find_names(texts, thr=0.55, min_len=3):
    """Kumpulkan nama tokoh/tempat dari sekumpulan teks satu chapter.

    Dua jalur bukti: (a) model name_clf, (b) roster nama kanon dari korpus.
    Kata Inggris umum (level 2) tidak pernah dianggap nama; kata Inggris langka
    hanya diterima kalau sudah terbukti sebagai nama di roster.
    """
    freq_g = lexicon()
    known_names = roster()
    chap, chap_u = {}, {}
    for t in texts:
        for w in re.findall(r"[A-Za-z][A-Za-z'-]+", t or ""):
            chap[w] = chap.get(w, 0) + 1
            chap_u[w.upper()] = chap_u.get(w.upper(), 0) + 1
    names = {}
    for t in texts:
        toks = (t or "").split()
        for i, tk in enumerate(toks):
            w = re.sub(r"[^A-Za-z'-]", "", tk)
            if len(w) < min_len or not w[:1].isupper():
                continue
            if not w.isalpha():
                continue  # kontraksi (DON'T, I'M) & gabungan (P-PLEASE) bukan nama
            key = w.upper()
            lv = en_level(w)
            if lv >= 2:
                continue  # kata umum, bukan nama
            if lv == 1 and key not in known_names:
                continue  # kata langka ambigu: tunggu bukti roster
            if re.search(r"(.{2,4})\1+", w.lower()):
                continue  # tawa/teriakan, bukan nama
            if contraction_like(w):
                continue  # "PLL" = I'LL: apostrof hilang / 1 huruf meleset, bukan nama
            if repair_word(w):
                continue  # "EXERIENCE" = EXPERIENCE: kata rusak, akan dibetulkan
            if split_merged(w):
                continue  # "GOTA" = GOT A: dua kata yang spasinya hilang, bukan nama
            # roster hanya dipercaya kalau buktinya kuat (>=2 kali di korpus);
            # entri bukti lemah (GOTA, DEFICTIONS) ternyata sampah OCR
            strong = key in known_names and int(known_names[key] or 0) >= 2
            if not strong:
                if not pronounceable(w):
                    continue  # sampah OCR (CLHAAT, VWVIEIAN): mustahil diucapkan
                if chap_u.get(key, 0) < 2:
                    continue  # disebut sekali = besar kemungkinan salah baca, bukan tokoh
            p = name_score(w, toks, i, chap.get(w, 0), freq_g.get(w.lower(), 0))
            if p >= thr or key in known_names:
                names[key] = max(names.get(key, 0.0), max(p, 1.0 if key in known_names else p))
    return names


_PH = re.compile(r"⟦(\d+|[A-Za-z]+)⟧")


def protect(text, names):
    """Ganti nama dengan penanda ⟦n⟧ supaya tidak ikut diterjemahkan model."""
    if not names:
        return text, {}
    keys = sorted(names, key=len, reverse=True)
    mapping, n = {}, 0
    out = text
    for k in keys:
        pat = re.compile(r"\b" + re.escape(k) + r"\b", re.I)
        m = pat.search(out)
        if not m:
            continue
        n += 1
        mapping[str(n)] = m.group(0)   # huruf asli dipertahankan (Hongpil, bukan HONGPIL)
        out = pat.sub(f"⟦{n}⟧", out)
    return out, mapping


def restore(text, mapping):
    """Kembalikan nama asli ke hasil terjemahan.

    Penanda yang TIDAK ada di mapping dibuang (bukan dibiarkan): model kadang
    mengarang penanda baru - numerik ("⟦46⟧", hlm 45 ml50) maupun berisi nama
    yang DIA karang sendiri ("⟦Gyuhwan⟧ Mereka mukulin ⟦Han⟧.", hlm 35 ml51,
    padahal sumbernya "THEY BEAT ME UP." tanpa nama sama sekali). Yang bocor
    tercetak di PDF dan mengubah makna ("aku" jadi nama orang lain). Mapping
    asli selalu menang; sisanya dihapus.
    """
    if not mapping:
        return _PH.sub("", text or "") if _PH.search(text or "") else text
    asing = [m.group(1) for m in _PH.finditer(text or "") if m.group(1) not in mapping]
    if asing:
        text = re.sub(r"⟦(?:%s)⟧\s*" % "|".join(re.escape(a) for a in sorted(set(asing))), "", text)
    return _PH.sub(lambda m: mapping.get(m.group(1), m.group(0)), text)


# --------------------------------------------------- audit alur / kecurigaan
def review_units(items, tr, names=None, thr=0.6):
    """Unit yang patut dikoreksi: sumber rusak, hasil kosong, nama hilang, atau melenceng.

    Mengembalikan list dict {id, reason} — dipakai engine untuk pass koreksi LLM.
    """
    out = []
    names = names or {}
    for it in items:
        # yang dinilai adalah teks yang benar-benar diterjemahkan (salah-baca OCR
        # sudah dibetulkan lebih dulu), supaya unit yang sudah rapi tidak divonis
        # rusak hanya karena teks mentahnya masih "PLL"/"EXERIENCE".
        src = repair_ocr(it["text"], roster())
        dst = tr.get(it["id"], "")
        reasons = []
        if not dst:
            reasons.append("kosong")
        else:
            if garbled_likely(src, thr):
                bad, sg, sc = garbled_evidence(src, thr)
                if bad:
                    reasons.append("sumber_rusak" + (":" + ",".join(sg) if sg
                                                     else ":skor_%.2f" % sc))
            lost = [n for n in names if re.search(r"\b" + re.escape(n) + r"\b", src, re.I)
                    and not re.search(r"\b" + re.escape(n) + r"\b", dst, re.I)]
            if lost:
                reasons.append("nama_hilang:" + ",".join(lost[:3]))
            if dst.strip().upper() == src.strip().upper() and sum(
                    1 for w in re.findall(r"[A-Za-z]{3,}", dst) if en_level(w) >= 2) >= 2:
                reasons.append("masih_inggris")   # teks Inggris utuh, tidak diterjemahkan
            if len(dst) > 3.0 * max(10, len(src)) + 30:
                reasons.append("kepanjangan")
            # alamat web yang tidak ada di sumber = karangan model, bukan terjemahan
            src_letters = re.sub(r"[^a-z]", "", src.lower())
            for u in re.findall(r"(?:https?://|www\.)[^\s,]+", dst, re.I):
                core = re.sub(r"[^a-z]", "", u.lower())
                if core and core[:8] not in src_letters:
                    reasons.append("url_palsu:" + u[:24])
                    break
            # "IT WAS THIS ASSHOLE, MS. KIM." -> "Brengsek ini, Bu Kim.": pelakunya hilang.
            # Kalimat cuaca/waktu ("it was raining") memang tak butuh pelaku, jangan diganggu.
            if re.match(r"^(IT|THAT)\s+(WAS|IS|WERE)\b", src.strip(), re.I) \
                    and not re.search(r"\b(rain\w*|snow\w*|cold|hot|warm|dark|late|early|"
                                      r"quiet|noon|night|morning|enough|time)\b", src, re.I) \
                    and not re.search(r"\b(orang|dia|itu|mereka|beliau)\b", dst, re.I):
                reasons.append("subjek_hilang")
            # "KUAPA-APAIN" = kata karangan; ulangan sah selalu kembar/berimbuhan
            # (sama-sama, buah-buahan, mau-maunya).
            for a, b in re.findall(r"\b([A-Za-z]{3,})-([A-Za-z]{3,})\b", dst):
                a, b = a.lower(), b.lower()
                if a != b and not (b.startswith(a) or a.startswith(b)):
                    reasons.append("kata_karangan:" + a + "-" + b)
                    break
            # kalimat sumber terpotong tanpa titik, hasil jangan berhenti di kata sambung
            if re.search(r"(kunjungi|menuju|datangi|hubungi|cek)$", dst.strip(), re.I):
                # "kunjungi" tanpa tujuan = kalimat terpotong (kasus nyata hlm 1)
                reasons.append("menggantung")
            elif not re.search(r"[.!?…][\"']?$", src.strip()) and re.search(
                    r"\b(atau|dan|tapi|tetapi|karena|kalau|yang|dengan|untuk|supaya|"
                    r"seperti|jadi)$", dst.strip(), re.I):
                reasons.append("menggantung")
        if reasons:
            out.append({"id": it["id"], "reason": ",".join(reasons)})
    return out
