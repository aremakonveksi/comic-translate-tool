"""Reranker terlatih: memilih kandidat terjemahan terbaik menurut rubrik yang dipelajari."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlutil

FEATS = ["baku_n", "santai_n", "len_ratio", "identical", "glossary_hit",
         "weird_chars", "ends_punct", "log_words", "digit_mismatch", "ratio_ok"]


def _gloss_terms():
    try:
        import json
        with open(os.path.join(mlutil.ROOT, "config", "glossary.json"), encoding="utf-8") as f:
            return list(json.load(f).get("terms", {}).keys())
    except Exception:
        return []


def featurize(src, cand, terms=None):
    terms = terms if terms is not None else _gloss_terms()
    b, s = mlutil.marker_counts(cand)
    lr = len(cand) / max(1, len(src))
    weird = len(re.findall(r"[^\w\s.,!?;:'\"()\-]", cand))
    hits = sum(1 for t in terms if t.lower() in cand.lower())
    digits_src = set(re.findall(r"\d", src))
    digits_cand = set(re.findall(r"\d", cand))
    return [b, s, min(lr, 4.0), 1.0 if cand.strip().lower() == src.strip().lower() else 0.0,
            hits, weird, 1.0 if re.search(r"[.!?]$", cand.strip()) else 0.0,
            float(np.log1p(len(cand.split()))),
            1.0 if (digits_src - digits_cand) else 0.0,
            1.0 if 0.45 <= lr <= 2.6 else 0.0]


def rubric(src, cand, terms=None):
    """Skor aturan 0..1 — dasar pseudo-label untuk melatih reranker."""
    if not cand or not cand.strip():
        return 0.0
    f = dict(zip(FEATS, featurize(src, cand, terms)))
    s = 1.0
    s -= 0.22 * f["baku_n"]
    s -= 0.55 * f["identical"]
    s -= 0.30 * (1 - f["ratio_ok"])
    s -= 0.10 * min(f["weird_chars"], 3)
    s -= 0.20 * f["digit_mismatch"]
    s -= 0.10 * (1 - f["ends_punct"]) if " " in cand.strip() else 0
    s += 0.04 * min(f["santai_n"], 3)
    return float(max(0.0, min(1.0, s)))


def score(bundle, src, cand):
    if bundle is None:
        return rubric(src, cand)
    x = np.array([featurize(src, cand)])
    return float(mlutil.predict_logreg(bundle, x)[0])


def pick(bundle, src, cands):
    best, best_s = None, -1.0
    for c in cands:
        sc = score(bundle, src, c) + 0.25 * rubric(src, c)
        if sc > best_s:
            best, best_s = c, sc
    return best, best_s
