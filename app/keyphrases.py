"""Rank contiguous phrases using statistics fitted on CSL training abstracts."""
import math
from functools import cache

import jieba
import joblib
import numpy as np

from . import MODELS
from .text import STOPWORDS, WORD, normalize


MODEL = MODELS / "keyphrases.joblib"
STOP = STOPWORDS | {"重新", "实现", "本文", "研究", "目的", "结论", "方法"}


def candidates(text):
    text = normalize(text).lower()
    found = {}
    for match in WORD.finditer(text):
        chunk = match.group()
        words = list(jieba.tokenize(chunk))
        for i, (first, start, _) in enumerate(words):
            if first in STOP or first.isdecimal():
                continue
            for last, _, end in words[i:i + 4]:
                if last in STOP:
                    break
                phrase = chunk[start:end]
                if 2 <= len(phrase) <= 16 and not phrase.isdecimal():
                    entry = found.setdefault(phrase, [0, (match.start() + start) / len(text)])
                    entry[0] += 1
    return found


def features(phrases, stats, training_labels=None):
    rows = []
    for term, (count, first) in phrases.items():
        # Leave this document out of its own training features.
        df = stats["df"][term] - int(training_labels is not None)
        labels = stats["labels"][term] - int(training_labels is not None and term in training_labels)
        idf = math.log((stats["n"] + 1) / (df + 1)) + 1
        tf = math.log1p(count)
        rows.append((len(term), tf, first, idf, tf * idf, math.log1p(labels),
                     labels / (df + 1), term.isascii(), any(c.isdigit() for c in term)))
    return np.asarray(rows, dtype=np.float32)


@cache
def load_ranker():
    return joblib.load(MODEL)


def rank_phrases(text, top_k):
    phrases = candidates(text)
    if not phrases:
        return []
    stats = load_ranker()
    weights = stats["model"].predict_proba(features(phrases, stats))[:, 1]
    ranked = sorted(zip(phrases, weights), key=lambda pair: (-pair[1], pair[0]))
    return [{"term": term, "weight": round(float(weight), 5)} for term, weight in ranked[:top_k]]
