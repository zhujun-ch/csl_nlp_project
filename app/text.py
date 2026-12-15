import logging
import re
import unicodedata

import jieba

from . import DATA


jieba.setLogLevel(logging.WARNING)
STOPWORDS = set((DATA / "stopwords.txt").read_text(encoding="utf-8").split())
WORD = re.compile(r"[a-z0-9\u3400-\u9fff]+")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def tokenize(text):
    normalized = normalize(text).lower()
    return [
        token
        for token in jieba.lcut(normalized)
        if WORD.fullmatch(token) and not token.isdecimal() and token not in STOPWORDS
    ]
