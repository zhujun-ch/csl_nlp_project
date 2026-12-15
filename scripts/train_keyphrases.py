"""Fit the phrase ranker on train only and compare both serving paths."""
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from app import MODELS
from app.classifiers import extract_keywords, tfidf_keywords
from app.corpus import papers
from app.keyphrases import MODEL, candidates, features, load_ranker
from app.text import normalize


def reference(row):
    return {normalize(k).lower() for k in json.loads(row["keywords"])} - {""}


def train():
    rows = papers("train")
    stats = {"n": len(rows), "df": Counter(), "labels": Counter()}
    for row in rows:
        stats["df"].update(candidates(row["abstract"]).keys())
        stats["labels"].update(reference(row))
    x, y = [], []
    for row in rows:
        phrases = candidates(row["abstract"])
        if phrases:
            gold = reference(row)
            x.append(features(phrases, stats, gold))
            y.extend(term in gold for term in phrases)
    print(f"Training on {len(rows)} abstracts, {len(y)} candidates", flush=True)
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, min_samples_leaf=50, random_state=42)
    stats["model"] = model.fit(np.vstack(x), y)
    joblib.dump(stats, MODEL, compress=3)
    load_ranker.cache_clear()


def evaluate(split):
    rows = papers(split)
    report = {}
    for method in (tfidf_keywords, extract_keywords):
        scores = []
        for row in rows:
            gold = reference(row)
            if gold:
                found = {item["term"] for item in method(row["abstract"], 5)}
                hits = len(found & gold)
                scores.append((hits / len(gold), hits / 5, hits > 0))
        recall, precision, hit_rate = np.mean(scores, axis=0)
        report[method.__name__] = dict(n=len(scores), recall_at_5=recall, precision_at_5=precision,
                                       at_least_one_hit=hit_rate)
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        train()
        report = {split: evaluate(split) for split in ("dev", "test")}
    output = json.dumps(report, indent=2)
    (MODELS / "keyphrase_metrics.json").write_text(output, encoding="utf-8")
    print(output)
