from functools import cache

import joblib
import torch
from scipy.sparse import hstack
from scipy.special import softmax
from torch import nn

from . import MODELS
from .keyphrases import MODEL as KEYPHRASE_MODEL, rank_phrases
from .text import WORD, normalize, tokenize


SVM_FILE = MODELS / "tfidf_svm.joblib"
CNN_FILE = MODELS / "textcnn.pt"
CNN_LENGTH = 128
KEYWORD_STOPWORDS = {"重新", "实现"}


class TextCNN(nn.Module):
    def __init__(self, vocabulary_size, class_count):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 64, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(64, 64, width) for width in (2, 3, 4))
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(192, class_count))

    def forward(self, tokens):
        embedding = self.embedding(tokens).transpose(1, 2)
        features = [convolution(embedding).relu().amax(dim=2) for convolution in self.convolutions]
        return self.classifier(torch.cat(features, dim=1))


def encode(tokens, vocabulary, length=CNN_LENGTH):
    ids = [vocabulary.get(token, 1) for token in tokens[:length]]
    return ids + [0] * (length - len(ids))


def classification_chars(text):
    return "".join(WORD.findall(normalize(text).lower()))


def classification_features(word_features, char_vectorizer, texts):
    return hstack([word_features, char_vectorizer.transform(texts)], format="csr")


def rank_terms(vector, feature_names, top_k):
    candidates = (
        (feature_names[index], weight) for index, weight in zip(vector.indices, vector.data)
        if len(feature_names[index]) > 1 and feature_names[index] not in KEYWORD_STOPWORDS
    )
    ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))[:top_k]
    return [
        {"term": term, "weight": round(float(weight), 4)}
        for term, weight in ranked
    ]


@cache
def load_linear():
    if not SVM_FILE.is_file():
        raise FileNotFoundError("分类与关键词模型尚未准备，请运行 python -m scripts.train_classifiers")
    return joblib.load(SVM_FILE)


@cache
def load_cnn():
    if not CNN_FILE.is_file():
        raise FileNotFoundError("TextCNN 模型尚未准备，请运行 python -m scripts.train_classifiers")
    saved = torch.load(CNN_FILE, map_location="cpu", weights_only=True)
    model = TextCNN(len(saved["vocabulary"]) + 2, len(saved["labels"]))
    model.load_state_dict(saved.pop("weights"))
    model.eval()
    return model, saved


def use_phrase_ranker(text):
    return len(text.strip()) >= 20 and KEYPHRASE_MODEL.is_file()


def extract_keywords(text, top_k):
    if use_phrase_ranker(text):
        return rank_phrases(text, top_k)
    return tfidf_keywords(text, top_k)


def tfidf_keywords(text, top_k):
    bundle = load_linear()
    vectorizer = bundle["vectorizer"]
    vector = vectorizer.transform([" ".join(tokenize(text))])[0]
    return rank_terms(vector, vectorizer.get_feature_names_out(), top_k)


def predict_discipline(text):
    tokens = tokenize(text)
    bundle = load_linear()
    features = bundle["vectorizer"].transform([" ".join(tokens)])
    chars = classification_chars(text)
    if "char_vectorizer" in bundle:
        features = classification_features(features, bundle["char_vectorizer"], [chars])
    if features.nnz == 0:
        raise ValueError("未找到模型词表中的有效词，请输入包含研究内容的摘要。")
    classifier = bundle["classifier"]
    svm_logits = classifier.decision_function(features)[0]
    svm_probs = softmax(svm_logits / bundle.get("svm_temperature", 1 / 3))
    svm_labels = [str(label) for label in classifier.classes_]
    svm_scores = ranked_scores(svm_labels, svm_probs)
    model, saved = load_cnn()
    labels = saved["labels"]
    cnn_tokens = chars if saved.get("input_unit") == "char" else tokens
    ids = encode(cnn_tokens, saved["vocabulary"], saved.get("input_length", CNN_LENGTH))
    with torch.inference_mode():
        cnn_logits = model(torch.tensor([ids]))[0].numpy()
    cnn_probs = softmax(cnn_logits / saved.get("temperature", 1))
    cnn_scores = ranked_scores(labels, cnn_probs)
    result = {
        "svm": svm_scores[0]["label"],
        "textcnn": cnn_scores[0]["label"],
        "disciplines": labels,
        "svm_scores": svm_scores,
        "textcnn_scores": cnn_scores,
        "agree": svm_scores[0]["label"] == cnn_scores[0]["label"],
    }
    if "discipline_categories" in bundle:
        categories = bundle["discipline_categories"]
        weight = bundle["svm_weight"]
        cnn_by_label = dict(zip(labels, cnn_probs))
        combined = [weight * prob + (1 - weight) * cnn_by_label[label] for label, prob in zip(svm_labels, svm_probs)]
        candidates = ranked_scores(svm_labels, combined)[:3]
        for candidate in candidates:
            candidate["category"] = categories[candidate["label"]]
        result["prediction"] = {
            "candidates": candidates,
            "needs_review": float(max(combined)) < bundle["review_threshold"],
        }
    return result


def ranked_scores(labels, probabilities):
    pairs = sorted(zip(labels, probabilities), key=lambda item: -item[1])
    return [{"label": label, "score": round(float(score), 4)} for label, score in pairs]
