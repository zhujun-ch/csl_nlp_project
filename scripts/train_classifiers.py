import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import blake2b
from pathlib import Path
from random import Random

import joblib
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from app import DATA, MODELS
from app.classifiers import (
    CNN_FILE, CNN_LENGTH, SVM_FILE, TextCNN, classification_chars, classification_features, encode, rank_terms,
)
from app.corpus import papers
from app.text import normalize, tokenize


SEED = 42
SPLITS = ("train", "dev", "test")
CHAR_LENGTH = 256
TARGET_PER_DISCIPLINE = 700


def fingerprint(text):
    return blake2b(text.encode("utf-8"), digest_size=16).digest()


def supplemental_rows(path, benchmark, categories):
    if path is None:
        return [], None
    protected = {fingerprint(classification_chars(row["abstract"])) for row in benchmark}
    titles = {classification_chars(row["title"]) for row in benchmark if row["split"] != "train"}
    prefixes = {
        chars[:72] for row in benchmark if row["split"] != "train"
        if len(chars := classification_chars(row["abstract"])) >= 72
    }
    train_counts = Counter(row["discipline"] for row in benchmark if row["split"] == "train")
    rng = Random(SEED)
    seen = set()
    pool = defaultdict(list)
    eligible = Counter()
    excluded = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            discipline = row["discipline"]
            abstract = normalize(row["abstract"])
            chars = classification_chars(abstract)
            if discipline not in categories or row["category"] != categories[discipline] or len(chars) < 30:
                excluded["label_or_short"] += 1
                continue
            key = fingerprint(chars)
            if key in protected or chars[:72] in prefixes or classification_chars(row["title"]) in titles:
                excluded["benchmark_overlap"] += 1
                continue
            if key in seen:
                excluded["duplicate_abstract"] += 1
                continue
            seen.add(key)
            eligible[discipline] += 1
            rows = pool[discipline]
            capacity = TARGET_PER_DISCIPLINE - train_counts[discipline]
            candidate = {"abstract": abstract, "discipline": discipline}
            if len(rows) < capacity:
                rows.append(candidate)
            else:
                index = rng.randrange(eligible[discipline])
                if index < capacity:
                    rows[index] = candidate
    added = [row for discipline in sorted(pool) for row in pool[discipline]]
    return added, {
        "source": "https://huggingface.co/datasets/neuclir/csl/blob/69d5404/data/csl.jsonl.gz",
        "added": len(added), "added_per_discipline": {name: len(rows) for name, rows in pool.items()},
        "excluded": dict(excluded),
    }


def classification_metrics(expected, scores, labels, categories, detailed=False):
    predicted = scores.argmax(axis=1)
    label_ids = np.arange(len(labels))
    parents = np.array([categories[label] for label in labels])
    metrics = {
        "accuracy": float(np.mean(expected == predicted)),
        "macro_f1": float(f1_score(expected, predicted, labels=label_ids, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean(np.any(np.argsort(-scores, axis=1)[:, :3] == expected[:, None], axis=1))),
        "category_accuracy": float(np.mean(parents[expected] == parents[predicted])),
    }
    if detailed:
        precision, recall, f1, support = precision_recall_fscore_support(
            expected, predicted, labels=label_ids, zero_division=0,
        )
        metrics["per_discipline"] = {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(labels, precision, recall, f1, support)
        }
        metrics["confusion"] = confusion_matrix(expected, predicted, labels=label_ids).tolist()
    return metrics


def train_textcnn(inputs, expected, label_count, device, epochs, length, input_unit):
    torch.manual_seed(SEED)
    frequency = Counter(token for row in inputs["train"] for token in row)
    vocabulary = {word: index for index, (word, _) in enumerate(frequency.most_common(12000), 2)}
    tensors = {
        split: torch.tensor([encode(row, vocabulary, length) for row in inputs[split]], dtype=torch.long)
        for split in SPLITS
    }
    targets = torch.from_numpy(expected["train"])
    train = DataLoader(TensorDataset(tensors["train"], targets), batch_size=128, shuffle=True)
    model = TextCNN(len(vocabulary) + 2, label_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    counts = np.bincount(expected["train"], minlength=label_count)
    class_weights = torch.tensor(len(targets) / (label_count * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    def predict(split, inference_device=device):
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(batch.to(inference_device)).cpu() for batch in tensors[split].split(128)]).numpy()

    best_score = -1
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for batch, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(labels)
        dev_scores = predict("dev")
        score = f1_score(expected["dev"], dev_scores.argmax(axis=1), average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": loss_sum.item() / len(targets), "dev_macro_f1": float(score)})
        print(json.dumps({"textcnn_input": input_unit, **history[-1]}), flush=True)
        if score > best_score:
            best_score = score
            best_dev_scores = dev_scores
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    model.cpu()
    checkpoint = {"weights": best_weights, "vocabulary": vocabulary, "input_unit": input_unit, "input_length": length}
    return checkpoint, {"dev": best_dev_scores, "test": predict("test", torch.device("cpu"))}, history


def train_svm(features, expected, labels):
    model = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)
    model.fit(features["train"], np.asarray(labels)[expected["train"]])
    return model, {split: model.decision_function(features[split]) for split in ("dev", "test")}


def temperature(logits, expected):
    def nll(value):
        scores = logits / np.exp(value)
        return np.mean(logsumexp(scores, axis=1) - scores[np.arange(len(expected)), expected])

    optimum = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    return float(np.exp(optimum.x))


def review_threshold(scores, expected):
    confidence = scores.max(axis=1)
    hit = scores.argmax(axis=1) == expected
    for threshold in np.arange(0, 1, 0.01):
        accepted = confidence >= threshold
        if accepted.mean() >= 0.1 and hit[accepted].mean() >= 0.85:
            return round(float(threshold), 2)
    return 1.0


def review_metrics(scores, expected, threshold):
    accepted = scores.max(axis=1) >= threshold
    hit = scores.argmax(axis=1) == expected
    return {
        "confirmed_count": int(accepted.sum()), "coverage": float(accepted.mean()),
        "accuracy": float(hit[accepted].mean()) if accepted.any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description="训练和评估 CSL 67 学科分类器")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--full-corpus", type=Path, help="可选的 CSL 全量中文 JSONL.GZ，用于补充训练样本")
    parser.add_argument("--output-dir", type=Path, default=MODELS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((DATA / "manifest.json").read_text("utf-8"))
    categories = manifest["discipline_categories"]
    labels = sorted(categories)
    label_ids = {label: index for index, label in enumerate(labels)}
    benchmark = {split: papers(split) for split in SPLITS}
    additional, augmentation = supplemental_rows(args.full_corpus, [row for rows in benchmark.values() for row in rows], categories)
    print(f"补充训练样本 {len(additional)} 条，设备 {device}", flush=True)
    rows = {**benchmark, "train": benchmark["train"] + additional}
    expected = {
        split: np.array([label_ids[row["discipline"]] for row in rows[split]], dtype=np.int64) for split in SPLITS
    }
    benchmark_count = len(benchmark["train"])
    benchmark_ids = {**expected, "train": expected["train"][:benchmark_count]}
    tokens = {split: [tokenize(row["abstract"]) for row in rows[split]] for split in SPLITS}
    chars = {split: [classification_chars(row["abstract"]) for row in rows[split]] for split in SPLITS}
    word_texts = {split: [" ".join(words) for words in tokens[split]] for split in SPLITS}
    word_vectorizer = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False,
        min_df=2, max_features=16000, sublinear_tf=True,
    ).fit(word_texts["train"][:benchmark_count])
    word_features = {split: word_vectorizer.transform(word_texts[split]) for split in SPLITS}
    baseline_features = {**word_features, "train": word_features["train"][:benchmark_count]}
    _, baseline_svm = train_svm(baseline_features, benchmark_ids, labels)
    print("已训练 67 类词级 SVM 对照模型", flush=True)

    char_vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), min_df=3, max_features=80000, sublinear_tf=True, dtype=np.float32,
    ).fit(chars["train"])
    features = {split: classification_features(word_features[split], char_vectorizer, chars[split]) for split in SPLITS}
    svm, svm_logits = train_svm(features, expected, labels)
    del features
    print("已训练词级与字符级联合 SVM", flush=True)

    baseline_tokens = {**tokens, "train": tokens["train"][:benchmark_count]}
    _, baseline_cnn, baseline_history = train_textcnn(
        baseline_tokens, benchmark_ids, len(labels), device, 8, CNN_LENGTH, "word",
    )
    checkpoint, cnn_logits, history = train_textcnn(chars, expected, len(labels), device, args.epochs, CHAR_LENGTH, "char")
    checkpoint["labels"] = labels
    svm_temperature = temperature(svm_logits["dev"], expected["dev"])
    checkpoint["temperature"] = temperature(cnn_logits["dev"], expected["dev"])
    svm_prob = {split: softmax(scores / svm_temperature, axis=1) for split, scores in svm_logits.items()}
    cnn_prob = {split: softmax(scores / checkpoint["temperature"], axis=1) for split, scores in cnn_logits.items()}

    def blend_metrics(weight):
        scores = weight * svm_prob["dev"] + (1 - weight) * cnn_prob["dev"]
        outcome = classification_metrics(expected["dev"], scores, labels, categories)
        return outcome["macro_f1"], outcome["accuracy"]

    svm_weight = float(max(np.linspace(0, 1, 21), key=blend_metrics))
    combined = {split: svm_weight * svm_prob[split] + (1 - svm_weight) * cnn_prob[split] for split in svm_prob}
    threshold = review_threshold(combined["dev"], expected["dev"])

    names = word_vectorizer.get_feature_names_out()
    keyword_features = {}
    for split in SPLITS:
        extracted = [rank_terms(vector, names, 5) for vector in baseline_features[split]]
        keyword_features[split] = word_vectorizer.transform([" ".join(item["term"] for item in row) for row in extracted])
        if split == "test":
            recalls = []
            for row, items in zip(benchmark[split], extracted):
                reference = {normalize(word).lower() for word in json.loads(row["keywords"])} - {""}
                if reference:
                    recalls.append(len({item["term"] for item in items} & reference) / len(reference))
    _, keyword_svm = train_svm(keyword_features, benchmark_ids, labels)

    predictions = {"svm": svm_prob["test"], "textcnn": cnn_prob["test"], "combined": combined["test"]}
    metrics = {
        "device": str(device), "inference_device": "cpu", "torch": str(torch.__version__), "seed": SEED,
        "counts": {split: len(rows[split]) for split in SPLITS}, "benchmark_train_count": benchmark_count,
        "labels": labels, "discipline_categories": categories, "augmentation": augmentation,
        "tfidf_features": len(names), "char_tfidf_features": len(char_vectorizer.vocabulary_),
        "keyword_recall_at_5": {"n": len(recalls), "value": sum(recalls) / len(recalls)},
        "baseline_svm": classification_metrics(expected["test"], baseline_svm["test"], labels, categories),
        "baseline_textcnn": classification_metrics(expected["test"], baseline_cnn["test"], labels, categories),
        "keywords_only_svm": classification_metrics(expected["test"], keyword_svm["test"], labels, categories),
        **{name: classification_metrics(expected["test"], scores, labels, categories, detailed=True)
           for name, scores in predictions.items()},
        "baseline_textcnn_history": baseline_history, "textcnn_history": history,
        "calibration": {
            "svm_temperature": svm_temperature, "textcnn_temperature": checkpoint["temperature"],
            "svm_weight": svm_weight, "review_threshold": threshold,
            "dev": review_metrics(combined["dev"], expected["dev"], threshold),
            "test": review_metrics(combined["test"], expected["test"], threshold),
        },
        "classification_examples": [
            {"source_key": row["source_key"], "reference": row["discipline"],
             **{name: labels[int(scores[i].argmax())] for name, scores in predictions.items()}}
            for i, row in enumerate(benchmark["test"]) if combined["test"][i].argmax() != expected["test"][i]
        ][:10],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "vectorizer": word_vectorizer, "char_vectorizer": char_vectorizer, "classifier": svm,
        "discipline_categories": categories, "svm_temperature": svm_temperature,
        "svm_weight": svm_weight, "review_threshold": threshold,
    }, args.output_dir / SVM_FILE.name, compress=3)
    torch.save(checkpoint, args.output_dir / CNN_FILE.name)
    (args.output_dir / "classification_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    for name in ("baseline_svm", "baseline_textcnn", "svm", "textcnn", "combined"):
        print(name, {key: round(metrics[name][key], 4) for key in ("accuracy", "macro_f1", "top3_accuracy", "category_accuracy")})
    print("calibration", metrics["calibration"], flush=True)


if __name__ == "__main__":
    main()
