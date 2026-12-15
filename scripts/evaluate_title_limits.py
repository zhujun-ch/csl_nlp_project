"""Compare the fine-tuned T5 model at its training and serving input lengths."""
import json
from statistics import mean

from app import MODELS
from app.corpus import papers
from app.title import INFERENCE_LENGTH, SOURCE_LENGTH, generate_titles, load_title_model
from scripts.train_title import rouge_l


def main():
    bundle = load_title_model()
    rows = sorted(papers("test"), key=lambda row: len(row["abstract"]))
    scores = {SOURCE_LENGTH: [], INFERENCE_LENGTH: []}
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        texts = [row["abstract"] for row in batch]
        outputs = generate_titles(texts, *bundle, source_length=SOURCE_LENGTH)
        for limit in scores:
            if limit != SOURCE_LENGTH and any(result["truncated"] for result in outputs):
                outputs = generate_titles(texts, *bundle, source_length=limit)
            for row, result in zip(batch, outputs):
                scores[limit].append((rouge_l(result["title"], row["title"]), result["truncated"]))
    report = {
        limit: {"count": len(items), "truncated": sum(t for _, t in items),
                "rouge_l": mean(score for score, _ in items)}
        for limit, items in scores.items()
    }
    output = json.dumps(report, indent=2)
    (MODELS / "title_limit_metrics.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
