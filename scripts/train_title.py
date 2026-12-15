import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizerFast, T5ForConditionalGeneration

from app import MODELS
from app.corpus import papers
from app.title import (
    BASE_REPOSITORY, BASE_REVISION, PROMPT, SOURCE_LENGTH, TARGET_LENGTH,
    TITLE_MODEL, generate_titles,
)


SEED = 42


def make_dataset(rows, tokenizer, eos_id):
    encoded = tokenizer(
        [PROMPT + row["abstract"] for row in rows], max_length=SOURCE_LENGTH,
        truncation=True, padding="max_length", return_tensors="pt",
    )
    source_ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    title_ids = tokenizer(
        [row["title"] for row in rows], add_special_tokens=False,
        truncation=True, max_length=TARGET_LENGTH - 1,
    )["input_ids"]
    targets = torch.full((len(rows), TARGET_LENGTH), -100, dtype=torch.long)
    for index, ids in enumerate(title_ids):
        targets[index, :len(ids) + 1] = torch.tensor(ids + [eos_id])
    return TensorDataset(source_ids, mask, targets)


def rouge_l(generated, reference):
    generated, reference = ["".join(text.lower().split()) for text in (generated, reference)]
    if not generated or not reference:
        return 0.0
    previous = [0] * (len(reference) + 1)
    for left in generated:
        current = [0]
        for index, right in enumerate(reference, 1):
            current.append(previous[index - 1] + 1 if left == right else max(previous[index], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(generated) + len(reference))


def evaluate_titles(rows_test, tokenizer, model, device):
    sample = random.Random(SEED).sample(rows_test, min(48, len(rows_test)))
    outputs = []
    for start in range(0, len(sample), 8):
        batch = sample[start:start + 8]
        predicted = generate_titles([row["abstract"] for row in batch], tokenizer, model, device)
        for row, result in zip(batch, predicted):
            outputs.append(
                {
                    "source_key": row["source_key"], "abstract": row["abstract"],
                    "reference_title": row["title"], "generated_title": result["title"],
                    "truncated": result["truncated"], "rouge_l": rouge_l(result["title"], row["title"]),
                }
            )
    return outputs


def epoch_loss(model, loader, device, optimizer=None, progress=None):
    training = optimizer is not None
    model.train(training)
    total_loss, seen = 0.0, 0
    with torch.set_grad_enabled(training):
        for step, (source, mask, labels) in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(
                    input_ids=source.to(device), attention_mask=mask.to(device),
                    labels=labels.to(device), use_cache=False,
                ).loss
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            if progress is not None and step % 80 == 0:
                print(f"epoch {progress} step {step}/{len(loader)} loss {total_loss / seen:.4f}", flush=True)
    return total_loss / seen


def main():
    parser = argparse.ArgumentParser(description="微调中文 T5-small 生成论文标题")
    parser.add_argument("--base-model", default=BASE_REPOSITORY)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_options = {"local_files_only": True} if Path(args.base_model).is_dir() else {"revision": BASE_REVISION}
    tokenizer = BertTokenizerFast.from_pretrained(args.base_model, **load_options)
    model = T5ForConditionalGeneration.from_pretrained(args.base_model, **load_options).to(device)
    rows_train, rows_dev, rows_test = (papers(split) for split in ("train", "dev", "test"))
    config = model.config
    train = DataLoader(
        make_dataset(rows_train, tokenizer, config.eos_token_id), batch_size=args.batch_size, shuffle=True,
    )
    dev = DataLoader(make_dataset(rows_dev, tokenizer, config.eos_token_id), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    history, best_loss = [], float("inf")
    started = time.perf_counter()
    print(f"device {device}, batches {len(train)}, epochs {args.epochs}", flush=True)
    for epoch in range(1, args.epochs + 1):
        training_loss = epoch_loss(model, train, device, optimizer, progress=epoch)
        validation_loss = epoch_loss(model, dev, device)
        history.append({"epoch": epoch, "train_loss": training_loss, "dev_loss": validation_loss})
        print(json.dumps(history[-1]), flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            TITLE_MODEL.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(TITLE_MODEL)
            tokenizer.save_pretrained(TITLE_MODEL)

    del optimizer, model
    model = T5ForConditionalGeneration.from_pretrained(TITLE_MODEL, local_files_only=True).to(device).eval()
    outputs = evaluate_titles(rows_test, tokenizer, model, device)
    metrics = {
        "base_repository": BASE_REPOSITORY, "base_revision": BASE_REVISION,
        "seed": SEED, "device": str(device), "train_count": len(rows_train), "dev_count": len(rows_dev),
        "test_sample_count": len(outputs), "batch_size": args.batch_size, "history": history,
        "rouge_l": sum(row["rouge_l"] for row in outputs) / len(outputs), "examples": outputs,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (MODELS / "title_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({key: metrics[key] for key in ("test_sample_count", "rouge_l", "elapsed_s")}))


if __name__ == "__main__":
    main()
