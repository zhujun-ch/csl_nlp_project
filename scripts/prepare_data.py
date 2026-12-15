import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

from app import DATA, ROOT
from app.corpus import DATABASE
from app.text import normalize, tokenize


SOURCE = "https://github.com/ydli-ai/CSL"
ARCHIVE = "https://codeload.github.com/ydli-ai/CSL/zip/0f1ac0626d584cd3c72f8be26d329eb4f967cfd0"
SPLITS = {"train": 8000, "dev": 1000, "test": 1000}
TASKS = ("ts", "cls_dcp", "kg", "cls_ctg")


def read_task(archive, task, split):
    suffix = f"/benchmark/{task}/{split}.tsv"
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"找不到唯一语料文件 {suffix}")
    lines = archive.read(matches[0]).decode("utf-8-sig").splitlines()
    rows = [line.split("\t") for line in lines if line.strip()]
    if len(rows) != SPLITS[split] or any(len(row) != 3 for row in rows):
        raise ValueError(f"{task}/{split} 记录数或 TSV 列数不符合基准格式")
    return rows


def read_records(path):
    records = []
    with ZipFile(path) as archive:
        revision = archive.comment.decode()
        for split in SPLITS:
            title_rows, discipline_rows, keyword_rows, category_rows = [
                read_task(archive, task, split) for task in TASKS
            ]
            for index, (title_row, discipline_row, keyword_row, category_row) in enumerate(
                zip(title_rows, discipline_rows, keyword_rows, category_rows), 1
            ):
                _, abstract, title = title_row
                _, discipline_abstract, label = discipline_row
                _, keyword_input, raw_keywords = keyword_row
                _, category_title, category = category_row
                if normalize(abstract) != normalize(discipline_abstract) or (
                    normalize(f"{abstract} {title}") != normalize(keyword_input)
                ) or normalize(title) != normalize(category_title):
                    raise ValueError(f"{split} 第 {index} 行跨任务文本未对齐")
                records.append(
                    {
                        "source_key": f"{split}-{index:04d}",
                        "split": split,
                        "abstract": abstract.strip(),
                        "title": title.strip(),
                        "discipline": label.strip(),
                        "category": category.strip(),
                        "keywords": [word.strip() for word in raw_keywords.split("_") if word.strip()],
                    }
                )
    return revision, records


def clean_records(records):
    labels = defaultdict(set)
    for record in records:
        labels[normalize(record["abstract"])].add(record["discipline"])

    seen = set()
    rejected = Counter()
    cleaned = []
    for record in records:
        normalized = normalize(record["abstract"])
        if not normalized or not record["title"] or not record["discipline"]:
            rejected["missing_fields"] += 1
        elif len(labels[normalized]) > 1:
            rejected["conflicting_discipline"] += 1
        elif normalized in seen:
            rejected["duplicate_abstract"] += 1
        else:
            seen.add(normalized)
            cleaned.append(record)
    return cleaned, rejected


def write_database(records):
    staging = DATABASE.with_suffix(".sqlite3.new")
    staging.unlink(missing_ok=True)
    with closing(sqlite3.connect(staging)) as db, db:
        db.executescript(
            """
            CREATE TABLE papers (
                id INTEGER PRIMARY KEY,
                source_key TEXT NOT NULL UNIQUE,
                abstract TEXT NOT NULL,
                title TEXT NOT NULL,
                discipline TEXT NOT NULL,
                keywords TEXT NOT NULL,
                split TEXT NOT NULL CHECK (split IN ('train', 'dev', 'test'))
            );
            CREATE INDEX papers_by_split ON papers(split);
            CREATE VIRTUAL TABLE papers_fts USING fts5(title_terms, abstract_terms);
            """
        )
        for rowid, record in enumerate(records, 1):
            db.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rowid, record["source_key"], record["abstract"], record["title"],
                    record["discipline"], json.dumps(record["keywords"], ensure_ascii=False),
                    record["split"],
                ),
            )
            if record["split"] == "train":
                db.execute(
                    "INSERT INTO papers_fts(rowid, title_terms, abstract_terms) VALUES (?, ?, ?)",
                    (rowid, " ".join(tokenize(record["title"])), " ".join(tokenize(record["abstract"]))),
                )
    staging.replace(DATABASE)


def write_examples(records, disciplines):
    examples = []
    for discipline in disciplines:
        sample = next(
            row for row in records
            if row["split"] == "test" and row["discipline"] == discipline
        )
        examples.append(sample)
    (DATA / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), "utf-8")


def main():
    parser = argparse.ArgumentParser(description="校验与导入 CSL 官方基准")
    parser.add_argument("--archive", type=Path, default=ROOT / ".work" / "csl-source.zip")
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        temp = args.archive.with_suffix(".part")
        with urlopen(ARCHIVE, timeout=60) as response, temp.open("wb") as target:
            copyfileobj(response, target, length=1024 * 1024)
        temp.replace(args.archive)

    revision, rows = read_records(args.archive)
    records, rejected = clean_records(rows)
    split_counts = Counter(row["split"] for row in records)
    frequencies = {
        split: Counter(row["discipline"] for row in records if row["split"] == split)
        for split in SPLITS
    }
    disciplines = [name for name, _ in frequencies["train"].most_common()]
    categories = defaultdict(set)
    for row in records:
        categories[row["discipline"]].add(row["category"])
    if any(len(values) != 1 or "" in values for values in categories.values()):
        raise ValueError("CSL 学科与官方门类标注不一致")
    discipline_categories = {name: next(iter(categories[name])) for name in disciplines}
    if len(disciplines) != 67 or len(set(discipline_categories.values())) != 13 or any(
        set(counts) != set(disciplines) for counts in frequencies.values()
    ):
        raise ValueError("清洗后的官方划分应各自覆盖 67 个学科和 13 个门类")
    examples = [
        name for name, _ in frequencies["train"].most_common()
        if frequencies["dev"][name] >= 10 and frequencies["test"][name] >= 10
    ][:5]
    examples += ["计算机科学与技术", "基础医学/临床医学", "教育学"]

    write_database(records)
    write_examples(records, examples)
    manifest = {
        "source": SOURCE, "revision": revision,
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "raw_split_counts": SPLITS, "retained_split_counts": dict(split_counts),
        "rejected": dict(rejected), "indexed_train_rows": split_counts["train"],
        "classification_disciplines": {
            name: {split: frequencies[split][name] for split in SPLITS}
            for name in disciplines
        },
        "discipline_categories": discipline_categories,
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2)
    (DATA / "manifest.json").write_text(payload, "utf-8")
    print(payload)


if __name__ == "__main__":
    main()
