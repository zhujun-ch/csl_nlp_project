import json
import sqlite3
from contextlib import closing
from functools import cache

from . import DATA, MODELS
from .text import normalize, tokenize


DATABASE = DATA / "csl.sqlite3"
VALID_SPLITS = {"train", "dev", "test"}


def connect_corpus():
    if not DATABASE.is_file():
        raise FileNotFoundError("语料库尚未准备，请运行 python -m scripts.prepare_data")
    db = sqlite3.connect(f"{DATABASE.as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


@cache
def classification_disciplines():
    metrics = MODELS / "classification_metrics.json"
    if metrics.is_file():
        data = json.loads(metrics.read_text(encoding="utf-8"))
        labels = data.get("labels")
        if isinstance(labels, list) and labels:
            return labels
    manifest = DATA / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        disciplines = data.get("classification_disciplines")
        if isinstance(disciplines, dict) and disciplines:
            return list(disciplines.keys())
    return []


def _parse_keywords(raw):
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _escape_like(value):
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_excerpt(abstract, matched, window=156):
    if not abstract:
        return ""
    abstract_lower = abstract.lower()
    positions = [abstract_lower.find(term.lower()) for term in matched if term]
    first_match = min((pos for pos in positions if pos >= 0), default=0)
    start = max(0, first_match - 36)
    end = start + window
    return ("…" if start else "") + abstract[start:end] + ("…" if end < len(abstract) else "")


def _format_paper(row, query_terms=None):
    cls_set = set(classification_disciplines())
    abstract = normalize(row["abstract"])
    title = normalize(row["title"])
    keywords = _parse_keywords(row["keywords"]) if "keywords" in row.keys() else []
    searchable = f"{title} {abstract} {' '.join(keywords)}".lower()
    matched = [term for term in (query_terms or []) if term and term.lower() in searchable]
    return {
        "source_key": row["source_key"],
        "split": row["split"] if "split" in row.keys() else "train",
        "title": title,
        "abstract": abstract,
        "discipline": row["discipline"],
        "keywords": keywords,
        "excerpt": _build_excerpt(abstract, matched),
        "matched_terms": matched,
        "in_classifier": row["discipline"] in cls_set,
    }


def papers(split):
    with closing(connect_corpus()) as db:
        return db.execute("SELECT * FROM papers WHERE split = ? ORDER BY id", (split,)).fetchall()


def corpus_stats():
    cls_disciplines = classification_disciplines()
    cls_set = set(cls_disciplines)
    manifest = DATA / "manifest.json"
    categories = json.loads(manifest.read_text(encoding="utf-8")).get("discipline_categories", {}) if manifest.is_file() else {}
    with closing(connect_corpus()) as db:
        rows = db.execute(
            """
            SELECT
                discipline,
                COUNT(*) AS n,
                SUM(CASE WHEN split = 'train' THEN 1 ELSE 0 END) AS indexed_n
            FROM papers
            GROUP BY discipline
            ORDER BY n DESC
            """
        ).fetchall()
        split_rows = db.execute(
            "SELECT split, COUNT(*) AS n FROM papers GROUP BY split"
        ).fetchall()
    splits = {row["split"]: row["n"] for row in split_rows}
    total = sum(row["n"] for row in rows)
    return {
        "total": total,
        "indexed_total": splits.get("train", 0),
        "splits": splits,
        "discipline_count": len(rows),
        "classification_disciplines": cls_disciplines,
        "classification_category_count": len({categories[name] for name in cls_disciplines if name in categories}),
        "disciplines": [
            {
                "name": r["discipline"],
                "category": categories.get(r["discipline"]),
                "count": r["n"],
                "indexed_count": r["indexed_n"],
                "in_classifier": r["discipline"] in cls_set,
            }
            for r in rows
        ],
    }


def search_papers(query, limit, discipline=None, offset=0):
    terms = list(dict.fromkeys(tokenize(query)))[:10]
    if not terms:
        return {"items": [], "total": 0, "has_more": False}
    expression = " OR ".join(f'"{term}"' for term in terms)
    with closing(connect_corpus()) as db:
        total = db.execute(
            """
            SELECT COUNT(*)
            FROM papers_fts JOIN papers p ON p.id = papers_fts.rowid
            WHERE papers_fts MATCH ? AND (? IS NULL OR p.discipline = ?)
            """,
            (expression, discipline, discipline),
        ).fetchone()[0]
        hits = db.execute(
            """
            SELECT p.source_key, p.split, p.title, p.abstract, p.discipline, p.keywords
            FROM papers_fts JOIN papers p ON p.id = papers_fts.rowid
            WHERE papers_fts MATCH ? AND (? IS NULL OR p.discipline = ?)
            ORDER BY bm25(papers_fts, 2.0, 1.0), p.id
            LIMIT ? OFFSET ?
            """,
            (expression, discipline, discipline, limit + 1, offset),
        ).fetchall()
    has_more = len(hits) > limit
    results = [_format_paper(hit, terms) for hit in hits[:limit]]
    return {"items": results, "total": total, "has_more": has_more}


def browse_papers(query="", discipline=None, split="all", only_classified=False, limit=12, offset=0):
    raw_query = normalize(query or "")
    where_clauses = []
    params = []

    if split in VALID_SPLITS:
        where_clauses.append("p.split = ?")
        params.append(split)

    if discipline:
        where_clauses.append("p.discipline = ?")
        params.append(discipline)
    if only_classified:
        cls_list = classification_disciplines()
        if cls_list:
            placeholders = ", ".join("?" for _ in cls_list)
            where_clauses.append(f"p.discipline IN ({placeholders})")
            params.extend(cls_list)

    if not raw_query:
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        order_sql = (
            "ORDER BY CASE p.split WHEN 'test' THEN 0 WHEN 'dev' THEN 1 ELSE 2 END, p.id"
        )
        with closing(connect_corpus()) as db:
            total = db.execute(f"SELECT COUNT(*) FROM papers p {where_sql}", params).fetchone()[0]
            rows = db.execute(
                f"""
                SELECT p.source_key, p.split, p.title, p.abstract, p.discipline, p.keywords
                FROM papers p
                {where_sql}
                {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, limit + 1, offset],
            ).fetchall()
        has_more = len(rows) > limit
        return {
            "items": [_format_paper(row) for row in rows[:limit]],
            "total": total,
            "has_more": has_more,
        }

    # Build query terms: combine tokenized terms + raw phrase (useful for exact titles / source_key)
    tokens = list(dict.fromkeys(tokenize(raw_query)))[:6]
    terms = list(dict.fromkeys([*tokens, raw_query])) if len(raw_query) <= 30 else (tokens or [raw_query[:30]])
    search_terms = terms[:6]

    # Match any term against source_key, title, abstract, or keywords; score by relevance
    match_parts = []
    match_params = []
    score_parts = []
    score_params = []

    raw_like = f"%{_escape_like(raw_query)}%"
    score_parts.append("(CASE WHEN p.source_key LIKE ? ESCAPE '\\' THEN 120 ELSE 0 END)")
    score_params.append(raw_like)
    score_parts.append("(CASE WHEN p.title LIKE ? ESCAPE '\\' THEN 35 ELSE 0 END)")
    score_params.append(raw_like)
    score_parts.append("(CASE WHEN p.keywords LIKE ? ESCAPE '\\' THEN 20 ELSE 0 END)")
    score_params.append(raw_like)

    for term in search_terms:
        like = f"%{_escape_like(term)}%"
        match_parts.append(
            "(p.source_key LIKE ? ESCAPE '\\' OR p.title LIKE ? ESCAPE '\\' "
            "OR p.keywords LIKE ? ESCAPE '\\' OR p.abstract LIKE ? ESCAPE '\\')"
        )
        match_params.extend([like, like, like, like])
        score_parts.append("(CASE WHEN p.title LIKE ? ESCAPE '\\' THEN 10 ELSE 0 END)")
        score_params.append(like)
        score_parts.append("(CASE WHEN p.keywords LIKE ? ESCAPE '\\' THEN 6 ELSE 0 END)")
        score_params.append(like)
        score_parts.append("(CASE WHEN p.abstract LIKE ? ESCAPE '\\' THEN 3 ELSE 0 END)")
        score_params.append(like)

    where_clauses.append("(" + " OR ".join(match_parts) + ")")
    all_where_params = [*params, *match_params]
    where_sql = "WHERE " + " AND ".join(where_clauses)
    score_expr = " + ".join(score_parts)

    with closing(connect_corpus()) as db:
        total = db.execute(
            f"SELECT COUNT(*) FROM papers p {where_sql}",
            all_where_params,
        ).fetchone()[0]
        rows = db.execute(
            f"""
            SELECT p.source_key, p.split, p.title, p.abstract, p.discipline, p.keywords,
                   ({score_expr}) AS relevance
            FROM papers p
            {where_sql}
            ORDER BY relevance DESC,
                     CASE p.split WHEN 'test' THEN 0 WHEN 'dev' THEN 1 ELSE 2 END,
                     p.id
            LIMIT ? OFFSET ?
            """,
            [*score_params, *all_where_params, limit + 1, offset],
        ).fetchall()

    has_more = len(rows) > limit
    highlight_terms = tokens if tokens else [raw_query]
    return {
        "items": [_format_paper(row, highlight_terms) for row in rows[:limit]],
        "total": total,
        "has_more": has_more,
    }


def random_paper(discipline=None, split="test", only_classified=True, exclude_key=None):
    where_clauses = []
    params = []

    if split in VALID_SPLITS:
        where_clauses.append("split = ?")
        params.append(split)

    if discipline:
        where_clauses.append("discipline = ?")
        params.append(discipline)
    if only_classified:
        cls_list = classification_disciplines()
        if cls_list:
            placeholders = ", ".join("?" for _ in cls_list)
            where_clauses.append(f"discipline IN ({placeholders})")
            params.extend(cls_list)

    def _query(extra_exclude=True):
        clauses = list(where_clauses)
        values = list(params)
        if extra_exclude and exclude_key:
            clauses.append("source_key != ?")
            values.append(exclude_key)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with closing(connect_corpus()) as db:
            return db.execute(
                f"SELECT source_key, split, title, abstract, discipline, keywords FROM papers {where_sql} ORDER BY RANDOM() LIMIT 1",
                values,
            ).fetchone()

    row = _query(extra_exclude=True) or _query(extra_exclude=False)
    return _format_paper(row) if row else None


def get_paper(source_key):
    with closing(connect_corpus()) as db:
        row = db.execute(
            "SELECT source_key, split, title, abstract, discipline, keywords FROM papers WHERE source_key = ?",
            (source_key,),
        ).fetchone()
    return _format_paper(row) if row else None


def load_examples():
    path = DATA / "examples.json"
    if not path.is_file():
        return []
    cls_set = set(classification_disciplines())
    items = json.loads(path.read_text(encoding="utf-8"))
    for item in items:
        item.setdefault("in_classifier", item.get("discipline") in cls_set)
    return items
