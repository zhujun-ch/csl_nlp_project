import json
from contextlib import asynccontextmanager

# PyCharm can run this file as a script, without a package or project root on sys.path.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "app"

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import MODELS, ROOT
from .classifiers import CNN_FILE, SVM_FILE, extract_keywords, predict_discipline, use_phrase_ranker
from .corpus import (
    DATABASE,
    browse_papers,
    corpus_stats,
    get_paper,
    load_examples,
    random_paper,
    search_papers,
)
from .fulltext import MAX_TEXT, analyze_fulltext, body_text, document_text
from .title import TITLE_MODEL, generate_titles, load_title_model
from .writing import DOCX_TYPE, MAX_UPLOAD, format_docx, review_abstract


STATIC = ROOT / "app" / "static"
MAX_ABSTRACT = 1600
MAX_OFFSET = 2**63 - 1  # SQLite OFFSET uses a signed 64-bit integer.


@asynccontextmanager
async def model_runtime(app):
    torch.set_num_threads(4)
    yield


app = FastAPI(title="中文论文摘要分析", lifespan=model_runtime)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class AbstractInput(BaseModel):
    text: str


class KeywordInput(AbstractInput):
    top_k: int = Field(default=5, ge=1, le=10)


class SearchInput(BaseModel):
    query: str
    limit: int = Field(default=5, ge=1, le=20)
    offset: int = Field(default=0, ge=0, le=MAX_OFFSET)
    discipline: str | None = None


def checked_text(value, label, maximum):
    text = value.strip()
    if not text:
        raise HTTPException(422, f"请输入{label}。")
    if len(text) > maximum:
        raise HTTPException(422, f"{label}最多允许 {maximum} 个字符。")
    if not any(char.isalnum() for char in text):
        raise HTTPException(422, f"{label}中没有有效文字。")
    return text


@app.exception_handler(FileNotFoundError)
async def missing_artifact(request: Request, error: FileNotFoundError):
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {
        "database": DATABASE.is_file(),
        "keywords": SVM_FILE.is_file(),
        "classification": SVM_FILE.is_file() and CNN_FILE.is_file(),
        "generation": (TITLE_MODEL / "model.safetensors").is_file(),
    }


@app.get("/api/samples")
def samples():
    return {"items": load_examples()}


@app.post("/api/keywords")
def keywords(payload: KeywordInput):
    text = checked_text(payload.text, "摘要", MAX_ABSTRACT)
    return {
        "items": extract_keywords(text, payload.top_k),
        "method": "phrase" if use_phrase_ranker(text) else "tfidf",
    }


@app.post("/api/classify")
def classify(payload: AbstractInput, fulltext: bool = False):
    if fulltext:
        _, sections, _ = body_text(checked_text(payload.text, "论文正文", MAX_TEXT))
        text = checked_text(" ".join(part for _, part in sections), "论文正文", MAX_TEXT)
    else:
        text = checked_text(payload.text, "摘要", MAX_ABSTRACT)
    try:
        result = predict_discipline(text)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if fulltext:
        return {**result, "source": "fulltext"}
    metrics_path = MODELS / "classification_metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("labels") == result["disciplines"]:
            result["test_macro_f1"] = {key: metrics[key]["macro_f1"] for key in ("svm", "textcnn")}
            if "combined" in metrics:
                result["test_metrics"] = {
                    key: metrics["combined"][key] for key in ("accuracy", "top3_accuracy", "category_accuracy")
                }
    return result


@app.post("/api/title")
def title(payload: AbstractInput):
    text = checked_text(payload.text, "摘要", MAX_ABSTRACT)
    tokenizer, model, device = load_title_model()
    return generate_titles([text], tokenizer, model, device)[0]


@app.post("/api/writing/review")
def writing_review(payload: AbstractInput):
    text = checked_text(payload.text, "摘要", MAX_ABSTRACT)
    return {**review_abstract(text), "keywords": extract_keywords(text, top_k=5)}


async def read_upload(request):
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_UPLOAD:
            raise HTTPException(413, "文件大小不能超过 10 MB。")
        content.extend(chunk)
    return bytes(content)


@app.post("/api/document")
async def document(request: Request):
    kind = {DOCX_TYPE: "docx", "application/pdf": "pdf"}.get(request.headers.get("content-type", "").split(";")[0])
    if not kind:
        raise HTTPException(415, "请选择 .docx 或文字版 PDF 文件。")
    content = await read_upload(request)
    try:
        return {"text": await run_in_threadpool(document_text, content, kind)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/summarize")
def summarize(payload: AbstractInput):
    text = checked_text(payload.text, "论文正文", MAX_TEXT)
    try:
        return analyze_fulltext(text)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/writing/format")
async def writing_format(request: Request, repair: bool = False):
    if request.headers.get("content-type", "").split(";")[0] not in {DOCX_TYPE, "application/octet-stream"}:
        raise HTTPException(415, "请上传 .docx 格式的 Word 文档。")
    content = await read_upload(request)
    try:
        report, output = await run_in_threadpool(format_docx, content, repair)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not repair:
        return report
    return Response(
        content=output,
        media_type=DOCX_TYPE,
        headers={"Content-Disposition": 'attachment; filename="paper-revised.docx"'},
    )


@app.post("/api/search")
def search(payload: SearchInput):
    query = checked_text(payload.query, "查询关键词", 120)
    return search_papers(query, payload.limit, payload.discipline or None, payload.offset)


@app.get("/api/papers/browse")
def papers_browse(
    q: str = Query(default="", max_length=120),
    discipline: str | None = Query(default=None),
    split: str = Query(default="all"),
    only_classified: bool = Query(default=False),
    limit: int = Query(default=12, ge=1, le=30),
    offset: int = Query(default=0, ge=0, le=MAX_OFFSET),
):
    return browse_papers(
        query=q,
        discipline=discipline or None,
        split=split,
        only_classified=only_classified,
        limit=limit,
        offset=offset,
    )


@app.get("/api/papers/random")
def papers_random(
    discipline: str | None = Query(default=None),
    split: str = Query(default="test"),
    only_classified: bool = Query(default=True),
    exclude: str | None = Query(default=None),
):
    item = random_paper(
        discipline=discipline or None,
        split=split,
        only_classified=only_classified,
        exclude_key=exclude or None,
    )
    if not item:
        raise HTTPException(404, "未找到符合条件的论文。")
    return item


@app.get("/api/papers/{source_key}")
def paper_detail(source_key: str):
    item = get_paper(source_key)
    if not item:
        raise HTTPException(404, f"未找到论文 {source_key}。")
    return item


@app.get("/api/stats")
def stats():
    return corpus_stats()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8842)
