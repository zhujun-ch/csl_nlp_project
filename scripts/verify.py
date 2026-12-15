import argparse
import json
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import MODELS, ROOT


def call(base, route, payload=None):
    request = Request(
        base + route,
        data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as error:
        response = error
    with response:
        body = json.load(response)
        return response.status, body, round((perf_counter() - started) * 1000, 1)


def main():
    parser = argparse.ArgumentParser(description="验证全文摘要、摘要分析和论文检索的正常和边界输入")
    parser.add_argument("--base-url", default="http://127.0.0.1:8842")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    status, health, _ = call(base, "/api/health")
    assert status == 200 and all(health.values()), f"系统未准备就绪: {health}"
    _, samples, _ = call(base, "/api/samples")
    sample = samples["items"][0]
    text = sample["abstract"]
    cases = []

    def check(name, route, payload, wanted, predicate):
        status, result, duration = call(base, route, payload)
        passed = status == wanted and predicate(result)
        cases.append(
            {
                "name": name, "route": route, "status": status, "expected_status": wanted,
                "elapsed_ms": duration, "passed": passed, "output": result,
            }
        )
        return result

    fulltext = (ROOT / "app/static/example.txt").read_text(encoding="utf-8")
    body = fulltext.split("1 引言", 1)[1]
    check(
        "全文：从正文生成摘要并提取关键词", "/api/summarize", {"text": fulltext}, 200,
        lambda value: 0 < len(value["summary"]) < len(body) and "72.5%" in value["summary"]
        and "以中文科技文献为对象" not in value["summary"]
        and "3 实验结果" in value["source_sections"]
        and 1 <= len(value["keywords"]) <= 10 and all(item["term"] in body for item in value["keywords"]),
    )
    check(
        "全文：正文分类及低分提示", "/api/classify?fulltext=true", {"text": fulltext}, 200,
        lambda value: value["source"] == "fulltext" and "test_metrics" not in value
        and value["prediction"]["candidates"][0]["label"] == "计算机科学与技术"
        and value["prediction"]["needs_review"],
    )
    check(
        "全文：只有原摘要，缺少正文", "/api/summarize", {"text": "摘要：" + text}, 422,
        lambda value: "正文不足" in value["detail"],
    )
    check(
        "全文：超长输入", "/api/summarize", {"text": "文" * 100001}, 422,
        lambda value: "100000" in value["detail"],
    )
    top = check(
        "关键词：有效摘要", "/api/keywords", {"text": text, "top_k": 5}, 200,
        lambda value: len(value["items"]) == 5 and all(
            first["weight"] >= second["weight"]
            for first, second in zip(value["items"], value["items"][1:])
        ),
    )
    check("关键词：纯标点", "/api/keywords", {"text": "！？。"}, 422, lambda value: "有效文字" in value["detail"])
    check(
        "关键词：过滤片段和通用词，保留技术缩写", "/api/keywords",
        {"text": "并行化 GPU DPM 重新 实现", "top_k": 8}, 200,
        lambda value: {item["term"] for item in value["items"]} == {"并行", "gpu", "dpm"},
    )
    check("关键词：仅有单字符", "/api/keywords", {"text": "化 化"}, 200, lambda value: value["items"] == [])
    check(
        "关键词：识别完整术语", "/api/keywords", {"text": fulltext.splitlines()[1].split("：")[1]}, 200,
        lambda value: value["method"] == "phrase"
        and {"文本分类", "文献检索"} <= {item["term"] for item in value["items"]},
    )
    check(
        "分类：学科和门类覆盖", "/api/stats", None, 200,
        lambda value: len(value["classification_disciplines"]) == 67
        and value["classification_category_count"] == 13
        and all(row["in_classifier"] and row["category"] for row in value["disciplines"]),
    )
    check(
        "分类：带参考学科的摘要", "/api/classify", {"text": text}, 200,
        lambda value: len(set(value["disciplines"])) == 67 and all(
            len(value[f"{model}_scores"]) == 67 and value[model] == value[f"{model}_scores"][0]["label"]
            for model in ("svm", "textcnn")
        ) and len(value["prediction"]["candidates"]) == 3
        and all(item["category"] and item["label"] in value["disciplines"] for item in value["prediction"]["candidates"])
        and isinstance(value["prediction"]["needs_review"], bool)
        and value["test_metrics"]["accuracy"] <= value["test_metrics"]["top3_accuracy"],
    )
    check("分类：空白摘要", "/api/classify", {"text": "  "}, 422, lambda value: "请输入摘要" in value["detail"])
    required_title_terms = (
        ("开菲尔", "酵母菌", "分离", "发酵") if sample["source_key"] == "test-0013" else ()
    )
    check(
        "标题：带原标题的摘要", "/api/title", {"text": text}, 200,
        lambda value: (
            len(value["title"]) >= 4
            and value["title"] != text
            and "[unused" not in value["title"]
            and "研究研究" not in value["title"]
            and all(term in value["title"] for term in required_title_terms)
        ),
    )
    check(
        "标题：完整读取超过旧上限的摘要", "/api/title", {"text": text * 2}, 200,
        lambda value: value["input_limit"] == 512 and not value["truncated"] and bool(value["title"]),
    )
    check(
        "标题：超长摘要", "/api/title", {"text": "论文摘要" * 401}, 422,
        lambda value: "1600" in value["detail"],
    )
    search_term = top.get("items", [{"term": "食品"}])[0]["term"]
    check(
        "检索：点击真实关键词", "/api/search", {"query": search_term, "limit": 5}, 200,
        lambda value: 1 <= len(value["items"]) <= 5 and all(
            hit["source_key"].startswith("train-") for hit in value["items"]
        ),
    )
    check(
        "检索：无匹配词", "/api/search", {"query": "zzqxnosuchpaperterm2026"}, 200,
        lambda value: value["items"] == [],
    )
    for name, route, payload in (
        ("论文库", "/api/papers/browse?limit=1", None),
        ("检索", "/api/search", {"query": "研究", "limit": 1}),
    ):
        _, first, _ = call(base, route, payload)
        offset = first["total"] - 1
        check(
            f"{name}：最后一条记录", route if payload else f"{route}&offset={offset}",
            {**payload, "offset": offset} if payload else None, 200,
            lambda value: len(value["items"]) == 1 and not value["has_more"]
            and value["total"] == first["total"],
        )

    report = {
        "sample": sample, "search_term": search_term, "health": health,
        "passed": sum(case["passed"] for case in cases), "total": len(cases), "cases": cases,
    }
    path = MODELS / "verification.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    for case in cases:
        print(f"{'PASS' if case['passed'] else 'FAIL'} {case['name']} HTTP {case['status']} {case['elapsed_ms']} ms")
    print(f"{report['passed']}/{report['total']} cases passed")
    if report["passed"] != report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
