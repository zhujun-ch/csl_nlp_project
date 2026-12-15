"""Local extractive summaries and keywords for Chinese paper bodies."""
import re
from collections import Counter
from io import BytesIO

import jieba
from jieba.analyse import extract_tags
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .keyphrases import MODEL as KEYPHRASE_MODEL, rank_phrases
from .text import STOPWORDS, normalize
from .writing import open_docx


MAX_TEXT = 100_000
ABSTRACT = re.compile(r"^(?:[【\[]\s*摘\s*要\s*[】\]]|摘\s*要(?=[:\s]|$)|abstract\b)", re.I)
KEYWORDS = re.compile(r"^(?:[【\[]?关\s*键\s*[词字](?=[:\s】\]]|$)|key\s*words?\b)", re.I)
END = re.compile(r"^(?:\d+[.、 ]*)?(?:参\s*考\s*文\s*献|致\s*谢|references|acknowledgments)\s*(?:$|:|\[1\])", re.I)
HEADING = re.compile(
    r"^(?:(?:第[一二三四五六七八九十\d]+[章节]|\d+(?:\.\d+)*[.、 ]*|[一二三四五六七八九十]+[、.])"
    r"\s*[^。!?！？,，;；:]{1,28}|引言|绪论|前言|研究背景|研究方法|材料与方法|实验结果|结果与讨论|讨论|结论|总结)[:：]?$"
)
SECTION_ROLES = ("引言|绪论|背景|前言|目的", "方法|设计|材料|技术路线", "结果|性能评估", "讨论|结论|小结|总结")
GENERIC = STOPWORDS | set(
    "本文 研究 本文研究 作者 读者 文章 结果表明 综上 发现 方法 目的 结论 论文 分析 实验 讨论 "
    "不同 主要 可能 相关 问题 方面 一定 能够 实际 提出".split()
)
SIGNALS = (
    re.compile(r"针对|旨在|为解决|为了|目的是|探究|研究目的"),
    re.compile(r"采用|利用|选取|构建|设计了|通过|提出了"),
    re.compile(r"结果表明|结果显示|发现|达到|提高|下降|降低|增长|\d(?:\.\d+)?%"),
    re.compile(r"综上|由此可见|由此可知|说明了|可为|提供了|有助于"),
)


def document_text(content, kind):
    if kind == "docx":
        document = open_docx(content)
        text = "\n".join(p.text for p in document.paragraphs)
    else:
        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("请先解除 PDF 的密码保护。")
            pages = []
            length = 0
            for page in reader.pages:
                part = page.extract_text() or ""
                length += len(part)
                if length > MAX_TEXT:
                    break
                pages.append(part)
        except (PyPdfError, OSError, IndexError, KeyError) as error:
            raise ValueError("无法解析 PDF，请重新导出或粘贴正文。") from error
        if length > MAX_TEXT:
            raise ValueError("文档超过 10 万字符，请分段粘贴正文。")
        text = "\n".join(pages)
    if not re.search(r"[\u3400-\u9fff]{2}", text):
        raise ValueError("没有读到中文正文。扫描件请先做 OCR，或直接粘贴文字。")
    if len(text) > MAX_TEXT:
        raise ValueError("文档超过 10 万字符，请分段粘贴正文。")
    return text


def body_text(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sections = []
    heading = ""
    title = ""
    in_abstract = False
    excluded = []
    for index, line in enumerate(lines):
        label = normalize(line)
        if END.match(label):
            excluded.append("文末资料")
            break
        if ABSTRACT.match(label) and index < 30:
            in_abstract = True
            sections.clear()
            heading = ""
            if "作者摘要" not in excluded:
                excluded.append("作者摘要")
            continue
        if KEYWORDS.match(label) and (in_abstract or index < 30):
            in_abstract = False
            if "作者关键词" not in excluded:
                excluded.append("作者关键词")
            continue
        if HEADING.match(label) and not re.match(r"^\d+(?:[.,]\d+%|%|年)", label):
            in_abstract = False
            heading = label
            continue
        if in_abstract or label.isdecimal():
            continue
        if index == 0 and len(line) <= 70 and not re.search(r"[。！？.!?，,；;]", line):
            title = line
            continue
        if not sections or sections[-1][0] != heading:
            sections.append((heading, []))
        sections[-1][1].append(line)
    # Join soft PDF line breaks within a section, never across headings.
    return title, [(name, "".join(lines)) for name, lines in sections], excluded


def body_terms(body, title):
    tags = extract_tags(body, topK=80, withWeight=True, allowPOS=("n", "vn", "nz", "nt", "eng", "ns", "nr", "j", "l", "v"))
    scores = {term: weight for term, weight in tags if term not in GENERIC and len(term) <= 24 and term in body}
    # Repeated adjacent technical terms often form a more useful search phrase.
    words = jieba.lcut(body)
    pairs = Counter((a, b) for a, b in zip(words, words[1:]) if a in scores and b in scores)
    title_phrases = set(re.split(r"[的和与及、\s]", title))
    for (a, b), count in pairs.items():
        if (count >= 2 or a + b in title_phrases) and a != b and len(a + b) <= 12:
            scores[a + b] = min(scores[a], scores[b]) * 1.5
    return scores


def summarize(sections, terms):
    origins = {}
    for heading, text in sections:
        for sentence in re.split(r"(?<=[。！？!?])|(?<=\.)(?!\d)", text):
            sentence = sentence.strip()
            if len(sentence) >= 10 and re.search(r"[\u3400-\u9fff]", sentence):
                origins.setdefault(sentence, heading)
    sentences = list(origins)
    length = sum(len(text) for _, text in sections)
    if length < 80 or len(sentences) < 2:
        raise ValueError("正文不足。请提供至少 80 个字符、两句以上的中文正文，并保留句末标点。")
    budget = min(360, max(100, int(length * .72)))
    features = [set(zip(s, s[1:])) for s in sentences]
    signals = [{i for i, pattern in enumerate(SIGNALS) if pattern.search(s)} for s in sentences]
    roles = [next((i for i, pattern in enumerate(SECTION_ROLES) if re.search(pattern, heading)), None)
             for heading in origins.values()]
    focus = sorted(terms, key=terms.get, reverse=True)[:20]
    relevance = [sum(term in s for term in focus) / len(s) ** .5 for s in sentences]
    chosen = []
    covered = set()
    remaining = list(range(len(sentences)))

    def score(i):
        role = roles[i]
        cues = {role} if role is not None else signals[i]
        new = cues - covered
        return (relevance[i] + 2 * bool(new) + (2 in new) + .6 * (1 in new)
                + .8 * (role in signals[i]) + .4 * (i in (0, len(sentences) - 1)))

    while remaining and len(chosen) < min(6, len(sentences) - 1):
        remaining = [i for i in remaining if len(sentences[i]) <= budget]
        if not remaining:
            break
        i = max(remaining, key=score)
        chosen.append(i)
        covered.update({roles[i]} if roles[i] is not None else signals[i])
        budget -= len(sentences[i])
        remaining = [j for j in remaining if len(features[i] & features[j]) / len(features[i] | features[j]) <= .55]
    if not chosen:
        raise ValueError("没有找到长度合适的完整句子。请检查标点和 PDF 换行。")
    selected = [sentences[i] for i in sorted(chosen)]
    return "".join(selected), [origins[s] for s in selected]


def analyze_fulltext(text):
    title, sections, excluded = body_text(text)
    body = "".join(text for _, text in sections)
    scores = body_terms(body, title)
    summary, sources = summarize(sections, scores)
    # The supervised ranker was trained on abstracts. Only admit literal body spans.
    if KEYPHRASE_MODEL.is_file() and scores:
        scale = max(scores.values())
        for item in rank_phrases(summary, 10):
            term = item["term"]
            if term in body and term not in GENERIC and len(term) >= 3:
                scores[term] = scores.get(term, 0) + scale * item["weight"]
    for term in scores:
        scores[term] *= 1 + (1.7 if len(term) >= 4 else .5) * (term in title) + .3 * (term in summary)
    ranked = []
    for term in sorted(scores, key=scores.get, reverse=True):
        if not any(term in other for other in ranked):
            ranked.append(term)
        if len(ranked) == 10:
            break
    return {
        "summary": summary, "body_length": len(body), "excluded": excluded,
        "source_sections": list(dict.fromkeys(name for name in sources if name)),
        "keywords": [{"term": term, "weight": round(scores[term], 5)} for term in ranked],
    }
