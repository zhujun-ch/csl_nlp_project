import re
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.shared import Pt
from lxml.etree import XMLSyntaxError


DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MAX_UPLOAD = 10 * 1024 * 1024
MAX_EXPANDED = 64 * 1024 * 1024
ABSTRACT_SIGNALS = (
    ("目的", r"目的|旨在|为了解|为探究|为研究|针对", "交代要解决的问题或研究目标。"),
    ("方法", r"方法|采用|利用|选取|构建|通过.{1,24}(?:分析|实验|测定|比较)", "说明使用的数据、材料或研究方法。"),
    ("结果", r"结果|发现|表明|显示|提高了|降低了", "写明主要结果，能量化时给出关键数据。"),
    ("结论", r"结论|综上|由此可知|可为.{1,24}提供|具有.{1,16}(?:意义|价值)", "说明结果支持的结论或适用范围。"),
)
BODY = ("正文", WD_ALIGN_PARAGRAPH.JUSTIFY, 24, 1.5, "宋体", 12)
PARAGRAPH_RULES = {
    "normal": BODY,
    "bodytext": BODY,
    "正文": BODY,
    "title": ("标题", WD_ALIGN_PARAGRAPH.CENTER, 0, None, "黑体", 18),
    "heading1": ("一级标题", WD_ALIGN_PARAGRAPH.LEFT, 0, None, "黑体", 14),
}
STYLE_NAMES = {"标题": "title", "标题1": "heading1"}
FONT_THEME_ATTRIBUTES = ("asciiTheme", "hAnsiTheme", "eastAsiaTheme")
CHARACTER_INDENT_ATTRIBUTES = ("firstLineChars", "hangingChars")


def review_abstract(text):
    length = sum(not char.isspace() for char in text)
    parts = re.split(r"[。！？!?；;\n]+|(?<!\d)\.|\.(?!\d)", text)
    return {
        "length": length,
        "sentences": sum(any(char.isalnum() for char in part) for part in parts),
        "structure": [
            {"label": label, "found": bool(re.search(pattern, text)), "suggestion": suggestion}
            for label, pattern, suggestion in ABSTRACT_SIGNALS
        ],
    }


def open_docx(content):
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if (
                sum(item.file_size for item in entries) > MAX_EXPANDED
                or any(item.flag_bits & 1 for item in entries)
            ):
                raise ValueError("文档解压后超过 64 MB，或包含加密内容。")
        document = Document(BytesIO(content))
        if document.part.content_type != (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
        ):
            raise ValueError("请选择标准的 .docx 文档。")
        return document
    except (BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError, NotImplementedError) as error:
        raise ValueError("无法读取该文件，请用 Word 另存为有效的 .docx 后重试。") from error


def check_run_font(run, chinese, size, repair):
    fonts = run._r.rPr.rFonts if run._r.rPr is not None else None
    properties = {"eastAsia": chinese, "ascii": "Times New Roman", "hAnsi": "Times New Roman"}
    match = (
        fonts is not None
        and all(fonts.get(qn(f"w:{key}")) == value for key, value in properties.items())
        and all(fonts.get(qn(f"w:{key}")) is None for key in FONT_THEME_ATTRIBUTES)
        and run.font.size == Pt(size)
    )
    if repair and not match:
        fonts = run._r.get_or_add_rPr().get_or_add_rFonts()
        for key, value in properties.items():
            fonts.set(qn(f"w:{key}"), value)
        for key in FONT_THEME_ATTRIBUTES:
            fonts.attrib.pop(qn(f"w:{key}"), None)
        run.font.size = Pt(size)
    return match


def inspect_format(document, repair=False):
    issues = []
    checked = 0
    skipped = 0
    for number, paragraph in enumerate(document.paragraphs, 1):
        if not paragraph.text.strip():
            continue
        style = paragraph.style
        style_name = "".join((style.name or "").lower().split())
        rule = PARAGRAPH_RULES.get(style.style_id.lower()) or PARAGRAPH_RULES.get(
            STYLE_NAMES.get(style_name, style_name)
        )
        complex_content = paragraph._p.xpath(
            "./w:pPr/w:numPr | .//w:drawing | .//w:pict | .//w:fldSimple | .//w:fldChar | .//m:oMath"
            " | .//w:hyperlink | .//w:ins | .//w:del"
        )
        if rule is None or complex_content:
            skipped += 1
            continue

        checked += 1
        label, alignment, indent, line_spacing, chinese, size = rule
        checks = [("alignment", alignment, "对齐方式"), ("first_line_indent", Pt(indent), "首行缩进")]
        if line_spacing is not None:
            checks.append(("line_spacing", line_spacing, "行距"))
        changes = []
        for name, expected, description in checks:
            attributes = (
                paragraph._p.xpath("./w:pPr/w:ind/@w:firstLineChars | ./w:pPr/w:ind/@w:hangingChars")
                if name == "first_line_indent" else []
            )
            if getattr(paragraph.paragraph_format, name) != expected or attributes:
                changes.append(description)
                if repair:
                    setattr(paragraph.paragraph_format, name, expected)
                    if attributes:
                        for key in CHARACTER_INDENT_ATTRIBUTES:
                            paragraph._p.pPr.ind.attrib.pop(qn(f"w:{key}"), None)
        fonts_match = [check_run_font(run, chinese, size, repair) for run in paragraph.runs if run.text.strip()]
        if not all(fonts_match):
            changes.append(f"字体或字号（中文{chinese}，西文 Times New Roman，{size} 磅）")
        if changes:
            issues.append({
                "paragraph": number, "role": label, "excerpt": paragraph.text.strip()[:64], "changes": changes,
            })
    return {"checked": checked, "skipped": skipped, "issues": issues}


def format_docx(content, repair):
    document = open_docx(content)
    report = inspect_format(document, repair)
    if not repair or not report["issues"]:
        return report, content
    document.core_properties.last_modified_by = "HONGJI DU"
    output = BytesIO()
    document.save(output)
    return report, output.getvalue()
