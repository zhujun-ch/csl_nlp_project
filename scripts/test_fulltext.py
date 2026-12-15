import unittest
from io import BytesIO

from docx import Document

from app.fulltext import analyze_fulltext, document_text


TEXT = """城市轨道交通客流预测
摘 要：这里是旧摘要独有的紫罗兰。
另一行只在旧摘要中存在。
关键词：紫罗兰；蒲公英
1 引言
为解决早高峰客流预测偏差较大的问题，本研究分析城市轨道交通的历史客流。
工作日与周末的客流波动存在明显差异，早晚高峰的拥挤程度也会影响出行。
2 研究方法
本文采用滑动窗口构建客流特征，将天气信息与历史客流序列作为预测输入。
训练阶段按时间顺序划分数据，避免未来信息进入模型。
3 实验结果
结果表明，加入天气信息后，客流预测的平均误差降低了12.5%。
4 结论
综上，利用天气信息可以改善高峰时段的客流预测效果。
参考文献
[1] 紫罗兰与蒲公英的花期研究。"""


class FullTextTests(unittest.TestCase):
    def test_late_results_and_section_coverage(self):
        intro = "".join(
            f"已有研究采用不同的客流预测方法，第{i}组客流预测的平均误差下降了{i}%。"
            for i in range(1, 80)
        )
        result = analyze_fulltext(TEXT.replace("1 引言", "1 引言\n" + intro))
        self.assertIn("滑动窗口", result["summary"])
        self.assertIn("12.5%", result["summary"])
        self.assertIn("综上", result["summary"])
        self.assertLessEqual(len(result["summary"]), 360)

    def test_numeric_line_break(self):
        result = analyze_fulltext(TEXT.replace("降低了12.5%", "降低了\n12.5%"))
        self.assertIn("降低了12.5%", result["summary"])

    def test_summary_and_keywords_are_grounded(self):
        result = analyze_fulltext(TEXT)
        body = TEXT.split("1 引言")[1].split("参考文献")[0]
        self.assertIn("12.5%", result["summary"])
        self.assertLess(len(result["summary"]), len(body))
        self.assertIn("滑动窗口", result["summary"])
        self.assertTrue(result["keywords"])
        self.assertTrue(any("客流" in k["term"] for k in result["keywords"]))
        for item in result["keywords"]:
            self.assertIn(item["term"], body)
        self.assertNotIn("紫罗兰", result["summary"])
        self.assertEqual(result, analyze_fulltext(TEXT.replace("紫罗兰", "无关词")))

    def test_document(self):
        doc = Document()
        for line in TEXT.splitlines():
            doc.add_paragraph(line)
        buffer = BytesIO()
        doc.save(buffer)
        self.assertEqual(document_text(buffer.getvalue(), "docx"), TEXT)
        with self.assertRaises(ValueError):
            document_text(b"not a PDF", "pdf")

    def test_reject_missing_body(self):
        for text in ("", "。。。", "标题\n摘要：" + "只有摘要。" * 50 + "\n关键词：测试", "只有一个句子" * 30):
            with self.assertRaises(ValueError):
                analyze_fulltext(text)

    def test_plain_text_and_duplicates(self):
        text = TEXT.split("1 引言")[1].split("参考文献")[0]
        result = analyze_fulltext(text + "\n" + text)
        self.assertEqual(result["summary"].count("12.5%"), 1)
