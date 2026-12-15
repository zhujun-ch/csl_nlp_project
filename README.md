# 中文论文工具箱

从论文正文抽取摘要，或直接输入已有摘要，提取关键词、识别学科、生成标题，再按关键词检索相关论文。写作页支持摘要自查和 Word 格式检查。

[运行资源](https://github.com/zhujun-ch/csl_nlp_project/releases/tag/v1.0.0)

## Windows 本地运行

1. 下载源码并解压，再下载上方 Release 的 csl-runtime.zip。解压到项目根目录，与现有 data 文件夹合并。确认存在 data/csl.sqlite3 和 models/t5_title/model.safetensors。
2. 本机验证环境为 Python 3.10.21。在项目根目录用 PowerShell 执行以下命令。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

3. 打开 [本地首页](http://127.0.0.1:8842/)，进入全文摘要并载入示例正文。点击生成后，检查关键词和摘要来源章节，再继续分类和拟题。文字版 PDF 和 DOCX 最大 10 MB，扫描件需要先做文字识别。

![全文摘要示例](docs/fulltext.png)

## 验证

保持服务运行，在项目目录另开终端。接口检查会更新 models/verification.json。

```powershell
.\.venv\Scripts\python.exe -m unittest scripts.test_fulltext
.\.venv\Scripts\python.exe -m scripts.verify
```

运行包 SHA-256 为 `0D228483499B0C86351EAC1696111A3A6577B960293F05FB1520864A44A62BA1`。包内含训练好的模型、评估记录和 SQLite 库。训练用原始缓存和本机虚拟环境未包含在内。数据来源与划分见 [manifest](data/manifest.json)。
