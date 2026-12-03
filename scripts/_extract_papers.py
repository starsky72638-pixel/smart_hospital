"""临时脚本：抽取桌面参考论文的 PDF 文本，供分析优化方向使用。"""
import sys
from pathlib import Path

from pypdf import PdfReader

PAPERS_DIR = Path(r"C:\Users\lenovo\Desktop\参考论文")
OUT_DIR = Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital\logs\papers")
OUT_DIR.mkdir(parents=True, exist_ok=True)

report = []
for pdf in sorted(PAPERS_DIR.glob("*.pdf")):
    try:
        reader = PdfReader(str(pdf))
    except Exception as exc:
        report.append(f"{pdf.name}: OPEN FAILED {exc}")
        continue
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception as exc:
            txt = f"[extract error: {exc}]"
        parts.append(f"\n===== PAGE {i + 1} =====\n{txt}")
    full = "".join(parts)
    out = OUT_DIR / (pdf.stem + ".txt")
    out.write_text(full, encoding="utf-8")
    report.append(f"{pdf.name}: {len(reader.pages)} pages, {len(full)} chars -> {out.name}")

result = "\n".join(report)
(OUT_DIR / "_report.txt").write_text(result, encoding="utf-8")
print(result)
